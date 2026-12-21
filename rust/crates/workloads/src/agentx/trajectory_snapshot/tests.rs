// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pinned-oracle initial snapshot predicates, independent of runtime realization.

use super::*;
use crate::agentx::loader::{JoinPrerequisite, ReconstructedTurn};

fn conversation(id: &str, times: &[Option<f64>]) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: (id != "root").then(|| "root".into()),
        turns: times
            .iter()
            .enumerate()
            .map(|(index, timestamp)| ReconstructedTurn {
                timestamp_ms: *timestamp,
                delay_ms: None,
                api_time_ms: Some(1e6),
                source_trace_id: "root".into(),
                source_outer_idx: (index as i64 + 1) * 7,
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
            })
            .collect(),
    }
}

fn branch(
    root: &mut ReconstructedConversation,
    declaration: usize,
    order: usize,
    id: &str,
    start: Option<f64>,
    children: &[&str],
    joins: &[usize],
) {
    let child_session_ids: Vec<String> = children.iter().map(|id| (*id).into()).collect();
    root.turns[declaration].spawn_branch.push(SpawnBranch {
        branch_id: id.into(),
        source_order: order,
        child_session_ids: child_session_ids.clone(),
        background: joins.is_empty(),
        mode_fork: false,
        start_timestamp_ms: start,
        overlaps_parent_issue: false,
    });
    for &join in joins {
        root.turns[join].join_prerequisite.push(JoinPrerequisite {
            branch_id: id.into(),
            child_session_ids: child_session_ids.clone(),
        });
    }
}

#[test]
fn past_declaration_admits_future_start_child_at_original_zero() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 0, "b", Some(150.0), &["child"], &[]);
    let source = [root, conversation("child", &[Some(200.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("root", 50.0).unwrap().unwrap();
    assert_eq!(
        snapshot
            .members
            .iter()
            .map(|member| member.next_turn_index)
            .collect::<Vec<_>>(),
        [1, 0]
    );
    assert_eq!(snapshot.members[1].next_dispatch_offset_ms, 150.0);
    assert_eq!(
        snapshot.branches[0].disposition,
        BranchDisposition::Activated
    );
    assert_eq!(snapshot.branches[0].live_member_indices, [1]);
    assert_eq!(snapshot.completed_prefixes["child"], 0);
    assert_eq!(snapshot.completed_prefixes["root"], 1);
    index.validate_snapshot(&snapshot).unwrap();
}

#[test]
fn future_declaration_stays_unborn_at_request_start_equality() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 1, 0, "b", Some(150.0), &["child"], &[1]);
    let source = [root, conversation("child", &[Some(200.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    for origin in [50.0, 100.0] {
        let snapshot = index.snapshot_at("root", origin).unwrap().unwrap();
        assert_eq!(snapshot.members.len(), 1);
        assert_eq!(snapshot.members[0].next_turn_index, 1);
        assert_eq!(snapshot.branches[0].disposition, BranchDisposition::Unborn);
        assert_eq!(snapshot.completed_prefixes["child"], 0);
    }
    let rootless = index.snapshot_at("root", 150.0).unwrap().unwrap();
    assert_eq!(rootless.root_id, "root");
    assert_eq!(rootless.members.len(), 1);
    assert_eq!(rootless.members[0].template_id, "child");
    assert_eq!(rootless.members[0].next_turn_index, 0);
    assert_eq!(rootless.members[0].agent_depth, 1);
    assert_eq!(rootless.members[0].join_memberships[0].target_turn_index, 1);
    assert_eq!(rootless.branches[0].live_member_indices, [0]);
    assert_eq!(rootless.completed_prefixes["root"], 2);
    assert_eq!(
        index.snapshot_at("missing", 150.0),
        Err(SnapshotError::MissingRootMetadata)
    );
}

#[test]
fn initial_join_is_first_only_and_prefixes_ignore_api_completion() {
    let mut root = conversation("root", &[Some(0.0), Some(50.0), Some(100.0)]);
    branch(&mut root, 0, 0, "b", Some(10.0), &["child"], &[1, 2]);
    let source = [root, conversation("child", &[Some(10.0), Some(90.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("root", 50.0).unwrap().unwrap();
    assert!(snapshot.members[0].waiting_on_children);
    assert!(!snapshot.members[1].waiting_on_children);
    assert_eq!(
        snapshot
            .members
            .iter()
            .map(|member| member.next_turn_index.checked_sub(1))
            .collect::<Vec<_>>(),
        [Some(0), Some(0)]
    );
    assert_eq!(snapshot.members[1].join_memberships.len(), 1);
    assert_eq!(snapshot.members[1].join_memberships[0].target_turn_index, 1);
    assert_eq!(snapshot.completed_prefixes["root"], 1);
    assert_eq!(snapshot.completed_prefixes["child"], 1);
    assert_eq!(snapshot.members[1].next_dispatch_offset_ms, 40.0);
}

#[test]
fn completed_and_missing_children_do_not_become_live_states() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 0, "b", Some(10.0), &["done", "missing"], &[1]);
    let source = [
        root,
        conversation("done", &[Some(10.0), Some(20.0)]),
        conversation("unreferenced", &[Some(9999.0)]),
    ];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("root", 50.0).unwrap().unwrap();
    assert_eq!(snapshot.members.len(), 1);
    assert!(!snapshot.members[0].waiting_on_children);
    assert_eq!(snapshot.completed_prefixes["done"], 2);
    assert!(!snapshot.completed_prefixes.contains_key("missing"));
    assert!(!snapshot.completed_prefixes.contains_key("unreferenced"));
    assert!(snapshot.branches[0].live_member_indices.is_empty());
    assert_eq!(
        snapshot.branches[0].disposition,
        BranchDisposition::Activated
    );
    assert_eq!(index.time_bounds("root").unwrap(), Some((0.0, 100.0)));
    assert_eq!(index.snapshot_at("root", 1000.0).unwrap(), None);
}

#[test]
fn source_branch_order_is_independent_of_declaration_turn_order() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 1, "flat", Some(0.0), &["flat-child"], &[]);
    branch(
        &mut root,
        1,
        0,
        "subagent",
        Some(0.0),
        &["subagent-child"],
        &[],
    );
    let source = [
        root,
        conversation("flat-child", &[Some(200.0)]),
        conversation("subagent-child", &[Some(200.0)]),
    ];
    let snapshot = CanonicalTraceIndex::build(&source)
        .unwrap()
        .snapshot_at("root", 50.0)
        .unwrap()
        .unwrap();
    assert_eq!(
        snapshot
            .members
            .iter()
            .map(|member| member.template_id.as_str())
            .collect::<Vec<_>>(),
        ["root", "subagent-child", "flat-child"]
    );
    assert_eq!(snapshot.branches[0].live_member_indices, [1]);
    assert_eq!(snapshot.branches[1].live_member_indices, [2]);
}

#[test]
fn repeated_child_occurrences_and_logical_branch_ids_are_not_coalesced() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(
        &mut root,
        0,
        0,
        "shared",
        Some(150.0),
        &["child", "child"],
        &[1],
    );
    branch(&mut root, 1, 1, "shared", Some(150.0), &["child"], &[1]);
    let source = [root, conversation("child", &[Some(200.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("root", 50.0).unwrap().unwrap();
    // Both objects use the logical ID's first declaration, as oracle setdefault does.
    assert_eq!(snapshot.members.len(), 4);
    assert_eq!(snapshot.branches[0].live_member_indices, [1, 2]);
    assert_eq!(snapshot.branches[1].live_member_indices, [3]);
    assert_eq!(
        snapshot.members[1]
            .incoming_branch
            .as_ref()
            .unwrap()
            .source_branch_ordinal,
        0
    );
    assert_eq!(
        snapshot.members[3]
            .incoming_branch
            .as_ref()
            .unwrap()
            .source_branch_ordinal,
        1
    );
    let encoded = serde_json::to_vec(&snapshot).unwrap();
    let decoded: LaneSnapshot = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, snapshot);
    index.validate_snapshot(&decoded).unwrap();
}

#[test]
fn unknown_first_timestamp_is_not_replaced_by_later_child_time() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 0, "b", None, &["child"], &[]);
    let source = [root, conversation("child", &[None, Some(20.0)])];
    let snapshot = CanonicalTraceIndex::build(&source)
        .unwrap()
        .snapshot_at("root", 10.0)
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.members[1].next_turn_index, 1);
    assert_eq!(snapshot.members[1].next_dispatch_offset_ms, 10.0);
    assert_eq!(snapshot.completed_prefixes["child"], 1);
}

#[test]
fn recursive_prefix_closure_does_not_recursively_emit_nested_states() {
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 0, "b", Some(0.0), &["child"], &[]);
    let mut child = conversation("child", &[Some(0.0), Some(90.0)]);
    branch(&mut child, 0, 0, "nested", Some(0.0), &["nested"], &[]);
    let source = [
        root,
        child,
        conversation("nested", &[Some(1.0), Some(80.0)]),
    ];
    let snapshot = CanonicalTraceIndex::build(&source)
        .unwrap()
        .snapshot_at("root", 50.0)
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.members.len(), 2);
    assert_eq!(snapshot.completed_prefixes["nested"], 1);
}

#[test]
fn nonmonotonic_timestamps_are_scanned_in_original_order() {
    let source = [conversation("root", &[Some(100.0), Some(0.0), Some(50.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let snapshot = index.snapshot_at("root", 25.0).unwrap().unwrap();
    assert_eq!(snapshot.members[0].next_turn_index, 0);
    assert_eq!(snapshot.completed_prefixes["root"], 0);
    assert_eq!(index.time_bounds("root").unwrap(), Some((0.0, 100.0)));
}

#[test]
fn invalid_sources_origins_offsets_and_portable_edits_fail_explicitly() {
    let duplicate = [
        conversation("root", &[Some(0.0)]),
        conversation("root", &[Some(1.0)]),
    ];
    assert!(matches!(
        CanonicalTraceIndex::build(&duplicate),
        Err(SnapshotError::DuplicateConversation)
    ));
    let mut root = conversation("root", &[Some(0.0), Some(100.0)]);
    branch(&mut root, 0, 1, "bad-order", Some(0.0), &[], &[]);
    assert!(matches!(
        CanonicalTraceIndex::build(&[root]),
        Err(SnapshotError::InvalidBranchOrder)
    ));
    let source = [conversation("root", &[Some(f64::MAX)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    assert_eq!(
        index.snapshot_at("root", f64::NAN),
        Err(SnapshotError::InvalidOrigin)
    );
    assert_eq!(
        index.snapshot_at("root", -f64::MAX),
        Err(SnapshotError::OffsetOverflow)
    );
    let source = [conversation("root", &[Some(0.0), Some(100.0)])];
    let index = CanonicalTraceIndex::build(&source).unwrap();
    let mut snapshot = index.snapshot_at("root", 50.0).unwrap().unwrap();
    snapshot.completed_prefixes.clear();
    assert_eq!(
        index.validate_snapshot(&snapshot),
        Err(SnapshotError::SourceMismatch)
    );
    let mut value =
        serde_json::to_value(index.snapshot_at("root", 50.0).unwrap().unwrap()).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .insert("extra".into(), serde_json::Value::Bool(true));
    assert!(serde_json::from_value::<LaneSnapshot>(value).is_err());
}

/// Exact pinned-oracle fixture comparison for `snapshot_at`.
///
/// The fixture holds the authored probe inputs re-expressed as native WEKA
/// `ReconstructedConversation` rows plus the ACTUAL returned oracle snapshots
/// (verbatim, never fabricated) produced by executing the pinned oracle's real
/// `TrajectorySource._snapshot_for` (InferenceX agentx-harness 1.0.12, tag
/// `agentx-v1.0.12`, commit e4bb2f835f, verified module SHA-256 set) against those inputs on
/// CPython 3.11.17.
///
/// Comparison scope is ALL non-UUID snapshot observables: exact member order,
/// template ids, next turn indices, bit-exact dispatch offsets, agent depth,
/// waiting flags, join targets, branch identity (oracle branch_id resolved to
/// the native source ordinal through the shared case input, never a renaming
/// map), join membership sequences, and the parent/root correlation nullness
/// bits. UUID values are omitted by the oracle projection and never compared;
/// no UUID-graph equality is claimed. Replay resume boundaries are compared as
/// the oracle's positive-only sequence against the native completed prefixes
/// filtered to values > 0 (representational projection); native zero-valued
/// entries are reported as dropped-zero evidence on any mismatch. Oracle-only
/// depth observations (k2/l) are retained in the fixture and asserted as
/// recorded boundary observations, not compared: the native WEKA source domain
/// has no agent_depth field (root 0, direct child 1).
mod oracle_parity {
    use super::*;
    use serde::Deserialize;

    const FIXTURE_JSON: &str = include_str!("fixtures/oracle_parity_snapshot.json");
    const PINNED_ORACLE_HEAD: &str = "e4bb2f835ffedbbe6b76252ea5c93caec68c5faf";
    /// 14 primary native-domain cases + 4 supplement cases; the two depth
    /// observations are oracle-only and excluded from comparison.
    const NATIVE_DOMAIN_CASES: usize = 18;

    #[derive(Deserialize)]
    struct Fixture {
        provenance: serde_json::Value,
        oracle_only_observations: Vec<OracleOnlyObservation>,
        cases: Vec<FixtureCase>,
    }

    #[derive(Deserialize)]
    struct OracleOnlyObservation {
        case_id: String,
        observed: Option<ExpectedSnapshot>,
    }

    #[derive(Deserialize)]
    struct FixtureCase {
        case_id: String,
        root_id: String,
        t_star_ms: f64,
        #[serde(default)]
        input_in_rust_source: bool,
        #[serde(default)]
        conversations: Vec<FixtureConversation>,
        expected: Option<ExpectedSnapshot>,
    }

    #[derive(Deserialize)]
    struct FixtureConversation {
        session_id: String,
        parent_conversation_id: Option<String>,
        turns: Vec<FixtureTurn>,
    }

    #[derive(Deserialize)]
    struct FixtureTurn {
        timestamp_ms: Option<f64>,
        #[serde(default)]
        spawn_branch: Vec<FixtureBranch>,
        #[serde(default)]
        join_prerequisite: Vec<FixtureJoin>,
    }

    #[derive(Deserialize)]
    struct FixtureBranch {
        branch_id: String,
        source_order: usize,
        child_session_ids: Vec<String>,
        background: bool,
        mode_fork: bool,
        start_timestamp_ms: Option<f64>,
    }

    #[derive(Deserialize)]
    struct FixtureJoin {
        branch_id: String,
        child_session_ids: Vec<String>,
    }

    #[derive(Deserialize)]
    struct ExpectedSnapshot {
        t_star_ms: f64,
        states: Vec<ExpectedState>,
        replay_resume_boundaries: Vec<ExpectedBoundary>,
    }

    #[derive(Deserialize)]
    struct ExpectedState {
        conversation_id: String,
        next_turn_index: usize,
        next_dispatch_offset_ms: f64,
        agent_depth: u32,
        waiting_on_children: bool,
        join_target_turn_index: Option<usize>,
        branch_id: Option<String>,
        join_gate_memberships: Vec<(String, usize)>,
        branch_mode: String,
        parent_correlation_id_is_null: bool,
        root_correlation_id_is_null: bool,
    }

    #[derive(Deserialize)]
    struct ExpectedBoundary {
        conversation_id: String,
        next_turn_index: usize,
    }

    fn fixture() -> Fixture {
        let fixture: Fixture =
            serde_json::from_str(FIXTURE_JSON).expect("oracle parity fixture must parse");
        assert_eq!(
            fixture.provenance["oracle_git_head"], PINNED_ORACLE_HEAD,
            "fixture provenance must name the pinned oracle commit"
        );
        fixture
    }

    fn to_source(conversations: &[FixtureConversation]) -> Vec<ReconstructedConversation> {
        conversations
            .iter()
            .map(|conversation| ReconstructedConversation {
                session_id: conversation.session_id.clone(),
                replay_scope_id: conversation.session_id.clone(),
                parent_conversation_id: conversation.parent_conversation_id.clone(),
                turns: conversation
                    .turns
                    .iter()
                    .enumerate()
                    .map(|(index, turn)| ReconstructedTurn {
                        timestamp_ms: turn.timestamp_ms,
                        delay_ms: None,
                        api_time_ms: Some(1e6),
                        source_trace_id: conversation.session_id.clone(),
                        source_outer_idx: (index as i64 + 1) * 7,
                        source_inner_idx: None,
                        source_kind: "weka_main".into(),
                        model: "m".into(),
                        max_tokens: 1,
                        raw_messages: Vec::new(),
                        reset_context: false,
                        theoretical_prefix_cache_hit_blocks: 0,
                        theoretical_prefix_cache_total_blocks: 0,
                        input_kind: None,
                        spawn_branch: turn
                            .spawn_branch
                            .iter()
                            .map(|branch| SpawnBranch {
                                branch_id: branch.branch_id.clone(),
                                source_order: branch.source_order,
                                child_session_ids: branch.child_session_ids.clone(),
                                background: branch.background,
                                mode_fork: branch.mode_fork,
                                start_timestamp_ms: branch.start_timestamp_ms,
                                overlaps_parent_issue: false,
                            })
                            .collect(),
                        join_prerequisite: turn
                            .join_prerequisite
                            .iter()
                            .map(|join| JoinPrerequisite {
                                branch_id: join.branch_id.clone(),
                                child_session_ids: join.child_session_ids.clone(),
                            })
                            .collect(),
                    })
                    .collect(),
            })
            .collect()
    }

    /// Branch id -> (source ordinal, mode_fork) over the root's declarations,
    /// recovered from the SAME input the native index consumed.
    fn root_branch_facts<'a>(
        source: &'a [ReconstructedConversation],
        root: &str,
    ) -> BTreeMap<&'a str, (usize, bool)> {
        let mut facts = BTreeMap::new();
        for conversation in source {
            if conversation.session_id == root {
                for turn in &conversation.turns {
                    for branch in &turn.spawn_branch {
                        facts.insert(
                            branch.branch_id.as_str(),
                            (branch.source_order, branch.mode_fork),
                        );
                    }
                }
            }
        }
        facts
    }

    fn compare_case(
        case: &FixtureCase,
        source: &[ReconstructedConversation],
    ) -> Result<(), String> {
        let index = CanonicalTraceIndex::build(source)
            .map_err(|error| format!("{}: index build failed: {error}", case.case_id))?;
        let outcome = index
            .snapshot_at(&case.root_id, case.t_star_ms)
            .map_err(|error| format!("{}: snapshot_at failed: {error}", case.case_id))?;
        let Some(expected) = &case.expected else {
            return if outcome.is_none() {
                Ok(())
            } else {
                Err(format!(
                    "{}: oracle returned a null snapshot but native produced one",
                    case.case_id
                ))
            };
        };
        let Some(actual) = outcome else {
            return Err(format!(
                "{}: oracle produced a snapshot but native returned None",
                case.case_id
            ));
        };
        index.validate_snapshot(&actual).map_err(|error| {
            format!(
                "{}: native snapshot failed re-validation: {error}",
                case.case_id
            )
        })?;

        if expected.t_star_ms.to_bits() != actual.t_star_ms.to_bits() {
            return Err(format!(
                "{}: t_star mismatch: oracle {:?} native {:?}",
                case.case_id, expected.t_star_ms, actual.t_star_ms
            ));
        }
        if expected.states.len() != actual.members.len() {
            return Err(format!(
                "{}: member count mismatch: oracle {} native {:?}",
                case.case_id,
                expected.states.len(),
                actual
                    .members
                    .iter()
                    .map(|member| member.template_id.as_str())
                    .collect::<Vec<_>>()
            ));
        }

        let branch_facts = root_branch_facts(source, &case.root_id);
        for (position, (want, got)) in expected
            .states
            .iter()
            .zip(actual.members.iter())
            .enumerate()
        {
            let context = format!("{}: state[{position}]", case.case_id);
            if want.conversation_id != got.template_id {
                return Err(format!(
                    "{context}: id mismatch: oracle {:?} native {:?}",
                    want.conversation_id, got.template_id
                ));
            }
            if want.next_turn_index != got.next_turn_index {
                return Err(format!(
                    "{context}: next_turn_index mismatch: oracle {} native {}",
                    want.next_turn_index, got.next_turn_index
                ));
            }
            if want.next_dispatch_offset_ms.to_bits() != got.next_dispatch_offset_ms.to_bits() {
                return Err(format!(
                    "{context}: offset mismatch: oracle {:?} native {:?}",
                    want.next_dispatch_offset_ms, got.next_dispatch_offset_ms
                ));
            }
            if want.agent_depth != got.agent_depth {
                return Err(format!(
                    "{context}: agent_depth mismatch: oracle {} native {}",
                    want.agent_depth, got.agent_depth
                ));
            }
            if want.waiting_on_children != got.waiting_on_children {
                return Err(format!(
                    "{context}: waiting mismatch: oracle {} native {}",
                    want.waiting_on_children, got.waiting_on_children
                ));
            }
            // Nullness bits of the omitted UUID fields: oracle root has a null
            // parent correlation id; children never do. No UUID value or graph
            // equality is compared anywhere.
            if want.parent_correlation_id_is_null != got.incoming_branch.is_none() {
                return Err(format!(
                    "{context}: root/child topology mismatch: oracle parent-null {} native incoming_branch {:?}",
                    want.parent_correlation_id_is_null, got.incoming_branch
                ));
            }
            if want.root_correlation_id_is_null {
                return Err(format!(
                    "{context}: oracle emitted a null root correlation id",
                ));
            }
            match (&want.branch_id, &got.incoming_branch) {
                (None, None) => {
                    // Root stream: the oracle redundantly reports
                    // join_target == next_turn_index iff waiting; assert that
                    // self-consistency.
                    let want_target = want.waiting_on_children.then_some(want.next_turn_index);
                    if want.join_target_turn_index != want_target {
                        return Err(format!(
                            "{context}: oracle root join target {:?} inconsistent with waiting={} next={}",
                            want.join_target_turn_index,
                            want.waiting_on_children,
                            want.next_turn_index
                        ));
                    }
                    if !want.join_gate_memberships.is_empty() {
                        return Err(format!(
                            "{context}: oracle root carried memberships {:?}",
                            want.join_gate_memberships
                        ));
                    }
                    // Symmetric native-side check: a root member must carry no
                    // join memberships (the oracle never emits any for roots).
                    if !got.join_memberships.is_empty() {
                        return Err(format!(
                            "{context}: native root carried memberships {:?}",
                            got.join_memberships
                        ));
                    }
                    if want.branch_mode != "fork" {
                        return Err(format!(
                            "{context}: oracle root branch_mode {:?} (root is hardcoded FORK)",
                            want.branch_mode
                        ));
                    }
                }
                (Some(branch_id), Some(reference)) => {
                    if reference.parent_template != case.root_id {
                        return Err(format!(
                            "{context}: incoming branch parent {:?} != root {:?}",
                            reference.parent_template, case.root_id
                        ));
                    }
                    let Some((ordinal, mode_fork)) = branch_facts.get(branch_id.as_str()) else {
                        return Err(format!(
                            "{context}: oracle branch id {branch_id:?} absent from the case input"
                        ));
                    };
                    if reference.source_branch_ordinal != *ordinal {
                        return Err(format!(
                            "{context}: branch {branch_id:?} ordinal mismatch: input {ordinal} native {}",
                            reference.source_branch_ordinal
                        ));
                    }
                    let got_memberships: Vec<(String, usize)> = got
                        .join_memberships
                        .iter()
                        .map(|membership| {
                            (membership.branch_id.clone(), membership.target_turn_index)
                        })
                        .collect();
                    if want.join_gate_memberships != got_memberships {
                        return Err(format!(
                            "{context}: membership mismatch: oracle {:?} native {:?}",
                            want.join_gate_memberships, got_memberships
                        ));
                    }
                    for membership in &got.join_memberships {
                        if membership.parent_template != case.root_id {
                            return Err(format!(
                                "{context}: membership parent {:?} != root {:?}",
                                membership.parent_template, case.root_id
                            ));
                        }
                    }
                    // Child join target equals the first membership target, or
                    // is null when ungated.
                    let want_target = want
                        .join_gate_memberships
                        .first()
                        .map(|(_, target)| *target);
                    if want.join_target_turn_index != want_target {
                        return Err(format!(
                            "{context}: oracle child join target {:?} inconsistent with memberships {:?}",
                            want.join_target_turn_index, want.join_gate_memberships
                        ));
                    }
                    // branch_mode is source-metadata observability: check the
                    // oracle's report against the shared input, not the native
                    // portable snapshot (which intentionally carries no mode).
                    let want_mode_fork = match want.branch_mode.as_str() {
                        "fork" => true,
                        "spawn" => false,
                        other => {
                            return Err(format!("{context}: oracle branch_mode {other:?} unknown"));
                        }
                    };
                    if want_mode_fork != *mode_fork {
                        return Err(format!(
                            "{context}: oracle branch_mode {:?} disagrees with case input mode_fork={}",
                            want.branch_mode, mode_fork
                        ));
                    }
                }
                (want_branch, got_branch) => {
                    return Err(format!(
                        "{context}: branch presence mismatch: oracle {:?} native {:?}",
                        want_branch, got_branch
                    ));
                }
            }
        }

        // Positive-boundary representational projection: the oracle records
        // only streams with completed prefix > 0; the native portable snapshot
        // additionally retains zero-valued entries. Compare the oracle sequence
        // (sorted template ids, matching BTreeMap order) against native
        // positive entries only; surface dropped zeros as evidence.
        let positive: Vec<(String, usize)> = actual
            .completed_prefixes
            .iter()
            .filter(|(_, value)| **value > 0)
            .map(|(id, value)| (id.clone(), *value))
            .collect();
        let want_boundaries: Vec<(String, usize)> = expected
            .replay_resume_boundaries
            .iter()
            .map(|boundary| (boundary.conversation_id.clone(), boundary.next_turn_index))
            .collect();
        if want_boundaries != positive {
            let zeros: Vec<(&String, &usize)> = actual
                .completed_prefixes
                .iter()
                .filter(|(_, value)| **value == 0)
                .collect();
            return Err(format!(
                "{}: positive boundary mismatch: oracle {:?} native {:?} (native zero-valued prefixes: {:?})",
                case.case_id, want_boundaries, positive, zeros
            ));
        }
        Ok(())
    }

    #[test]
    fn oracle_fixture_matches_native_snapshot_for_all_native_domain_cases() {
        let fixture = fixture();
        assert_eq!(
            fixture.cases.len(),
            NATIVE_DOMAIN_CASES,
            "fixture case count drifted"
        );
        let mut compared = 0usize;
        for case in &fixture.cases {
            if case.input_in_rust_source {
                continue;
            }
            let source = to_source(&case.conversations);
            if let Err(message) = compare_case(case, &source) {
                panic!("{message}");
            }
            compared += 1;
        }
        assert_eq!(
            compared,
            NATIVE_DOMAIN_CASES - 1,
            "every JSON-carried native-domain case must be compared"
        );
    }

    #[test]
    fn oracle_fixture_s_nonfinite_timestamps_filtered_by_native_guards() {
        let fixture = fixture();
        let case = fixture
            .cases
            .iter()
            .find(|case| case.case_id == "s-nonfinite-timestamp-filtered")
            .expect("fixture retains case s");
        assert!(case.input_in_rust_source);
        // Genuine Rust-source f64::INFINITY inputs: the authored 1e999 literals
        // decode to Python +inf for the oracle but cannot pass serde_json, so
        // the native source is constructed here and the native is_finite()
        // guards must perform the filtering. No JSON nulling or coercion.
        let mut root = conversation("root-s", &[Some(0.0), Some(f64::INFINITY), Some(200.0)]);
        // Keep the "same input" claim honest: the generic conversation() helper
        // fills parent_conversation_id = Some("root") for any id != "root";
        // the authored case has a null root parent and child parent root-s.
        // (Lineage is unread by snapshot_at, so this is provenance, not behavior.)
        root.parent_conversation_id = None;
        // Not the branch() helper: the case is fork-mode gated semantics with
        // no recorded join, and the mode check below compares against the
        // source, so mode_fork/background must mirror the authored input.
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "root-s:0".into(),
            source_order: 0,
            child_session_ids: vec!["child-s".into()],
            background: false,
            mode_fork: true,
            start_timestamp_ms: Some(10.0),
            overlaps_parent_issue: false,
        });
        let mut child = conversation("child-s", &[Some(f64::INFINITY), Some(300.0)]);
        child.parent_conversation_id = Some("root-s".into());
        let source = [root, child];
        if let Err(message) = compare_case(case, &source) {
            panic!("{message}");
        }
    }

    #[test]
    fn oracle_only_depth_observations_are_retained_uncompared() {
        let fixture = fixture();
        let ids: Vec<&str> = fixture
            .oracle_only_observations
            .iter()
            .map(|observation| observation.case_id.as_str())
            .collect();
        assert_eq!(
            ids,
            [
                "k2-depth-two-child-ORACLE-ONLY",
                "l-root-depth-three-ORACLE-ONLY"
            ]
        );
        // Recorded oracle boundary observations, outside the native WEKA depth
        // domain (root 0 / direct child 1): depth-2 child and depth-3 root are
        // disclosed, never normalized into a parity pass.
        let k2 = fixture.oracle_only_observations[0]
            .observed
            .as_ref()
            .expect("k2 observation retained");
        assert_eq!(k2.states[1].conversation_id, "child-k2-d2");
        assert_eq!(k2.states[1].agent_depth, 2);
        let l = fixture.oracle_only_observations[1]
            .observed
            .as_ref()
            .expect("l observation retained");
        assert_eq!(l.states[0].conversation_id, "root-l");
        assert_eq!(l.states[0].agent_depth, 3);
    }
}
