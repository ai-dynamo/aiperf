// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controlled rootless shared-pressure frontier and scoped handoff neighbors.

use super::*;
use {
    crate::agentx::replay_dependencies::RecordedTurnInterval,
    crate::agentx::replay_dependencies::ReplayTurnKey,
    crate::agentx::replay_dependencies::infer_cross_stream_predecessors,
    crate::agentx::replay_dependencies::weka_replay_dependency_scope,
};

/// Synthetic 18bf-shaped control, not recovered source timestamps or full parity.
/// The exact-e4bb component capture selects A30 and hands off only A31.
#[test]
fn rootless_quota10_gate_boundary() {
    rootless_pressure_case(false, false);
}

/// A seeded child with a real baseline primer keeps its next cursor when its
/// gate-released continuation loses the final global pressure admission.
#[test]
fn seeded_prior_wire_cursor_survives_global_quota() {
    rootless_pressure_case(true, false);
}

/// Exhausting one lane is not the global stop authority: an independently held
/// peer keeps the budget open while the cold child reaches lane-quota deferral.
#[test]
fn seeded_cold_cursor_survives_lane_quota_before_global_latch() {
    rootless_pressure_case(false, true);
}

// Three fixed native controls, not a parameter sweep. The false/false fixture
// preserves all baseline rows, timestamps, source positions, and quota exactly.
fn rootless_pressure_case(seeded_history: bool, hold_peer: bool) {
    assert!(!(seeded_history && hold_peer));
    const ROOT: &str = "R";
    const A: &str = "R::fa:001";
    const B: &str = "R::fa:002";
    const PEER: &str = "S";
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
        let dispatcher = Rc::new(BarrierRecorder {
            clock: runtime_clock.clone(),
            pending: RefCell::new(std::collections::BTreeMap::new()),
            issued: RefCell::new(Vec::new()),
        });
        let runtime = build_runtime(
            runtime_clock,
            dispatcher.clone(),
            crate::timing::Phase::Warmup,
        );
        let issue_order = Rc::new(InitialPressureIssueOrder::default());
        runtime.add_record_processor(issue_order.clone());
        let mut root = conversation(ROOT, ROOT, None, &[0.0]);
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: "R:background".into(),
            source_order: 0,
            child_session_ids: vec![A.into(), B.into()],
            background: true,
            mode_fork: false,
            start_timestamp_ms: Some(0.0),
            overlaps_parent_issue: false,
        });
        let timestamps: Vec<f64> = (0..=40).map(f64::from).collect();
        let mut a = conversation(ROOT, A, Some(ROOT), &timestamps);
        for (index, turn) in a.turns.iter_mut().enumerate() {
            turn.source_kind = "weka_flat".into();
            turn.source_outer_idx = index as i64 + 4;
        }
        let b_timestamps: &[f64] = if seeded_history {
            &[0.0, 30.0]
        } else {
            &[30.0]
        };
        let mut b = conversation(ROOT, B, Some(ROOT), b_timestamps);
        for (index, turn) in b.turns.iter_mut().enumerate() {
            turn.source_kind = "weka_flat".into();
            turn.source_outer_idx = if seeded_history {
                34 + index as i64
            } else {
                35
            };
        }
        let mut rows = vec![root, a, b];
        if hold_peer {
            let timestamps: Vec<f64> = (0..=20).map(f64::from).collect();
            rows.push(conversation(PEER, PEER, None, &timestamps));
        }
        let carrier = new_warmup_handoff_carrier();
        let lane_roots: &[&str] = if hold_peer { &[ROOT, PEER] } else { &[ROOT] };
        let mut cfg = config(
            &rows,
            lane_roots,
            ROOT,
            AgenticPhase::Warmup,
            Some(10),
            carrier.clone(),
        );
        cfg.burst_phase_starts = true;
        let snapshot = CanonicalTraceIndex::build(&rows)
            .unwrap()
            .snapshot_at(ROOT, 20.5)
            .unwrap()
            .unwrap();
        let b_cursor = usize::from(seeded_history);
        assert_eq!(
            snapshot
                .members
                .iter()
                .map(|member| (member.template_id.as_str(), member.next_turn_index))
                .collect::<Vec<_>>(),
            vec![(A, 21), (B, b_cursor)],
        );
        let mut plan = (*cfg.lanes).clone();
        plan.lanes[0] = snapshot;
        cfg.lanes = Arc::new(plan);

        // Establish the real inference premise without mutating gates or quota.
        let tree = cfg.trees.iter().find(|tree| tree.root == ROOT).unwrap();
        assert!(tree.joins.is_empty());
        assert!(
            tree.recorded_intervals.iter().all(|interval| {
                weka_replay_dependency_scope(&interval.template_id, ROOT) == ROOT
            })
        );
        let intervals = tree
            .recorded_intervals
            .iter()
            .map(|interval| RecordedTurnInterval {
                key: ReplayTurnKey {
                    conversation_id: interval.template_id.clone(),
                    turn_index: interval.turn_index as i64,
                },
                stream_id: interval.template_id.clone(),
                start_ms: interval.timestamp_ms,
                api_time_ms: interval.api_time_ms,
            })
            .collect::<Vec<_>>();
        let predecessors = infer_cross_stream_predecessors(&intervals);
        let key = |conversation: &str, turn_index| ReplayTurnKey {
            conversation_id: conversation.into(),
            turn_index,
        };
        assert_eq!(predecessors[&key(B, b_cursor as i64)], vec![key(A, 29)]);
        assert!(
            predecessors
                .get(&key(A, 30))
                .is_none_or(|dependencies| !dependencies.contains(&key(B, b_cursor as i64)))
        );
        let source = build_source(&rows);
        let task_runtime = runtime.clone();
        let ledger = Rc::new(RefCell::new(None));
        let task_ledger = ledger.clone();
        let task = tokio::task::spawn_local(async move {
            crate::phase_decision::agentic_replay::phase::execute_warmup(
                task_runtime,
                Rc::new(RefCell::new(source)),
                &cfg,
                None,
                &task_ledger,
                false,
            )
            .await
        });
        ready_until(|| dispatcher.has(A, 20) && (!seeded_history || dispatcher.has(B, 0))).await;
        let primer_issues = issue_order.0.borrow().clone();
        let mut return_events = Vec::new();
        if seeded_history {
            return_events.push((B.to_owned(), 0, dispatcher.clock.now_ns()));
            dispatcher.release(B, 0);
        }
        return_events.push((A.to_owned(), 20, dispatcher.clock.now_ns()));
        dispatcher.release(A, 20);
        for index in 21..=28 {
            ready_until(|| dispatcher.has(A, index)).await;
            return_events.push((A.to_owned(), index, dispatcher.clock.now_ns()));
            dispatcher.release(A, index);
        }
        ready_until(|| dispatcher.has(A, 29) && (!hold_peer || dispatcher.has(PEER, 0))).await;
        let live_ledger = ledger.borrow().as_ref().unwrap().clone();
        let registered = live_ledger.borrow().snapshot();
        assert_eq!(registered.children_spawned, 2);
        assert_eq!(registered.children_completed, 0);
        assert_eq!(registered.children_errored, 0);
        assert_eq!(registered.children_truncated, 0);
        let before_boundary = issue_order.0.borrow().clone();
        let b_issued_early = dispatcher.has(B, b_cursor);
        return_events.push((A.to_owned(), 29, dispatcher.clock.now_ns()));
        dispatcher.release(A, 29);
        ready_until(|| issue_order.0.borrow().len() > before_boundary.len() || task.is_finished())
            .await;
        ready_until(|| {
            dispatcher.pending.borrow().len() > usize::from(hold_peer) || task.is_finished()
        })
        .await;
        let at_boundary = issue_order.0.borrow().clone();
        let boundary_clock_ns = dispatcher.clock.now_ns();
        let pending = dispatcher
            .pending
            .borrow()
            .keys()
            .filter(|(conversation, _)| conversation != PEER)
            .cloned()
            .collect::<Vec<_>>();
        for (conversation, index) in &pending {
            return_events.push((conversation.clone(), *index, dispatcher.clock.now_ns()));
            dispatcher.release(conversation, *index);
        }
        if hold_peer {
            // The only counted task left is a real held wire. Thus the R gate
            // dispatch has already polled while S still has nine quota credits,
            // rather than being delayed artificially until the global latch.
            ready_until(|| {
                dispatcher.has(PEER, 0)
                    && dispatcher.pending.borrow().len() == 1
                    && runtime.scheduler().task_count() == 1
            })
            .await;
            assert!(issue_order.0.borrow().iter().all(|(id, _)| id != B));
            for index in 0..=9 {
                ready_until(|| dispatcher.has(PEER, index)).await;
                return_events.push((PEER.to_owned(), index, dispatcher.clock.now_ns()));
                dispatcher.release(PEER, index);
            }
        }
        ready_until(|| task.is_finished()).await;
        task.await.unwrap().unwrap();

        // No synthetic stop, terminal, join, or counter events for the omitted
        // cold identity. This is a native invariant, not oracle counter parity.
        assert_eq!(
            serde_json::to_value(live_ledger.borrow().snapshot()).unwrap(),
            serde_json::to_value(registered).unwrap(),
        );
        assert!(dispatcher.pending.borrow().is_empty());
        assert_eq!(runtime.scheduler().task_count(), 0);
        assert_eq!(runtime.admission_state().open_owner_sessions, 0);
        assert_eq!(runtime.session_retire_errors(), 0);
        assert!(!runtime.has_fatal_error());
        let final_issues = issue_order.0.borrow().clone();
        let boundary_choice = at_boundary.get(before_boundary.len()).cloned();
        let primer_count = 1 + usize::from(seeded_history);
        let observed_admissions = final_issues
            .iter()
            .enumerate()
            .map(|(index, (conversation, turn))| {
                serde_json::json!({
                    "conversation": conversation,
                    "turn": turn,
                    "primer": index < primer_count,
                    "pressure_admissions_before": index.saturating_sub(primer_count),
                    "pressure_admissions_after": (index + 1).saturating_sub(primer_count),
                })
            })
            .collect::<Vec<_>>();
        eprintln!(
            "ROOTLESS_PRESSURE_OBSERVATION {}",
            serde_json::json!({
                "scope": "SYNTHETIC_NATIVE_CONTROL_NOT_B280_MEASUREMENT_OR_FULL_PARITY",
                "counter_scope": "DERIVED_ACTUAL_ON_ISSUE_AGGREGATE_NOT_INTERNAL_DRIVER_QUOTA",
                "quota_per_lane": 10,
                "seeded_history": seeded_history,
                "held_peer": hold_peer,
                "boundary_choice": boundary_choice,
                "boundary_clock_ns": boundary_clock_ns,
                "return_events_ns": return_events,
                "clock_scope": "INJECTED_SIMCLOCK_OBSERVED_AT_GENUINE_RETURNS",
                "admissions": observed_admissions,
            })
        );
        let mut expected_primers = vec![(A.to_owned(), 20)];
        if seeded_history {
            expected_primers.push((B.to_owned(), 0));
        }
        let mut sorted_primers = primer_issues;
        sorted_primers.sort();
        assert_eq!(sorted_primers, expected_primers);
        let expected_prefix = (20..=29)
            .map(|index| (A.to_owned(), index))
            .collect::<Vec<_>>();
        let a_prefix = before_boundary
            .iter()
            .filter(|(conversation, _)| conversation == A)
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(a_prefix, expected_prefix);
        assert!(!b_issued_early);
        assert_eq!(at_boundary.len(), before_boundary.len() + 1);
        assert_eq!(pending, vec![(A.to_owned(), 30)]);
        assert_eq!(boundary_choice, Some((A.to_owned(), 30)));
        let root_issues = |issues: &[(String, usize)]| {
            issues
                .iter()
                .filter(|(conversation, _)| conversation != PEER)
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            root_issues(&final_issues),
            root_issues(&at_boundary),
            "no R wire after its quota boundary",
        );
        assert_eq!(
            final_issues.len(),
            primer_count + 10 + 10 * usize::from(hold_peer)
        );
        let handoff = carrier.lock().unwrap().clone().unwrap();
        assert_eq!(
            handoff.mode,
            crate::agentx::handoff::WarmupHandoffMode::Pressure
        );
        assert_eq!(handoff.recycle_draws, 0);
        assert_eq!(handoff.lanes.len(), 1 + usize::from(hold_peer));
        let members = &handoff.lanes[&0].members;
        let frontier = members
            .iter()
            .map(|member| (member.template_id.as_str(), member.next_turn_index))
            .collect::<Vec<_>>();
        let mut expected_frontier = vec![(A, 31)];
        if seeded_history || hold_peer {
            expected_frontier.push((B, b_cursor));
        }
        assert_eq!(frontier, expected_frontier);
        if hold_peer {
            let peer = &handoff.lanes[&1].members;
            assert_eq!(peer.len(), 1);
            assert_eq!(peer[0].template_id, PEER);
            assert_eq!(peer[0].next_turn_index, 10);
        }
    });
    assert!(!outcome.deadlocked);
}
