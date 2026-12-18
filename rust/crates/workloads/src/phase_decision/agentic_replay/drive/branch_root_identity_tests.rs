// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Branched-DAG identity and completion contract for pre-session children and
//! nested joins.
//!
//! The Python oracle fires a pre-session child fire-and-forget before its
//! parent with no pending-work tracking, makes it its own root
//! (`start_pre_session_child`), and drops the original root correlation on
//! nested joins. The native engine deliberately differs: a pre-session child
//! attaches to root turn zero, every turn of every descendant carries the one
//! tree-root identity, and the root's tree lease does not retire until the
//! attached child's work has drained. These tests pin that accepted
//! difference; they must not be "fixed" toward the oracle.

use super::*;

const MID: &str = "root::sa:mid";
const LEAF: &str = "root::sa:mid::sa:leaf";
const PRE: &str = "root::sa:pre";

/// One dispatched turn's identity and timing, as the dispatcher saw it.
#[derive(Clone, Debug)]
struct Seen {
    conversation: String,
    turn_index: usize,
    depth: u32,
    x_correlation_id: String,
    parent: Option<String>,
    root: Option<String>,
    is_spawn: bool,
    start_ns: i64,
    end_ns: i64,
}

/// Every turn takes 1 ms except the attached pre-session child, which outlives
/// the whole root tree so only real drain tracking can keep the phase open.
struct RecordingDispatch {
    clock: Rc<dyn Clock>,
    seen: Rc<RefCell<Vec<Seen>>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatch {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        let duration = if turn.conversation_id == PRE {
            500 * MS
        } else {
            MS
        };
        self.clock.clone().sleep(duration).await;
        let end_ns = self.clock.now_ns();
        self.seen.borrow_mut().push(Seen {
            conversation: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            depth: turn.agent_depth,
            x_correlation_id: turn.x_correlation_id.clone(),
            parent: turn.parent_correlation_id.clone(),
            root: turn.root_correlation_id.clone(),
            is_spawn: turn.is_spawn,
            start_ns,
            end_ns,
        });
        Ok(outcome(start_ns, end_ns, CompletionError::Absent))
    }
}

/// `root` declares a pre-session SPAWN (`pre`, never joined, outlives the
/// tree) and a joined overlap SPAWN (`mid`), and `mid` declares a nested
/// SPAWN (`leaf`) it joins on its own second turn: three levels, a nested
/// join, and an attached unjoined child.
fn dag_rows() -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", "root", None, &[0.0, 50.0]);
    spawn_overlap(&mut root.turns[0], "root:pre", PRE, 0.0);
    spawn_overlap(&mut root.turns[0], "root:0", MID, 0.0);
    root.turns[0].spawn_branch[1].source_order = 1;
    join_on(&mut root.turns[1], "root:0", MID);
    let mut mid = conversation("root", MID, Some("root"), &[0.0, 100.0]);
    mid.turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "mid:0".into(),
        source_order: 0,
        child_session_ids: vec![LEAF.into()],
        background: false,
        mode_fork: false,
        start_timestamp_ms: Some(100.0),
        overlaps_parent_issue: false,
    });
    join_on(&mut mid.turns[1], "mid:0", LEAF);
    let mut rows = vec![
        root,
        mid,
        conversation("root", LEAF, Some(MID), &[100.0]),
        conversation("root", PRE, Some("root"), &[0.0]),
    ];
    // Captured agents have independent recorded interval scopes, not
    // independent tree roots. Plain names would infer leaf -> root#1 while
    // root#1 explicitly joins mid, which in turn joins leaf: a fixture cycle.
    for row in &mut rows {
        row.replay_scope_id = crate::agentx::replay_dependencies::weka_replay_dependency_scope(
            &row.session_id,
            "root",
        );
    }
    rows
}

#[test]
fn captured_agent_fixture_has_no_cross_agent_interval_frontiers() {
    let rows = dag_rows();
    let trees = build_tree_specs(&rows).unwrap();
    let (shapes, _) = crate::phase_decision::agentic_replay::phase::build_shapes(&trees).unwrap();
    assert!(shapes[0].replay_dependencies);
    assert_eq!(
        shapes[0].joins.len(),
        2,
        "both explicit joins remain active"
    );
    let predecessors = crate::phase_decision::agentic_replay::drive::prepare_predecessors(&shapes);
    assert_eq!(predecessors.len(), 6);
    for (turn, required) in predecessors {
        assert!(
            required.is_empty(),
            "independent captured agent {turn:?} must not wait on another agent: {required:?}"
        );
    }
}

#[test]
fn nested_joins_and_attached_pre_session_children_keep_the_native_root_and_drain() {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let seen: Rc<RefCell<Vec<Seen>>> = Rc::default();
    let log = seen.clone();
    let run = drive_sim(clock, move |_| async move {
        let rows = dag_rows();
        let dispatcher = Rc::new(RecordingDispatch {
            clock: runtime_clock.clone(),
            seen: log.clone(),
        });
        let driver = setup_policy_with_dispatcher(
            runtime_clock.clone(),
            &rows,
            0.0,
            AgenticPhase::Profiling,
            true,
            StopConfig::default(),
            true,
            false,
            false,
            dispatcher,
        );
        // Arm every initial-live direct child explicitly, as the sibling
        // fixtures do; causally activated members stay dormant until their
        // parent's turn issues.
        let (root_id, live) = {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            let live: Vec<usize> = (1..instance.members.len())
                .filter(|index| instance.members[*index].state != MemberState::Dormant)
                .collect();
            (instance.root_id().to_string(), live)
        };
        driver.schedule_member(0, 0, 0);
        for occurrence in live {
            driver.schedule_member(0, occurrence, 0);
        }

        // Both joins have finished, but the unjoined pre-session child still
        // owns work until 500 ms. Check the lease before waiting for full drain.
        runtime_clock.sleep(200 * MS).await;
        assert_eq!(
            log.borrow().len(),
            5,
            "only the pre child remains in flight"
        );
        assert!(!driver.lanes_drained());
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(&*instance.root_id(), root_id);
            assert!(
                instance.lease.is_some(),
                "the attached child retains the root lease"
            );
        }
        driver.runtime.scheduler().wait_idle().await;
        {
            let book = driver.book.borrow();
            let instance = book.lanes[0].as_ref().unwrap();
            assert_eq!(
                &*instance.root_id(),
                root_id,
                "drain must not reassign the root"
            );
            assert!(
                instance.lease.is_none(),
                "the drained root lease must retire"
            );
        }

        let seen = log.borrow().clone();
        let find = |conversation: &str, turn_index: usize| {
            seen.iter()
                .find(|turn| turn.conversation == conversation && turn.turn_index == turn_index)
                .unwrap_or_else(|| {
                    panic!("{conversation} turn {turn_index} never dispatched: {seen:#?}")
                })
                .clone()
        };
        let root0 = find("root", 0);
        let root1 = find("root", 1);
        let mid0 = find(MID, 0);
        let mid1 = find(MID, 1);
        let leaf0 = find(LEAF, 0);
        let pre0 = find(PRE, 0);
        assert_eq!(seen.len(), 6, "root x2, mid x2, leaf, pre: {seen:#?}");

        // Root identity: the tree root's own id on every turn of every
        // descendant, including the nested join turn and the grandchild.
        assert_eq!(root0.x_correlation_id, root_id);
        assert_eq!(root1.x_correlation_id, root_id);
        assert_eq!(mid0.x_correlation_id, mid1.x_correlation_id);
        assert_eq!(root0.root.as_deref(), Some(root_id.as_str()));
        for turn in &seen {
            assert_eq!(
                turn.root.as_deref(),
                Some(root_id.as_str()),
                "{}#{} must keep the original tree root, not its own or its parent's id",
                turn.conversation,
                turn.turn_index
            );
        }
        for (turn, depth) in [
            (&root0, 0),
            (&root1, 0),
            (&mid0, 1),
            (&mid1, 1),
            (&leaf0, 2),
            (&pre0, 1),
        ] {
            assert_eq!(
                turn.depth, depth,
                "{}#{}",
                turn.conversation, turn.turn_index
            );
        }
        // The nested child links to its actual parent, not to the root.
        assert_eq!(
            leaf0.parent.as_deref(),
            Some(mid1.x_correlation_id.as_str())
        );
        assert_ne!(leaf0.parent.as_deref(), Some(root_id.as_str()));
        assert!(leaf0.is_spawn);
        // The pre-session child is attached to the tree (the oracle makes it
        // its own root): it carries the tree root as its root identity, and
        // its parent link is the original root, never itself.
        assert!(pre0.is_spawn);
        assert_eq!(pre0.root.as_deref(), Some(root_id.as_str()));
        assert_ne!(pre0.root.as_deref(), Some(pre0.x_correlation_id.as_str()));
        assert_eq!(pre0.parent.as_deref(), Some(root_id.as_str()));

        // Completion: the attached child dispatches with the root's first turn
        // (before the root's join-gated second turn), is not fire-and-forget
        // detached, and the phase cannot go idle until it has drained.
        assert!(leaf0.end_ns <= mid1.start_ns, "nested join: {seen:#?}");
        assert!(mid1.end_ns <= root1.start_ns, "root join: {seen:#?}");
        assert!(pre0.start_ns < root1.start_ns, "{seen:#?}");
        assert!(
            pre0.end_ns > root1.end_ns,
            "the fixture's pre child outlives the root tree"
        );
        assert!(
            driver.runtime.now_ns() >= pre0.end_ns,
            "wait_idle returned before the attached child drained"
        );
        let stats = driver.ledger.borrow().snapshot();
        assert_eq!(
            (
                stats.children_spawned,
                stats.children_completed,
                stats.children_truncated,
            ),
            (3, 3, 0),
            "pre, mid and leaf are all spawned and completed"
        );
        assert!(
            driver.lanes_drained(),
            "the root lease must not retire with the attached child still running"
        );
        assert!(!driver.runtime.has_fatal_error());
        driver.close_leases();
    });
    assert!(!run.deadlocked);
    assert_eq!(seen.borrow().len(), 6);
}
