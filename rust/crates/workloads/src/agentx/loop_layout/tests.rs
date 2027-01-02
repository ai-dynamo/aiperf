// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parity pins for the loop layout.
//!
//! Every expected value was produced by running the oracle's unmodified loop
//! methods (the `aiperf.timing.trajectory_source` module of the pinned
//! Python AIPerf checkout, `_build_loop_trajectories` through
//! `next_loop_root`) on the same inputs: a driver loaded that file with stub
//! modules for imports the loop path never calls and built a
//! `TrajectorySource` with `object.__new__`.

use super::*;
use crate::agentx::loader::{ReconstructedTurn, SpawnBranch};
use crate::agentx::synth::ChatMessage;

const HOUR_MS: f64 = 3_600_000.0;

fn turn(timestamp_ms: Option<f64>) -> ReconstructedTurn {
    ReconstructedTurn {
        timestamp_ms,
        delay_ms: None,
        api_time_ms: None,
        source_trace_id: "recording".into(),
        source_outer_idx: 0,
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
        turns: stamps.iter().map(|stamp| turn(Some(*stamp))).collect(),
    }
}

fn rules(burn_in: f64, ramp: f64, sets: &[f64], longest: f64) -> LoopRules {
    LoopRules::new(burn_in, ramp, sets.to_vec(), longest).unwrap()
}

/// Six back-to-back roots `r{k}` spanning `[1000k, 1000k + 1000]`, given in
/// shuffled order, plus a child that must not be a root.
fn six_roots() -> Vec<ReconstructedConversation> {
    let root = |k: u32| {
        let base = 1_000.0 * f64::from(k);
        conversation(
            &format!("r{k}"),
            None,
            &[base, base + 500.0, base + 1_000.0],
        )
    };
    let mut source: Vec<_> = [3, 0, 5, 1, 4, 2].into_iter().map(root).collect();
    source.push(conversation("orphan-child", Some("r9"), &[99_999.0]));
    source
}

/// `(entry_ms, root_index, laps)` per lane.
fn entries(layout: &LoopLayout) -> Vec<(f64, usize, u64)> {
    layout
        .lanes()
        .iter()
        .map(|lane| (lane.entry_ms, lane.root_index, lane.laps))
        .collect()
}

/// `(root, start_turn_index, t_star_ms, [(member, next_turn, offset)])` per lane.
type Start = (String, usize, f64, Vec<(String, usize, f64)>);

/// The oracle's `Trajectory.start_turn_index`: the live root member's next
/// turn, or zero when the lane's root itself is not live at its entry.
fn starts(layout: &LoopLayout, snapshots: &[LaneSnapshot]) -> Vec<Start> {
    snapshots
        .iter()
        .zip(layout.lanes())
        .map(|(snapshot, lane)| {
            let root = layout.roots()[lane.root_index].as_str();
            let start_turn_index = snapshot
                .members
                .iter()
                .find(|member| member.incoming_branch.is_none() && member.template_id == root)
                .map_or(0, |member| member.next_turn_index);
            (
                snapshot.root_id.clone(),
                start_turn_index,
                snapshot.t_star_ms,
                snapshot
                    .members
                    .iter()
                    .map(|member| {
                        (
                            member.template_id.clone(),
                            member.next_turn_index,
                            member.next_dispatch_offset_ms,
                        )
                    })
                    .collect(),
            )
        })
        .collect()
}

fn start(root: &str, turn: usize, t_star: f64, members: &[(&str, usize, f64)]) -> Start {
    (
        root.to_owned(),
        turn,
        t_star,
        members
            .iter()
            .map(|(id, next, offset)| ((*id).to_owned(), *next, *offset))
            .collect(),
    )
}

fn names(layout: &LoopLayout) -> Vec<&str> {
    layout.roots().iter().map(String::as_str).collect()
}

#[test]
fn nested_set_selection_keeps_the_longest_set_that_fits_the_pass() {
    // Oracle `sizes_fit`: candidates {2, 4, 6}; 6000/2 > 2000 ms, so 4 wins.
    let sets = [2_000.0 / HOUR_MS, 4_000.0 / HOUR_MS];
    let (layout, lanes) =
        LoopLayout::build(&six_roots(), &rules(0.25, 0.3, &sets, 2.0), 2).unwrap();
    assert_eq!(names(&layout), ["r0", "r1", "r2", "r3"]);
    assert_eq!(layout.total_roots(), 6);
    assert_eq!(layout.origin_ms(), 0.0);
    assert_eq!(layout.loop_ms(), 4_000.0);
    assert_eq!(layout.slice_ms(), 2_000.0);
    assert_eq!(layout.ramp_ms(), 300.0);
    assert_eq!(layout.burn_in_ms(), 250.0);
    assert_eq!(entries(&layout), [(3_750.0, 3, 0), (1_750.0, 1, 0)]);
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("r3", 2, 3_750.0, &[("r3", 2, 250.0)]),
            start("r1", 2, 1_750.0, &[("r1", 2, 250.0)]),
        ]
    );
}

#[test]
fn nested_set_selection_falls_back_to_the_shortest_set() {
    // Oracle `sizes_fallback`: no candidate fits 500 ms, so min({2, 4, 6}).
    let sets = [2_000.0 / HOUR_MS, 4_000.0 / HOUR_MS];
    let (layout, lanes) =
        LoopLayout::build(&six_roots(), &rules(0.25, 0.3, &sets, 0.5), 2).unwrap();
    assert_eq!(names(&layout), ["r0", "r1"]);
    assert_eq!(layout.loop_ms(), 2_000.0);
    assert_eq!(layout.slice_ms(), 1_000.0);
    assert_eq!(entries(&layout), [(1_750.0, 1, 0), (750.0, 0, 0)]);
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("r1", 2, 1_750.0, &[("r1", 2, 250.0)]),
            start("r0", 2, 750.0, &[("r0", 2, 250.0)]),
        ]
    );
}

#[test]
fn the_whole_pool_is_always_a_candidate() {
    // Oracle `sizes_full`: a one-hour set nominates root 6, the whole pool.
    let (layout, lanes) =
        LoopLayout::build(&six_roots(), &rules(0.25, 0.3, &[1.0], 100.0), 3).unwrap();
    assert_eq!(names(&layout), ["r0", "r1", "r2", "r3", "r4", "r5"]);
    assert_eq!(layout.loop_ms(), 6_000.0);
    assert_eq!(
        entries(&layout),
        [(5_750.0, 5, 0), (1_750.0, 1, 0), (3_750.0, 3, 0)]
    );
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("r5", 2, 5_750.0, &[("r5", 2, 250.0)]),
            start("r1", 2, 1_750.0, &[("r1", 2, 250.0)]),
            start("r3", 2, 3_750.0, &[("r3", 2, 250.0)]),
        ]
    );
}

#[test]
fn equal_starts_order_by_end_then_id() {
    // Oracle `ties`.
    let source = [
        conversation("b", None, &[0.0, 100.0]),
        conversation("a", None, &[0.0, 100.0]),
        conversation("c", None, &[0.0, 50.0]),
    ];
    let (layout, lanes) = LoopLayout::build(&source, &rules(0.0, 0.0, &[1.0], 100.0), 3).unwrap();
    assert_eq!(names(&layout), ["c", "a", "b"]);
    assert_eq!(layout.loop_ms(), 100.0);
    assert_eq!(layout.slice_ms(), 33.333333333333336);
    assert_eq!(
        entries(&layout),
        [
            (0.0, 2, 0),
            (33.333333333333336, 2, 0),
            (66.66666666666667, 2, 0)
        ]
    );
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("b", 0, 0.0, &[("b", 0, 0.0)]),
            start("b", 1, 33.333333333333336, &[("b", 1, 66.66666666666666)]),
            start("b", 1, 66.66666666666667, &[("b", 1, 33.33333333333333)]),
        ]
    );
}

/// `r0` and `r1` leave gaps; `r2` declares its child branch on an untimed turn,
/// so between its first turn and the branch start nothing in it is live.
fn stepping_source() -> Vec<ReconstructedConversation> {
    let mut r2 = conversation("r2", None, &[2_000.0]);
    let mut declaring = turn(None);
    declaring.spawn_branch.push(SpawnBranch {
        branch_id: "b".into(),
        source_order: 0,
        child_session_ids: vec!["c2".into()],
        background: false,
        mode_fork: true,
        start_timestamp_ms: Some(2_500.0),
        overlaps_parent_issue: false,
    });
    r2.turns.push(declaring);
    vec![
        conversation("r0", None, &[0.0, 400.0]),
        conversation("r1", None, &[1_000.0, 1_400.0]),
        r2,
        conversation("c2", Some("r2"), &[2_500.0, 3_000.0]),
    ]
}

#[test]
fn lanes_after_a_roots_last_turn_step_forward_and_wrap_with_a_lap() {
    // Oracle `step_wrap`: lane 3 enters r1 after its last turn and starts r2;
    // lane 4 enters r2 while nothing is live and wraps to r0 with laps = 1.
    let (layout, lanes) =
        LoopLayout::build(&stepping_source(), &rules(0.2, 0.0, &[1.0], 100.0), 5).unwrap();
    assert_eq!(names(&layout), ["r0", "r1", "r2"]);
    assert_eq!(layout.loop_ms(), 3_000.0);
    assert_eq!(layout.slice_ms(), 600.0);
    assert_eq!(
        entries(&layout),
        [
            (2_800.0, 2, 0),
            (400.0, 0, 0),
            (1_000.0, 1, 0),
            (1_600.0, 2, 0),
            (2_200.0, 0, 1)
        ]
    );
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("r2", 0, 2_800.0, &[("c2", 1, 200.0)]),
            start("r0", 1, 400.0, &[("r0", 1, 0.0)]),
            start("r1", 0, 1_000.0, &[("r1", 0, 0.0)]),
            start("r2", 0, 2_000.0, &[("r2", 0, 0.0)]),
            start("r0", 0, 0.0, &[("r0", 0, 0.0)]),
        ]
    );
}

const STEP_STAMPS: [f64; 15] = [
    0.0, 399.0, 599.999, 600.0, 1_199.0, 1_200.0, 1_999.0, 2_400.0, 2_799.0, 2_800.0, 2_999.0,
    3_000.0, 3_600.0, 4_000.0, 5_800.0,
];

/// `(in_slice, past_slice)` over [`STEP_STAMPS`] for one cursor.
fn grid(layout: &LoopLayout, cursor: &LoopLaneCursor) -> Vec<(bool, bool)> {
    STEP_STAMPS
        .iter()
        .map(|stamp| {
            (
                layout.in_slice(cursor, *stamp),
                layout.past_slice(cursor, *stamp),
            )
        })
        .collect()
}

/// Expand oracle rows: `in` marks the in-slice stamps, `past_from` the first
/// past-slice stamp position.
fn expected(in_slice: &[usize], past_from: usize) -> Vec<(bool, bool)> {
    (0..STEP_STAMPS.len())
        .map(|k| (in_slice.contains(&k), k >= past_from))
        .collect()
}

#[test]
fn slice_membership_matches_the_oracle_grid() {
    // Oracle `step_wrap_grid0`.
    let (layout, _) =
        LoopLayout::build(&stepping_source(), &rules(0.2, 0.0, &[1.0], 100.0), 5).unwrap();
    let cursor = |lane| layout.cursor(lane).unwrap();
    // Lane 0 enters at 2800: its slice is loop place [0, 600) one lap on, so
    // 3000 (place 0) is in and 0 (still burn-in) is not.
    assert_eq!(grid(&layout, &cursor(0)), expected(&[11], 12));
    assert_eq!(grid(&layout, &cursor(1)), expected(&[3, 4], 5));
    assert_eq!(grid(&layout, &cursor(2)), expected(&[5], 6));
    assert_eq!(grid(&layout, &cursor(3)), expected(&[6], 7));
    // Lane 4 starts one lap on, so everything on this lap is past its slice.
    assert_eq!(grid(&layout, &cursor(4)), expected(&[], 0));
    assert!(layout.cursor(5).is_none());
}

#[test]
fn next_root_advances_and_counts_laps() {
    // Oracle `step_wrap_next`: (root, root_index, laps) after each call.
    let (layout, _) =
        LoopLayout::build(&stepping_source(), &rules(0.2, 0.0, &[1.0], 100.0), 5).unwrap();
    let oracle: [[(&str, usize, u64); 4]; 5] = [
        [("r0", 0, 1), ("r1", 1, 1), ("r2", 2, 1), ("r0", 0, 2)],
        [("r1", 1, 0), ("r2", 2, 0), ("r0", 0, 1), ("r1", 1, 1)],
        [("r2", 2, 0), ("r0", 0, 1), ("r1", 1, 1), ("r2", 2, 1)],
        [("r0", 0, 1), ("r1", 1, 1), ("r2", 2, 1), ("r0", 0, 2)],
        [("r1", 1, 1), ("r2", 2, 1), ("r0", 0, 2), ("r1", 1, 2)],
    ];
    for (lane, steps) in oracle.iter().enumerate() {
        let mut cursor = layout.cursor(lane).unwrap();
        for (root, root_index, laps) in steps {
            assert_eq!(layout.next_root(&mut cursor), *root, "lane {lane}");
            assert_eq!(
                (cursor.root_index(), cursor.laps()),
                (*root_index, *laps),
                "lane {lane}"
            );
        }
        // Oracle `step_wrap_grid_after`: every lane is past its slice now.
        assert_eq!(grid(&layout, &cursor), expected(&[], 0), "lane {lane}");
    }
}

#[test]
fn cursor_after_matches_repeated_next_root() {
    let (layout, _) =
        LoopLayout::build(&stepping_source(), &rules(0.2, 0.0, &[1.0], 100.0), 5).unwrap();
    for lane in 0..5 {
        let mut stepped = layout.cursor(lane).unwrap();
        assert_eq!(layout.cursor_after(lane, 0), Some(stepped));
        for advances in 1..=7 {
            layout.next_root(&mut stepped);
            assert_eq!(
                layout.cursor_after(lane, advances),
                Some(stepped),
                "lane {lane}"
            );
        }
    }
    assert_eq!(layout.cursor_after(5, 0), None);
}

/// `(root_index, laps, [(in_slice, past_slice)])` for one cursor position.
type LapRows = (usize, u64, [(bool, bool); 11]);

#[test]
fn one_lane_excludes_burn_in_and_later_laps_by_progress() {
    // Oracle `low` / `low_progress`: a single lane covers the whole 6 s loop,
    // entering at 4500 with 1500 ms of burn-in.
    let source = [
        conversation(
            "r0",
            None,
            &[0.0, 500.0, 1_000.0, 1_500.0, 2_000.0, 2_500.0],
        ),
        conversation(
            "r1",
            None,
            &[
                3_000.0, 3_500.0, 4_000.0, 4_500.0, 5_000.0, 5_500.0, 6_000.0,
            ],
        ),
    ];
    let (layout, lanes) = LoopLayout::build(&source, &rules(1.5, 2.0, &[1.0], 100.0), 1).unwrap();
    assert_eq!(layout.loop_ms(), 6_000.0);
    assert_eq!(layout.slice_ms(), 6_000.0);
    assert_eq!(layout.ramp_ms(), 2_000.0);
    assert_eq!(entries(&layout), [(4_500.0, 1, 0)]);
    assert_eq!(
        starts(&layout, &lanes),
        [start("r1", 3, 4_500.0, &[("r1", 3, 0.0)])]
    );

    let stamps = [
        -1.5, -0.5, 0.0, 1_500.0, 4_499.0, 4_500.0, 5_999.0, 6_000.0, 7_499.0, 10_499.0, 10_500.0,
    ];
    let t = true;
    let f = false;
    // (root_index, laps, [(in_slice, past_slice)]) before each next_root.
    let oracle: [LapRows; 4] = [
        (
            1,
            0,
            [
                (f, f),
                (f, f),
                (f, f),
                (f, f),
                (f, f),
                (f, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
            ],
        ),
        (
            0,
            1,
            [
                (f, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
            ],
        ),
        (
            1,
            1,
            [
                (f, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (t, f),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
            ],
        ),
        (
            0,
            2,
            [
                (t, f),
                (t, f),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
                (f, t),
            ],
        ),
    ];
    let mut cursor = layout.cursor(0).unwrap();
    for (root_index, laps, rows) in oracle {
        assert_eq!((cursor.root_index(), cursor.laps()), (root_index, laps));
        let actual: Vec<_> = stamps
            .iter()
            .map(|stamp| {
                (
                    layout.in_slice(&cursor, *stamp),
                    layout.past_slice(&cursor, *stamp),
                )
            })
            .collect();
        assert_eq!(actual, rows, "laps {laps}");
        layout.next_root(&mut cursor);
    }
}

#[test]
fn the_seam_place_belongs_to_the_last_slice() {
    // Oracle `seam`: with a 1000 ms loop and 3 lanes, the place just short of
    // the loop end divides to slice index 3, which clamps to lane 2.
    let source = [conversation("r", None, &[0.0, 1_000.0])];
    let (layout, lanes) = LoopLayout::build(&source, &rules(0.0, 0.0, &[1.0], 1e6), 3).unwrap();
    let place = 999.999_999_999_999_9_f64;
    assert_eq!(place, f64::from_bits(1_000.0_f64.to_bits() - 1));
    assert_eq!((place / layout.slice_ms()) as usize, 3);
    assert_eq!(layout.slice_ms(), 333.333_333_333_333_3);
    assert_eq!(
        entries(&layout),
        [
            (0.0, 0, 0),
            (333.333_333_333_333_3, 0, 0),
            (666.666_666_666_666_6, 0, 0)
        ]
    );
    assert_eq!(
        starts(&layout, &lanes),
        [
            start("r", 0, 0.0, &[("r", 0, 0.0)]),
            start(
                "r",
                1,
                333.333_333_333_333_3,
                &[("r", 1, 666.666_666_666_666_7)]
            ),
            start(
                "r",
                1,
                666.666_666_666_666_6,
                &[("r", 1, 333.333_333_333_333_37)]
            ),
        ]
    );
    let rows: Vec<_> = (0..3)
        .map(|lane| {
            let cursor = layout.cursor(lane).unwrap();
            (
                layout.in_slice(&cursor, place),
                layout.past_slice(&cursor, place),
            )
        })
        .collect();
    assert_eq!(rows, [(false, true), (false, true), (true, false)]);
}

#[test]
fn turn_timestamps_follow_the_oracle_lookup() {
    // Oracle `step_wrap_turn_ts`.
    let source = stepping_source();
    let index = CanonicalTraceIndex::build(&source).unwrap();
    assert_eq!(index.turn_timestamp_ms("r2", 0), Some(2_000.0));
    assert_eq!(index.turn_timestamp_ms("r2", 1), None);
    assert_eq!(index.turn_timestamp_ms("r2", 2), None);
    assert_eq!(index.turn_timestamp_ms("c2", 1), Some(3_000.0));
    assert_eq!(index.turn_timestamp_ms("missing", 0), None);
}

#[test]
fn unplaceable_pools_are_errors() {
    // Oracle `errors`: ValueError, IndexError and ZeroDivisionError.
    let any = rules(0.0, 0.0, &[1.0], 1.0);
    let mut untimed = conversation("r", None, &[]);
    untimed.turns.push(turn(None));
    assert_eq!(
        LoopLayout::build(&[untimed], &any, 1).unwrap_err(),
        LoopLayoutError::UntimedRoot("r".into())
    );
    assert_eq!(
        LoopLayout::build(&[conversation("c", Some("x"), &[1.0])], &any, 1).unwrap_err(),
        LoopLayoutError::EmptyPool
    );
    assert_eq!(
        LoopLayout::build(&[conversation("r", None, &[5.0])], &any, 1).unwrap_err(),
        LoopLayoutError::ZeroLengthLoop
    );
    assert_eq!(
        LoopLayout::build(&[conversation("r", None, &[0.0, 5.0])], &any, 0).unwrap_err(),
        LoopLayoutError::ZeroConcurrency
    );
    assert_eq!(
        LoopLayoutError::UntimedRoot("r".into()).to_string(),
        "Loop root \"r\" has no turn timestamps."
    );
}

#[test]
fn a_non_finite_timestamp_is_never_in_a_slice() {
    let source = [conversation("r", None, &[0.0, 1_000.0])];
    let (layout, _) = LoopLayout::build(&source, &rules(0.0, 0.0, &[1.0], 1e6), 1).unwrap();
    let cursor = layout.cursor(0).unwrap();
    assert!(!layout.in_slice(&cursor, f64::NAN));
    assert!(!layout.in_slice(&cursor, f64::INFINITY));
}

#[test]
fn layout_round_trips_and_rejects_invalid_wire_values() {
    let (layout, _) =
        LoopLayout::build(&stepping_source(), &rules(0.2, 0.0, &[1.0], 100.0), 5).unwrap();
    let value = serde_json::to_value(&layout).unwrap();
    assert_eq!(
        serde_json::from_value::<LoopLayout>(value.clone()).unwrap(),
        layout
    );

    let mut unknown = value.clone();
    unknown["extra"] = serde_json::json!(1);
    assert!(serde_json::from_value::<LoopLayout>(unknown).is_err());
    let mut lane_unknown = value.clone();
    lane_unknown["lanes"][0]["extra"] = serde_json::json!(1);
    assert!(serde_json::from_value::<LoopLayout>(lane_unknown).is_err());

    for (pointer, bad) in [
        ("/roots", serde_json::json!([])),
        ("/total_roots", serde_json::json!(1)),
        ("/loop_ms", serde_json::json!(0.0)),
        ("/burn_in_ms", serde_json::json!(-1.0)),
        ("/ramp_ms", serde_json::json!(-1.0)),
        ("/lanes", serde_json::json!([])),
        ("/lanes/0/entry_ms", serde_json::json!(3_000.5)),
        ("/lanes/0/root_index", serde_json::json!(3)),
        ("/lanes/0/laps", serde_json::json!(2)),
    ] {
        let mut invalid = value.clone();
        *invalid.pointer_mut(pointer).unwrap() = bad;
        assert!(
            serde_json::from_value::<LoopLayout>(invalid).is_err(),
            "{pointer}"
        );
    }
}
