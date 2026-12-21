// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::{DatasetSource, LoadConfig};
use crate::graph::input::compile_dag_jsonl_input;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Value, json};

use super::*;

/// Two timestamped roots on a 45 s loop.
///
/// - `a` at 0 / 10 / 20 s spawns `s` (1 / 16 s) at turn 0, joined at turn 2.
/// - `b` at 30 / 40 s forks `f` (41 / 45 s) from its terminal turn.
fn fixture() -> Value {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    let mut a0 = turn("a0", 0);
    a0["spawns"] = json!([{"children":["s"],"join_at":2}]);
    a0["forks"] = json!([{"child":"u","background":true}]);
    let mut b1 = turn("b1", 40_000);
    b1["forks"] = json!(["f"]);
    json!([
        {"session_id":"a","turns":[a0, turn("a1", 10_000), turn("a2", 20_000)]},
        {"session_id":"s","turns":[turn("s0", 1_000), turn("s1", 16_000)]},
        {"session_id":"u","turns":[turn("u0", 14_000), turn("u1", 17_000)]},
        {"session_id":"b","turns":[turn("b0", 30_000), b1]},
        {"session_id":"f","turns":[turn("f0", 41_000), turn("f1", 45_000)]},
    ])
}

async fn programs(records: Value) -> Vec<GraphTraceProgram> {
    compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(records)),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    )
    .await
    .expect("compile the loop fixture")
    .programs
}

/// 7 s burn-in, 10 s ramp, one 1-hour set, at most 30 s per lane.
fn rules() -> LoopRules {
    LoopRules::new(7.0, 10.0, vec![1.0], 30.0).expect("valid rules")
}

/// `conversation:turn` labels of a plan's LLM nodes.
fn labels(plan: &GraphTracePlan) -> BTreeSet<String> {
    plan.graph
        .nodes
        .values()
        .filter_map(ExecutableGraphNode::as_llm)
        .map(label)
        .collect()
}

fn label(node: &LlmNode) -> String {
    format!(
        "{}:{}",
        node.metadata["conversation_id"].as_str().unwrap(),
        node.metadata["turn_index"].as_u64().unwrap()
    )
}

fn node_id_of(plan: &GraphTracePlan, wanted: &str) -> String {
    plan.graph
        .nodes
        .iter()
        .find_map(|(id, node)| {
            node.as_llm()
                .filter(|node| label(node) == wanted)
                .map(|_| id.clone())
        })
        .unwrap_or_else(|| panic!("{wanted} is not in the plan"))
}

/// The channel `turn` writes.
fn output_of(plan: &GraphTracePlan, turn: &str) -> String {
    plan.graph.nodes[&node_id_of(plan, turn)]
        .output()
        .to_owned()
}

/// The channels `turn` waits for before it can fire.
fn join_channels(plan: &GraphTracePlan, turn: &str) -> Vec<String> {
    plan.graph.nodes[&node_id_of(plan, turn)]
        .input_requirements()
        .iter()
        .map(|requirement| requirement.channel.clone())
        .collect()
}

#[tokio::test]
async fn lanes_enter_at_their_loop_instants_and_prime_every_live_chain() {
    let plan = GraphLoopPlan::build(&programs(fixture()).await, &rules(), 2, false).unwrap();
    let layout = plan.layout();
    assert_eq!(layout.roots(), ["a", "b"]);
    assert_eq!(layout.loop_ms(), 45_000.0);
    assert_eq!(layout.slice_ms(), 22_500.0);
    // (lane * slice - burn_in) mod loop.
    assert_eq!(layout.lanes()[0].entry_ms, 38_000.0);
    assert_eq!(layout.lanes()[0].root_index, 1);
    assert_eq!(layout.lanes()[1].entry_ms, 15_500.0);
    assert_eq!(layout.lanes()[1].root_index, 0);

    // Lane 0 enters `b` at 38 s: its fork has not started yet.
    let lanes = plan.lanes();
    assert_eq!(
        labels(&lanes[0].first),
        BTreeSet::from(["b:1".into(), "f:0".into(), "f:1".into()])
    );
    // Lane 1 enters `a` at 15.5 s: the root waits at its join and the spawned
    // child is mid-chain.
    assert_eq!(
        labels(&lanes[1].first),
        BTreeSet::from(["a:2".into(), "s:1".into(), "u:1".into()])
    );

    // One primer per chain live at the entry, root chain first, at the
    // oracle ramp offsets `ramp * position / n` over all four primers. The
    // children follow agent depth, then catalog order: `a`'s turn 0 declares
    // its background fork `u` before its spawn `s` (forks before spawns, as
    // the oracle's `_desugar_forks` emits them), so `u` takes the earlier
    // ramp position.
    assert_eq!(plan.primer_requests(), 4);
    let primer_offsets = |lane: usize| -> Vec<(String, Option<f64>)> {
        let primer = lanes[lane].primer.as_ref().expect("lane has primers");
        let mut rows: Vec<(String, Option<f64>)> = primer
            .graph
            .edges
            .iter()
            .map(|edge| {
                assert_eq!(edge.source, START_NODE_ID);
                let node = primer.graph.nodes[&edge.target].as_llm().unwrap();
                assert_eq!(node.max_tokens, Some(1));
                assert!(node.inputs.is_empty());
                assert_eq!(node.metadata[LOOP_PRIMER_METADATA], json!(true));
                (label(node), edge.min_start_delay_us)
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    };
    assert_eq!(primer_offsets(0), vec![("b:0".into(), None)]);
    let ramp_us = |position: f64| (10_000.0 - 10_000.0 * (1.0 - position / 4.0)) * 1_000.0;
    assert_eq!(
        primer_offsets(1),
        vec![
            ("a:1".into(), Some(ramp_us(1.0))),
            ("s:0".into(), Some(ramp_us(3.0))),
            ("u:0".into(), Some(ramp_us(2.0))),
        ]
    );
    // The chop re-roots each live chain at its recorded offset from the entry.
    let s1 = node_id_of(&lanes[1].first, "s:1");
    let reroot = lanes[1]
        .first
        .graph
        .edges
        .iter()
        .find(|edge| edge.target == s1)
        .unwrap();
    assert_eq!(reroot.source, START_NODE_ID);
    assert_eq!(reroot.min_start_delay_us, Some(500_000.0));
}

/// Pins the depth-1 sibling primer order to the oracle's authored declaration
/// order through the real `dag_jsonl` lowering, so a lowering that stopped
/// allocating node ids depth first, or an order keyed on conversation ids
/// (the declaration order below differs from lexical id order), fails it.
#[tokio::test]
async fn sibling_primers_ramp_in_authored_declaration_order() {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    // Root `r` (0 / 10 / 20 s): turn 0 declares a background fork `delta`
    // and a spawn of `zeta` then `alpha`; turn 1 spawns `beta`; both spawns
    // join at turn 2. Every chain has a turn on each side of the 13 s entry.
    let mut r0 = turn("r0", 0);
    r0["forks"] = json!([{"child":"delta","background":true}]);
    r0["spawns"] = json!([{"children":["zeta","alpha"],"join_at":2}]);
    let mut r1 = turn("r1", 10_000);
    r1["spawns"] = json!([{"children":["beta"],"join_at":2}]);
    let records = json!([
        {"session_id":"r","turns":[r0, r1, turn("r2", 20_000)]},
        {"session_id":"zeta","turns":[turn("z0", 1_000), turn("z1", 15_000)]},
        {"session_id":"alpha","turns":[turn("a0", 2_000), turn("a1", 16_000)]},
        {"session_id":"delta","turns":[turn("d0", 3_000), turn("d1", 17_000)]},
        {"session_id":"beta","turns":[turn("b0", 11_000), turn("b1", 18_000)]},
    ]);
    let plan = GraphLoopPlan::build(&programs(records).await, &rules(), 1, false).unwrap();
    let lane = &plan.layout().lanes()[0];
    assert_eq!(lane.entry_ms, 13_000.0, "(0 - burn-in) mod the 20 s loop");

    let primer = plan.lanes()[0].primer.as_ref().expect("lane has primers");
    let mut ramp: Vec<(f64, String)> = primer
        .graph
        .edges
        .iter()
        .map(|edge| {
            let node = primer.graph.nodes[&edge.target].as_llm().unwrap();
            (edge.min_start_delay_us.unwrap_or(0.0), label(node))
        })
        .collect();
    ramp.sort_by(|a, b| a.0.total_cmp(&b.0));
    let order: Vec<&str> = ramp.iter().map(|(_, label)| label.as_str()).collect();
    // Oracle `_snapshot_for`: the root state, then the root's `branches` in
    // declaration order (forks before spawns per turn, turns ascending), each
    // branch's `child_conversation_ids` in declaration order.
    assert_eq!(
        order,
        ["r:1", "delta:0", "zeta:0", "alpha:0", "beta:0"],
        "ramp offsets {ramp:?}"
    );
}

/// `lineage_session:turn_index@agent_depth` of an LLM node. Unlike [`label`]
/// it tells the copies of a repeated conversation apart: every copy shares
/// the catalog `conversation_id`, but the lowering gives each expansion its
/// own lineage session (`x`, then `x#<occurrence>`).
fn lineage_label(node: &LlmNode) -> String {
    format!(
        "{}:{}@{}",
        node.metadata["lineage_session"].as_str().unwrap(),
        node.metadata["turn_index"].as_u64().unwrap(),
        node.metadata["agent_depth"].as_u64().unwrap()
    )
}

/// Lane 0's primers in ramp order, as [`lineage_label`]s.
fn primer_ramp(plan: &GraphLoopPlan) -> Vec<String> {
    let primer = plan.lanes()[0].primer.as_ref().expect("lane has primers");
    let mut ramp: Vec<(f64, String)> = primer
        .graph
        .edges
        .iter()
        .map(|edge| {
            assert_eq!(edge.source, START_NODE_ID);
            let node = primer.graph.nodes[&edge.target].as_llm().unwrap();
            assert_eq!(node.max_tokens, Some(1));
            assert_eq!(node.metadata[LOOP_PRIMER_METADATA], json!(true));
            (edge.min_start_delay_us.unwrap_or(0.0), lineage_label(node))
        })
        .collect();
    ramp.sort_by(|a, b| a.0.total_cmp(&b.0));
    let offsets: Vec<f64> = ramp.iter().map(|(offset, _)| *offset).collect();
    assert!(
        offsets.windows(2).all(|pair| pair[0] < pair[1]),
        "every primer takes its own ramp position: {ramp:?}"
    );
    ramp.into_iter().map(|(_, label)| label).collect()
}

/// A conversation SPAWNed by more than one branch primes once per reference,
/// in authored declaration order (oracle `_snapshot_for`: one state per
/// branch reference), through the real `dag_jsonl` lowering. Only FORK
/// children need a single parent, so `x` may be spawned twice.
#[tokio::test]
async fn repeated_spawn_primes_every_reference_in_declaration_order() {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    // Root `r` (0 / 5 / 10 / 20 s) spawns `x` at turn 0, `y` at turn 1 and `x`
    // again at turn 2, all joined at turn 3. Every copy has a turn on each
    // side of the 13 s entry.
    let mut r0 = turn("r0", 0);
    r0["spawns"] = json!([{"children":["x"],"join_at":3}]);
    let mut r1 = turn("r1", 5_000);
    r1["spawns"] = json!([{"children":["y"],"join_at":3}]);
    let mut r2 = turn("r2", 10_000);
    r2["spawns"] = json!([{"children":["x"],"join_at":3}]);
    let records = json!([
        {"session_id":"r","turns":[r0, r1, r2, turn("r3", 20_000)]},
        {"session_id":"x","turns":[turn("x0", 11_000), turn("x1", 15_000)]},
        {"session_id":"y","turns":[turn("y0", 12_000), turn("y1", 16_000)]},
    ]);
    let plan = GraphLoopPlan::build(&programs(records).await, &rules(), 1, false).unwrap();
    assert_eq!(
        plan.layout().lanes()[0].entry_ms,
        13_000.0,
        "(0 - burn-in) mod the 20 s loop"
    );
    assert_eq!(plan.primer_requests(), 4);
    assert_eq!(
        primer_ramp(&plan),
        ["r:2@0", "x:0@1", "y:0@1", "x#3:0@1"],
        "r, then x, y, x in declaration order; each copy of x primes"
    );
}

/// The copies of a conversation referenced at two depths each prime at their
/// own depth: the root's copy of `x` among the depth-1 primers, the copy `y`
/// spawns after every depth-1 primer — including `z`, which the lowering
/// allocates after that deeper copy.
#[tokio::test]
async fn repeated_spawn_at_two_depths_primes_each_copy_at_its_own_depth() {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    // Root `r` (0 / 5 / 10 / 20 s) spawns `x` at turn 0, `y` at turn 1 and
    // `z` at turn 2, all joined at turn 3; `y` spawns `x` at its turn 0,
    // joined at its turn 1. Every chain straddles the 13 s entry.
    let mut r0 = turn("r0", 0);
    r0["spawns"] = json!([{"children":["x"],"join_at":3}]);
    let mut r1 = turn("r1", 5_000);
    r1["spawns"] = json!([{"children":["y"],"join_at":3}]);
    let mut r2 = turn("r2", 10_000);
    r2["spawns"] = json!([{"children":["z"],"join_at":3}]);
    let mut y0 = turn("y0", 6_000);
    y0["spawns"] = json!([{"children":["x"],"join_at":1}]);
    let records = json!([
        {"session_id":"r","turns":[r0, r1, r2, turn("r3", 20_000)]},
        {"session_id":"x","turns":[turn("x0", 11_000), turn("x1", 15_000)]},
        {"session_id":"y","turns":[y0, turn("y1", 16_000)]},
        {"session_id":"z","turns":[turn("z0", 12_000), turn("z1", 17_000)]},
    ]);
    let plan = GraphLoopPlan::build(&programs(records).await, &rules(), 1, false).unwrap();
    assert_eq!(plan.layout().lanes()[0].entry_ms, 13_000.0);
    assert_eq!(plan.primer_requests(), 5);
    assert_eq!(
        primer_ramp(&plan),
        ["r:2@0", "x:0@1", "y:0@1", "z:0@1", "x#3:0@2"],
        "each copy of x primes at its own depth"
    );
}

#[test]
fn lowering_order_is_numeric_past_the_padding_width() {
    let mut ids = ["n100000000", "n99999999", "n00000002", "n00000010"];
    ids.sort_by_key(|id| lowering_order(id));
    assert_eq!(ids, ["n00000002", "n00000010", "n99999999", "n100000000"]);
}

#[tokio::test]
async fn burst_anchors_only_the_earliest_live_chain_and_primes_at_once() {
    let plan = GraphLoopPlan::build(&programs(fixture()).await, &rules(), 2, true).unwrap();
    for lane in plan.lanes() {
        for edge in &lane.primer.as_ref().unwrap().graph.edges {
            assert_eq!(edge.min_start_delay_us, None);
        }
    }
    let start_delay = |lane: usize, turn: &str| {
        let first = &plan.lanes()[lane].first;
        let node_id = node_id_of(first, turn);
        first
            .graph
            .edges
            .iter()
            .find(|edge| edge.source == START_NODE_ID && edge.target == node_id)
            .unwrap_or_else(|| panic!("{turn} is not dispatchable at the lane entry"))
            .min_start_delay_us
    };
    assert_eq!(start_delay(0, "b:1"), Some(0.0));
    assert_eq!(start_delay(1, "s:1"), Some(0.0));
    assert_eq!(
        start_delay(1, "u:1"),
        Some(1_000_000.0),
        "the second live chain keeps its recorded offset from the first"
    );
    // Lane 1's root waits at its join on the live `s:1` through the real
    // chop, and its join deadline (20 s, 4.5 s after the 15.5 s entry) shifts
    // by the same 0.5 s anchor (oracle `join_release_delays_ms`).
    let first = &plan.lanes()[1].first;
    assert_eq!(join_channels(first, "a:2"), [output_of(first, "s:1")]);
    assert_eq!(start_delay(1, "a:2"), Some(4_000_000.0));
}

/// A root whose spawned child finished before the lane entry resumes ungated:
/// nothing the chopped instance runs writes its join channel, so the chop
/// drops the join and the parent is the lane's leading request.
#[tokio::test]
async fn a_join_whose_children_all_finished_before_the_entry_leads_the_lane() {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    // `p` (0 / 10 / 20 s) spawns `c` (1 / 5 s) at turn 0 and joins it at
    // turn 2. One lane on the 20 s loop enters at (0 - 7 s) mod 20 s = 13 s.
    let mut p0 = turn("p0", 0);
    p0["spawns"] = json!([{"children":["c"],"join_at":2}]);
    let records = json!([
        {"session_id":"p","turns":[p0, turn("p1", 10_000), turn("p2", 20_000)]},
        {"session_id":"c","turns":[turn("c0", 1_000), turn("c1", 5_000)]},
    ]);
    for burst in [false, true] {
        let plan =
            GraphLoopPlan::build(&programs(records.clone()).await, &rules(), 1, burst).unwrap();
        assert_eq!(plan.layout().lanes()[0].entry_ms, 13_000.0);
        let first = &plan.lanes()[0].first;
        assert_eq!(labels(first), BTreeSet::from(["p:2".into()]));
        assert!(join_channels(first, "p:2").is_empty(), "burst={burst}");
        let p2 = node_id_of(first, "p:2");
        let delays: Vec<Option<f64>> = first
            .graph
            .edges
            .iter()
            .filter(|edge| edge.source == START_NODE_ID && edge.target == p2)
            .map(|edge| edge.min_start_delay_us)
            .collect();
        // Recorded 7 s after the entry; burst anchors the ungated parent,
        // the lane's only request, at zero.
        let expected = if burst { 0.0 } else { 7_000_000.0 };
        assert_eq!(delays, [Some(expected)], "burst={burst}");
        // Only the root chain is live at the entry: `c` finished before it.
        let primer = plan.lanes()[0].primer.as_ref().expect("the root primes");
        assert_eq!(labels(primer), BTreeSet::from(["p:1".into()]));
    }
}

#[tokio::test]
async fn burst_anchor_skips_join_gated_parents_but_shifts_their_deadlines() {
    let plan = GraphLoopPlan::build(&programs(fixture()).await, &rules(), 2, false).unwrap();
    let first = &plan.lanes()[1].first;
    let mut graph = first.graph.clone();
    let joined = node_id_of(first, "a:2");
    // The chop keeps `a:2`'s join on its live child `s:1`: the gated parent
    // the oracle calls `waiting_on_children`.
    assert_eq!(join_channels(first, "a:2"), [output_of(first, "s:1")]);
    graph.edges.push(StaticEdge {
        source: START_NODE_ID.to_owned(),
        target: joined.clone(),
        delay_after_predecessor_us: None,
        min_start_delay_us: Some(1.0),
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    });

    let anchored = anchor_leading_start_offsets(&graph);
    let delay = |turn: &str| {
        let target = node_id_of(first, turn);
        anchored
            .edges
            .iter()
            .find(|edge| edge.source == START_NODE_ID && edge.target == target)
            .unwrap()
            .min_start_delay_us
    };
    // The joined parent `a:2` waits for its children's channels, so even its
    // injected 1 µs `START` delay cannot select the anchor: the earliest
    // dispatchable chain `s:1` (0.5 s after the entry) does.
    assert_eq!(delay("s:1"), Some(0.0));
    assert_eq!(delay("u:1"), Some(1_000_000.0));
    // Its join deadlines still shift by that anchor, as every request of the
    // lane does (`join_release_delays_ms` in the Python oracle @ a56e98737861): the chop's re-root at 4.5 s
    // lands at 4 s and the injected edge clamps at zero.
    let mut joined_delays: Vec<f64> = anchored
        .edges
        .iter()
        .filter(|edge| edge.source == START_NODE_ID && edge.target == joined)
        .map(|edge| edge.min_start_delay_us.expect("a recorded join deadline"))
        .collect();
    joined_delays.sort_by(f64::total_cmp);
    assert_eq!(joined_delays, [0.0, 4_000_000.0]);
}

#[tokio::test]
async fn burst_ignores_start_edges_to_nodes_with_a_real_predecessor() {
    let plan = GraphLoopPlan::build(&programs(fixture()).await, &rules(), 2, false).unwrap();
    // Lane 0 enters `b` at 38 s: `b:1` (40 s) is re-rooted on `START`, and the
    // fork chain `f:0` -> `f:1` keeps its static predecessors.
    let first = &plan.lanes()[0].first;
    let mut graph = first.graph.clone();
    let f1 = node_id_of(first, "f:1");
    graph.edges.push(StaticEdge {
        source: START_NODE_ID.to_owned(),
        target: f1.clone(),
        delay_after_predecessor_us: None,
        min_start_delay_us: Some(1.0),
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    });

    let anchored = anchor_leading_start_offsets(&graph);
    let start_delays = |target: &str| -> Vec<Option<f64>> {
        anchored
            .edges
            .iter()
            .filter(|edge| edge.source == START_NODE_ID && edge.target == target)
            .map(|edge| edge.min_start_delay_us)
            .collect()
    };
    // `b:1` anchors at zero; the 1 us edge into `f:1`, which waits on `f:0`,
    // neither selects the anchor nor shifts.
    assert_eq!(start_delays(&node_id_of(first, "b:1")), [Some(0.0)]);
    assert_eq!(start_delays(&f1), [Some(1.0)]);
}

#[tokio::test]
async fn stamping_follows_the_lane_cursor_through_laps() {
    let plan = GraphLoopPlan::build(&programs(fixture()).await, &rules(), 2, false).unwrap();
    let layout = plan.layout();
    let stamped = |plan_in: &GraphTracePlan, cursor: &LoopLaneCursor| {
        let mut instance = plan_in.clone();
        let stamp = plan.stamp_instance(&mut instance, cursor);
        let mut inside = BTreeSet::new();
        let mut outside = BTreeSet::new();
        for node in instance
            .graph
            .nodes
            .values()
            .filter_map(|node| node.as_llm())
        {
            match (
                node.metadata.get(LOOP_SLICE_LANE_METADATA),
                node.metadata.get(LOOP_OUTSIDE_SLICE_METADATA),
            ) {
                (Some(lane), None) => {
                    assert_eq!(lane.as_u64(), Some(cursor.lane() as u64));
                    inside.insert(label(node));
                }
                (None, Some(flag)) => {
                    assert_eq!(flag, &json!(true));
                    outside.insert(label(node));
                }
                other => panic!("{} stamped {other:?}", label(node)),
            }
        }
        let past: BTreeSet<String> = stamp
            .past_slice_nodes
            .iter()
            .map(|id| label(instance.graph.nodes[id].as_llm().unwrap()))
            .collect();
        (inside, outside, past)
    };
    let set = |items: &[&str]| items.iter().map(|item| (*item).to_owned()).collect();

    // Lane 0: first `b` (lap 0), then `a` on lap 1, then `b` again.
    let mut lane0 = layout.cursor(0).unwrap();
    let (inside, outside, past) = stamped(&plan.lanes()[0].first, &lane0);
    assert_eq!(inside, set(&["f:1"]));
    assert_eq!(outside, set(&["b:1", "f:0"]));
    assert!(past.is_empty());
    assert_eq!(layout.next_root(&mut lane0), "a");
    assert_eq!(lane0.laps(), 1);
    let (inside, outside, past) = stamped(plan.root_plan(0).unwrap(), &lane0);
    assert_eq!(
        inside,
        set(&["a:0", "a:1", "a:2", "s:0", "s:1", "u:0", "u:1"])
    );
    assert!(outside.is_empty());
    assert!(past.is_empty());
    assert_eq!(layout.next_root(&mut lane0), "b");
    let (inside, _, past) = stamped(plan.root_plan(1).unwrap(), &lane0);
    assert!(inside.is_empty());
    assert_eq!(past, set(&["b:0", "b:1", "f:0", "f:1"]));

    // Lane 1: chopped `a`, then `b` in its slice; the loop seam `f:1` belongs
    // to lane 0's slice and is the request that ends lane 1's.
    let mut lane1 = layout.cursor(1).unwrap();
    let (inside, outside, past) = stamped(&plan.lanes()[1].first, &lane1);
    assert!(inside.is_empty());
    assert_eq!(outside, set(&["a:2", "s:1", "u:1"]));
    assert!(past.is_empty());
    assert_eq!(layout.next_root(&mut lane1), "b");
    let (inside, outside, past) = stamped(plan.root_plan(1).unwrap(), &lane1);
    assert_eq!(inside, set(&["b:0", "b:1", "f:0"]));
    assert_eq!(outside, set(&["f:1"]));
    assert_eq!(past, set(&["f:1"]));
}

#[tokio::test]
async fn untimed_turns_are_stamped_outside_every_slice() {
    let mut records = fixture();
    records[1]["turns"][1]
        .as_object_mut()
        .unwrap()
        .remove("timestamp");
    let plan = GraphLoopPlan::build(&programs(records).await, &rules(), 2, false).unwrap();
    let mut cursor = plan.layout().cursor(0).unwrap();
    plan.layout().next_root(&mut cursor);
    let mut instance = plan.root_plan(0).unwrap().clone();
    let stamp = plan.stamp_instance(&mut instance, &cursor);
    let untimed = &stamp.untimed_nodes;
    assert_eq!(untimed.len(), 1);
    let node = instance.graph.nodes[&untimed[0]].as_llm().unwrap();
    assert_eq!(label(node), "s:1");
    assert_eq!(node.metadata[LOOP_OUTSIDE_SLICE_METADATA], json!(true));
}

#[tokio::test]
async fn a_root_without_timestamps_fails_closed() {
    let records = json!([
        {"session_id":"timed","turns":[{"messages":[{"role":"user","content":"x"}],"timestamp":0}]},
        {"session_id":"bare","turns":[{"messages":[{"role":"user","content":"y"}]}]},
    ]);
    let error = GraphLoopPlan::build(&programs(records).await, &rules(), 1, false).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Loop root \"bare\" has no turn timestamps."),
        "{error:#}"
    );
}
