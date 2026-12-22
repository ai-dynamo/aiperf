// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::agentx::scenario::LoopRules;
use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::{DatasetSource, LoadConfig};
use crate::graph::input::compile_dag_jsonl_input;
use aiperf_core::model::graph::input::{LOOP_PRIMER_METADATA, LOOP_SLICE_LANE_METADATA};
use aiperf_core::model::graph::model::LlmNode;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_test_support::tracing_capture::capture_logs;
use futures::FutureExt;
use serde_json::{Value, json};

use super::*;

/// Two timestamped roots on a 45 s loop (the `loop_plan` fixture): `a` at
/// 0 / 10 / 20 s spawns `s` (1 / 16 s), `b` at 30 / 40 s forks `f` (41 / 45 s).
/// With a 7 s burn-in, lane 0 enters `b` at 38 s and lane 1 enters `a` at 15.5 s.
fn fixture() -> Value {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    let mut a0 = turn("a0", 0);
    a0["spawns"] = json!([{"children":["s"],"join_at":2}]);
    let mut b1 = turn("b1", 40_000);
    b1["forks"] = json!(["f"]);
    json!([
        {"session_id":"a","turns":[a0, turn("a1", 10_000), turn("a2", 20_000)]},
        {"session_id":"s","turns":[turn("s0", 1_000), turn("s1", 16_000)]},
        {"session_id":"b","turns":[turn("b0", 30_000), b1]},
        {"session_id":"f","turns":[turn("f0", 41_000), turn("f1", 45_000)]},
    ])
}

async fn replay() -> LoopReplay {
    replay_of(fixture()).await
}

async fn replay_of(rows: Value) -> LoopReplay {
    LoopReplay::new(plan_of(rows).await, GraphTraceInstanceSequence::default())
}

async fn plan_of(rows: Value) -> Arc<GraphLoopPlan> {
    let bundle = compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(rows)),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    )
    .await
    .expect("compile the loop fixture");
    let rules = LoopRules::new(7.0, 10.0, vec![1.0], 30.0).expect("valid rules");
    Arc::new(GraphLoopPlan::build(&bundle.programs, &rules, 2, false).expect("loop plan"))
}

/// The next ready program, failing when the source would park.
fn ready(replay: &LoopReplay) -> GraphTraceProgram {
    replay
        .next_trace()
        .now_or_never()
        .expect("a ready instance never parks")
        .expect("source error")
        .expect("the loop is not finished")
}

fn parks(replay: &LoopReplay) -> bool {
    replay.next_trace().now_or_never().is_none()
}

fn label(node: &LlmNode) -> String {
    format!(
        "{}:{}",
        node.metadata["conversation_id"].as_str().unwrap(),
        node.metadata["turn_index"].as_u64().unwrap()
    )
}

fn node_id(program: &GraphTraceProgram, wanted: &str) -> String {
    program
        .profiling
        .graph
        .nodes
        .iter()
        .find_map(|(id, node)| {
            node.as_llm()
                .filter(|n| label(n) == wanted)
                .map(|_| id.clone())
        })
        .unwrap_or_else(|| panic!("{wanted} is not in {}", program.profiling.trace.id))
}

fn template(program: &GraphTraceProgram) -> &str {
    let id = program.profiling.trace.id.as_str();
    aiperf_core::model::graph::model::graph_trace_instance_template_id(id).unwrap_or_else(|| {
        id.split("::")
            .next()
            .expect("instance ids start with their template")
    })
}

#[tokio::test]
async fn primers_go_first_and_hold_every_lane_until_they_settle() {
    let replay = replay().await;
    let primer_b = ready(&replay);
    let primer_a = ready(&replay);
    assert_eq!(template(&primer_b), "b");
    assert_eq!(template(&primer_a), "a");
    for primer in [&primer_b, &primer_a] {
        assert!(primer.request_identity.is_none());
        for node in primer.profiling.graph.nodes.values() {
            let node = node.as_llm().unwrap();
            assert_eq!(node.max_tokens, Some(1));
            assert!(node.metadata.contains_key(LOOP_PRIMER_METADATA));
        }
    }
    // The oracle's WARMUP barrier: no lane starts while a primer is in flight.
    assert!(parks(&replay));
    replay.on_trace_complete(&primer_b.profiling.trace.id);
    assert!(parks(&replay));
    replay.on_trace_complete(&primer_a.profiling.trace.id);

    // Each lane's first replay continues its primer's identity, so it reaches
    // the prefix the primer built under the same cache-bust marker.
    let lane0 = ready(&replay);
    assert_eq!(template(&lane0), "b");
    assert_eq!(
        lane0.request_identity.as_deref(),
        Some(primer_b.profiling.trace.id.as_str())
    );
    let lane1 = ready(&replay);
    assert_eq!(template(&lane1), "a");
    assert_eq!(
        lane1.request_identity.as_deref(),
        Some(primer_a.profiling.trace.id.as_str())
    );
    assert!(parks(&replay), "both lanes are busy");
}

#[tokio::test]
async fn warmup_ends_before_profiling_and_hands_over_primer_identities() {
    let plan = plan_of(fixture()).await;
    let warmup = LoopReplay::new_warmup(plan.clone(), GraphTraceInstanceSequence::default());
    let primers = [ready(&warmup), ready(&warmup)];
    assert!(parks(&warmup), "warmup waits for its primers to settle");
    for primer in &primers {
        warmup.on_trace_complete(&primer.profiling.trace.id);
    }
    assert!(
        warmup
            .next_trace()
            .now_or_never()
            .expect("drained warmup finishes instead of parking")
            .expect("warmup source")
            .is_none(),
        "warmup never admits profiling work"
    );

    let profiling = warmup.for_profiling(plan, GraphTraceInstanceSequence::default());
    for (primer, expected_template) in primers.iter().zip(["b", "a"]) {
        let replay = ready(&profiling);
        assert_eq!(template(&replay), expected_template);
        assert_eq!(
            replay.request_identity.as_deref(),
            Some(primer.profiling.trace.id.as_str())
        );
    }
}

/// Phases are prepared before WARMUP runs, so PROFILING's driver exists while
/// every primer is still pending. The barrier is enforced when PROFILING
/// draws: a primer WARMUP never issued fails the phase, a primer still in
/// flight parks it, and a drained WARMUP lets it replay (never a primer).
#[tokio::test]
async fn profiling_enforces_the_warmup_barrier_when_it_draws() {
    let plan = plan_of(fixture()).await;
    // Production order: both drivers exist before WARMUP yields anything.
    let warmup = LoopReplay::new_warmup(plan.clone(), GraphTraceInstanceSequence::default());
    let profiling = warmup.for_profiling(plan, GraphTraceInstanceSequence::default());

    let error = profiling
        .next_trace()
        .now_or_never()
        .expect("an unissued primer fails at once")
        .expect_err("PROFILING must not draw while a primer was never issued");
    assert!(error.0.contains("2 primer(s) never issued"), "{}", error.0);

    let primers = [ready(&warmup), ready(&warmup)];
    assert!(parks(&profiling), "PROFILING waits for primers in flight");
    warmup.on_trace_complete(&primers[0].profiling.trace.id);
    assert!(parks(&profiling), "one primer is still in flight");
    warmup.on_trace_complete(&primers[1].profiling.trace.id);

    let replay = ready(&profiling);
    assert!(replay.request_identity.is_some());
    assert!(
        replay.profiling.graph.nodes.values().all(|node| !node
            .as_llm()
            .unwrap()
            .metadata
            .contains_key(LOOP_PRIMER_METADATA)),
        "PROFILING never yields a primer"
    );
}

/// The ordered drain's terminal and the execution release can arrive in either
/// order. Each primer settles exactly once whichever comes first, a repeated
/// release is ignored, and WARMUP still ends so PROFILING can open the lanes.
#[tokio::test]
async fn warmup_primers_settle_once_under_either_drain_order() {
    let plan = plan_of(fixture()).await;
    let warmup = LoopReplay::new_warmup(plan.clone(), GraphTraceInstanceSequence::default());
    let profiling = warmup.for_profiling(plan, GraphTraceInstanceSequence::default());
    let primers = [ready(&warmup), ready(&warmup)];
    let ids = primers
        .each_ref()
        .map(|primer| primer.profiling.trace.id.clone());

    // Drain terminal before the release for the first primer.
    warmup.trace_finished(&ids[0]);
    warmup.on_trace_complete(&ids[0]);
    warmup.on_trace_complete(&ids[0]);
    assert!(parks(&profiling), "the second primer is still in flight");
    // Release before the drain terminal for the second; a repeated release
    // must not settle a primer twice.
    warmup.on_trace_complete(&ids[1]);
    warmup.on_trace_complete(&ids[1]);
    warmup.trace_finished(&ids[1]);

    assert!(
        warmup
            .next_trace()
            .now_or_never()
            .expect("drained warmup finishes instead of parking")
            .expect("warmup source")
            .is_none()
    );
    for id in &ids {
        let replay = ready(&profiling);
        assert_eq!(replay.request_identity.as_deref(), Some(id.as_str()));
    }
    assert!(parks(&profiling), "both lanes are busy");
}

/// Lanes that enter exactly at a root's first turn have nothing to prime: the
/// empty WARMUP ends at once, and PROFILING opens every lane with no
/// continued primer identity.
#[tokio::test]
async fn an_all_unprimed_loop_has_an_empty_warmup_and_profiles_every_lane() {
    // 45 s loop with a 7 s burn-in and two lanes: lane 0 enters at 38 s and
    // lane 1 at 15.5 s, each exactly where a root starts.
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    let plan = plan_of(json!([
        {"session_id":"a","turns":[turn("a0", 0), turn("a1", 10_000)]},
        {"session_id":"c","turns":[turn("c0", 15_500), turn("c1", 20_000)]},
        {"session_id":"b","turns":[turn("b0", 38_000), turn("b1", 45_000)]},
    ]))
    .await;
    assert_eq!(plan.primer_requests(), 0);
    let warmup = LoopReplay::new_warmup(plan.clone(), GraphTraceInstanceSequence::default());
    assert!(
        warmup
            .next_trace()
            .now_or_never()
            .expect("an empty warmup ends instead of parking")
            .expect("warmup source")
            .is_none()
    );
    let profiling = warmup.for_profiling(plan, GraphTraceInstanceSequence::default());
    let lanes = [ready(&profiling), ready(&profiling)];
    assert_eq!(
        lanes.iter().map(template).collect::<Vec<_>>(),
        ["b", "c"],
        "lane 0 enters b, lane 1 enters c"
    );
    assert!(lanes.iter().all(|lane| lane.request_identity.is_none()));
    assert!(parks(&profiling), "both lanes are busy");
}

/// Sorted `lineage_session:turn_index` labels of a program's LLM nodes. Every
/// copy of a repeated conversation shares the catalog `conversation_id`, so
/// only the lineage session tells the copies apart.
fn lineage_labels(program: &GraphTraceProgram) -> Vec<String> {
    let mut labels: Vec<String> = program
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| node.as_llm())
        .map(|node| {
            format!(
                "{}:{}",
                node.metadata["lineage_session"].as_str().unwrap(),
                node.metadata["turn_index"].as_u64().unwrap()
            )
        })
        .collect();
    labels.sort();
    labels
}

/// Root `r` (0 / 5 / 10 / 20 s) spawns `x` at turn 0, `y` at turn 1 and `x`
/// again at turn 2, all joined at turn 3. On the 20 s loop with a 7 s burn-in,
/// lane 0 enters at 13 s with `r`, both copies of `x` and `y` mid-chain; lane
/// 1 enters at 3 s with only `r` live.
fn repeated_spawn_rows() -> Value {
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    let mut r0 = turn("r0", 0);
    r0["spawns"] = json!([{"children":["x"],"join_at":3}]);
    let mut r1 = turn("r1", 5_000);
    r1["spawns"] = json!([{"children":["y"],"join_at":3}]);
    let mut r2 = turn("r2", 10_000);
    r2["spawns"] = json!([{"children":["x"],"join_at":3}]);
    json!([
        {"session_id":"r","turns":[r0, r1, r2, turn("r3", 20_000)]},
        {"session_id":"x","turns":[turn("x0", 11_000), turn("x1", 15_000)]},
        {"session_id":"y","turns":[turn("y0", 12_000), turn("y1", 16_000)]},
    ])
}

/// A conversation SPAWNed twice primes once per reference: lane 0's primer
/// instance carries a node for each copy of `x` (lineage sessions `x` and
/// `x#3`, both `conversation_id = "x"`), and the lane's first replay continues
/// the primer's identity with both copies' remainders, each under its own
/// lineage session.
#[tokio::test]
async fn a_repeated_spawn_primes_each_copy_and_the_first_replay_continues_each() {
    let replay = replay_of(repeated_spawn_rows()).await;

    let primer = ready(&replay);
    assert_eq!(lineage_labels(&primer), ["r:2", "x#3:0", "x:0", "y:0"]);
    let x_copies = primer
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| node.as_llm())
        .filter(|node| node.metadata["conversation_id"] == json!("x"))
        .count();
    assert_eq!(x_copies, 2, "both copies of x prime, not one merged chain");
    let lane1_primer = ready(&replay);
    assert_eq!(lineage_labels(&lane1_primer), ["r:0"]);
    replay.on_trace_complete(&primer.profiling.trace.id);
    replay.on_trace_complete(&lane1_primer.profiling.trace.id);

    let lane0 = ready(&replay);
    assert_eq!(
        lane0.request_identity.as_deref(),
        Some(primer.profiling.trace.id.as_str())
    );
    assert_eq!(lineage_labels(&lane0), ["r:3", "x#3:1", "x:1", "y:1"]);
}

#[tokio::test]
async fn each_lane_recycles_into_its_own_next_root_with_laps() {
    let replay = replay().await;
    for _ in 0..2 {
        let primer = ready(&replay);
        replay.on_trace_complete(&primer.profiling.trace.id);
    }
    let lane0 = ready(&replay);
    let lane1 = ready(&replay);
    // Lane 1 frees first and takes the root after `a` on the loop: `b`.
    replay.on_trace_complete(&lane1.profiling.trace.id);
    let lane1_next = ready(&replay);
    assert_eq!(template(&lane1_next), "b");
    assert!(lane1_next.request_identity.is_none());
    // Lane 0 then wraps past the loop's end to `a` (lap 1) and on to `b`.
    replay.on_trace_complete(&lane0.profiling.trace.id);
    let lane0_next = ready(&replay);
    assert_eq!(template(&lane0_next), "a");
    let slice_of = |program: &GraphTraceProgram, wanted: &str| {
        program.profiling.graph.nodes[&node_id(program, wanted)]
            .as_llm()
            .unwrap()
            .metadata
            .get(LOOP_SLICE_LANE_METADATA)
            .cloned()
    };
    assert_eq!(slice_of(&lane0_next, "a:0"), Some(json!(0)));
    assert_eq!(slice_of(&lane1_next, "b:0"), Some(json!(1)));
    replay.on_trace_complete(&lane0_next.profiling.trace.id);
    assert_eq!(template(&ready(&replay)), "b");
    // Instance identities stay unique across recycles.
    let ids: BTreeSet<_> = [&lane0, &lane1, &lane1_next, &lane0_next]
        .iter()
        .map(|program| program.profiling.trace.id.clone())
        .collect();
    assert_eq!(ids.len(), 4);
}

#[tokio::test]
async fn the_loop_finishes_once_every_lane_returns_past_its_slice() {
    let replay = replay().await;
    for _ in 0..2 {
        let primer = ready(&replay);
        // A primer return never counts toward a slice.
        for node in primer.profiling.graph.nodes.keys() {
            replay.observe_return(&primer.profiling.trace.id, node);
        }
        replay.on_trace_complete(&primer.profiling.trace.id);
    }
    let lane0 = ready(&replay);
    let lane1 = ready(&replay);
    assert_eq!(replay.unfinished_slices(), 2);

    // Lane 1: its second root `b` carries the loop seam `f:1`, past its slice.
    replay.on_trace_complete(&lane1.profiling.trace.id);
    let lane1_b = ready(&replay);
    replay.observe_return(&lane1_b.profiling.trace.id, &node_id(&lane1_b, "b:0"));
    assert_eq!(
        replay.unfinished_slices(),
        2,
        "b:0 is inside lane 1's slice"
    );
    replay.observe_return(&lane1_b.profiling.trace.id, &node_id(&lane1_b, "f:1"));
    assert_eq!(replay.unfinished_slices(), 1);
    // A second past-slice return of a retired lane changes nothing.
    replay.observe_return(&lane1_b.profiling.trace.id, &node_id(&lane1_b, "f:1"));
    assert_eq!(replay.unfinished_slices(), 1);

    // Lane 0 keeps replaying (overrun keeps load at N) until it passes its
    // slice on lap 1's `b`.
    replay.on_trace_complete(&lane0.profiling.trace.id);
    let lane0_a = ready(&replay);
    replay.on_trace_complete(&lane0_a.profiling.trace.id);
    let lane0_b = ready(&replay);
    let mut finished = std::pin::pin!(replay.wait_finished());
    assert!(finished.as_mut().now_or_never().is_none());
    replay.observe_return(&lane0_b.profiling.trace.id, &node_id(&lane0_b, "b:0"));
    assert!(replay.is_finished());
    assert_eq!(replay.unfinished_slices(), 0);
    assert!(finished.now_or_never().is_some());

    // No more roots: the source ends even with a lane free.
    replay.on_trace_complete(&lane1_b.profiling.trace.id);
    assert!(
        replay
            .next_trace()
            .now_or_never()
            .expect("a finished loop never parks")
            .expect("source error")
            .is_none()
    );
}

#[tokio::test]
async fn backlogged_past_slice_returns_retire_released_instances() {
    let replay = replay().await;
    for _ in 0..2 {
        let primer = ready(&replay);
        replay.on_trace_complete(&primer.profiling.trace.id);
    }
    let lane0 = ready(&replay);
    let lane1 = ready(&replay);

    // Drive both lanes to an instance with a past-slice return while the other
    // lane is busy, so no subsequent ready draw can mask the lane accounting.
    replay.on_trace_complete(&lane0.profiling.trace.id);
    let lane0_a = ready(&replay);
    replay.on_trace_complete(&lane0_a.profiling.trace.id);
    let lane0_b = ready(&replay);
    replay.on_trace_complete(&lane1.profiling.trace.id);
    let lane1_b = ready(&replay);

    // The local workload releases execution capacity before the independent
    // record drain observes these returns. Release must not forget the slice
    // membership needed to retire the lane.
    replay.on_trace_complete(&lane1_b.profiling.trace.id);
    replay.observe_return(&lane1_b.profiling.trace.id, &node_id(&lane1_b, "f:1"));
    assert_eq!(replay.unfinished_slices(), 1);

    replay.on_trace_complete(&lane0_b.profiling.trace.id);
    let mut finished = std::pin::pin!(replay.wait_finished());
    assert!(finished.as_mut().now_or_never().is_none());
    replay.observe_return(&lane0_b.profiling.trace.id, &node_id(&lane0_b, "b:0"));
    assert_eq!(replay.unfinished_slices(), 0);
    assert!(replay.is_finished());
    assert!(finished.now_or_never().is_some());
}

#[tokio::test]
async fn an_abandoned_selection_frees_its_lane() {
    let replay = replay().await;
    for _ in 0..2 {
        let primer = ready(&replay);
        replay.on_trace_abandoned(&primer.profiling.trace.id);
    }
    let lane0 = ready(&replay);
    let _lane1 = ready(&replay);
    replay.on_trace_abandoned(&lane0.profiling.trace.id);
    assert_eq!(
        template(&ready(&replay)),
        "a",
        "lane 0 moves on to its next root"
    );
}

/// A node with no recorded timestamp has no loop place. Every instance of its
/// root stamps it outside the slices, but it is warned about once per source
/// node rather than on every lap; partial timestamps are not refused.
#[tokio::test]
async fn an_untimed_node_is_warned_once_however_often_its_root_replays() {
    let mut rows = fixture();
    // `a1` loses its timestamp; `a` keeps its place through `a0` and `a2`.
    rows[0]["turns"][1]
        .as_object_mut()
        .unwrap()
        .remove("timestamp");
    let replay = replay_of(rows).await;
    let (full_a, captured) = capture_logs(|| {
        for _ in 0..2 {
            let primer = ready(&replay);
            replay.on_trace_complete(&primer.profiling.trace.id);
        }
        // Recycle both lanes until two full instances of `a` have been taken.
        let mut busy = vec![ready(&replay), ready(&replay)];
        let mut full_a = 0;
        for _ in 0..8 {
            let done = busy.remove(0);
            replay.on_trace_complete(&done.profiling.trace.id);
            let next = ready(&replay);
            if template(&next) == "a" {
                let untimed = node_id(&next, "a:1");
                assert!(
                    !next.profiling.graph.nodes[&untimed]
                        .as_llm()
                        .unwrap()
                        .metadata
                        .contains_key(LOOP_SLICE_LANE_METADATA),
                    "an untimed node is never measured"
                );
                full_a += 1;
            }
            busy.push(next);
        }
        full_a
    });
    assert!(full_a >= 2, "the fixture replays `a` on several laps");
    assert_eq!(
        captured.matches("No loop place for").count(),
        1,
        "{captured}"
    );
}
