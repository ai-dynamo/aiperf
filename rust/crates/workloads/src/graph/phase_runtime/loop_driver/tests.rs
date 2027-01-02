// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::graph::input::{LOOP_PRIMER_METADATA, LOOP_SLICE_LANE_METADATA};
use aiperf_core::model::graph::model::{GraphTraceProgram, LlmNode};
use aiperf_core::tokenizers::TiktokenTokenizer;
use futures::FutureExt;
use serde_json::{Value, json};

use crate::agentx::scenario::LoopRules;
use crate::dataset::graph_input_config::GraphInputConfig;
use crate::dataset::{DatasetSource, LoadConfig};
use crate::graph::input::compile_dag_jsonl_input;
use crate::graph::loop_plan::GraphLoopPlan;
use crate::graph::phase::loop_replay::LoopReplay;
use crate::graph::workload::{GraphTraceInstanceSequence, GraphTraceSource};

use crate::graph::credit_work::ControllerGraphLane;
use crate::graph::credit_work::graph_loop::ControllerGraphLoop;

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

fn label(node: &LlmNode) -> String {
    format!(
        "{}:{}",
        node.metadata["conversation_id"].as_str().unwrap(),
        node.metadata["turn_index"].as_u64().unwrap()
    )
}

fn template(program: &GraphTraceProgram) -> &str {
    let id = program.profiling.trace.id.as_str();
    aiperf_core::model::graph::model::graph_trace_instance_template_id(id).unwrap_or_else(|| {
        id.split("::")
            .next()
            .expect("instance ids start with their template")
    })
}

/// A credit lane that records what a worker group reports.
#[derive(Default)]
struct RecordingLane {
    reported: RefCell<Vec<crate::scheduling::credit_work::WorkerCreditEvent>>,
}

#[async_trait::async_trait(?Send)]
impl crate::scheduling::credit_work::CreditWorkSource for RecordingLane {
    async fn recv(
        &self,
    ) -> anyhow::Result<Option<crate::scheduling::credit_work::ControllerWorkCommand>> {
        Ok(None)
    }

    async fn report(
        &self,
        event: crate::scheduling::credit_work::WorkerCreditEvent,
    ) -> anyhow::Result<()> {
        self.reported.borrow_mut().push(event);
        Ok(())
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

type LoopNodeMarks = (Option<Value>, Option<Value>, Option<Value>, Option<usize>);

/// Every LLM node's loop marks, by authored turn label.
fn marks(program: &GraphTraceProgram) -> BTreeMap<String, LoopNodeMarks> {
    program
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| node.as_llm())
        .map(|node| {
            (
                label(node),
                (
                    node.metadata.get(LOOP_SLICE_LANE_METADATA).cloned(),
                    node.metadata
                        .get(aiperf_core::model::graph::input::LOOP_OUTSIDE_SLICE_METADATA)
                        .cloned(),
                    node.metadata.get(LOOP_PRIMER_METADATA).cloned(),
                    node.max_tokens,
                ),
            )
        })
        .collect()
}

/// A worker group rebuilds each lane instance the controller names exactly as
/// the single-process driver builds it: the same nodes, slice marks, primer
/// caps and primer continuation, so the controller-driven loop measures the
/// same slices. It reports a lane past its slice once, and refuses instances
/// of another loop or that its loop cannot hold.
#[tokio::test]
async fn a_controller_driven_worker_group_rebuilds_the_local_drivers_instances() {
    use crate::scheduling::credit_work::WorkerCreditEvent;
    use crate::scheduling::credit_work::graph_loop::{GraphLoopInstance, GraphLoopInstanceKind};

    let plan = plan_of(fixture()).await;
    let local = LoopReplay::new(plan.clone(), GraphTraceInstanceSequence::default());
    let lane = Rc::new(RecordingLane::default());
    let control = ControllerGraphLane::new(lane.clone());
    let remote_warmup = ControllerGraphLoop::new(plan.clone(), 0, true, control.clone()).unwrap();
    let remote = ControllerGraphLoop::new(plan.clone(), 1, false, control.clone()).unwrap();
    let digest = plan.digest().unwrap();
    let instance = |lane: u32, kind| GraphLoopInstance {
        lane,
        kind,
        loop_digest: digest,
    };

    // Both lanes prime in lane order (lane 0 enters `b`, lane 1 enters `a`).
    let mut primers = Vec::new();
    let mut local_primers = Vec::new();
    for (lane_index, credit_index) in [(0_u32, 0_u64), (1, 1)] {
        let expected = ready(&local);
        let built = remote_warmup
            .build(
                &instance(lane_index, GraphLoopInstanceKind::Primer),
                credit_index,
            )
            .unwrap();
        assert_eq!(template(&built), template(&expected));
        assert_eq!(marks(&built), marks(&expected));
        assert_eq!(built.report_session_num, Some(credit_index));
        primers.push(built);
        local_primers.push(expected);
    }
    for primer in &local_primers {
        local.on_trace_complete(&primer.profiling.trace.id);
    }
    let local_first = vec![ready(&local), ready(&local)];
    for (lane_index, expected) in [0_u32, 1].into_iter().zip(&local_first) {
        let built = remote
            .build(
                &instance(
                    lane_index,
                    GraphLoopInstanceKind::Replay {
                        advances: 0,
                        continues_primer: Some(u64::from(lane_index)),
                    },
                ),
                2 + u64::from(lane_index),
            )
            .unwrap();
        assert_eq!(template(&built), template(expected));
        assert_eq!(marks(&built), marks(expected));
        // The first replay continues the primer the controller named.
        assert_eq!(
            built.request_identity.as_deref(),
            Some(primers[lane_index as usize].profiling.trace.id.as_str())
        );
    }
    // Lane 1 recycles into the next root of its loop.
    local.on_trace_complete(&local_first[1].profiling.trace.id);
    let expected = ready(&local);
    let recycled = remote
        .build(
            &instance(
                1,
                GraphLoopInstanceKind::Replay {
                    advances: 1,
                    continues_primer: None,
                },
            ),
            4,
        )
        .unwrap();
    assert_eq!(template(&recycled), template(&expected));
    assert_eq!(marks(&recycled), marks(&expected));
    assert!(recycled.request_identity.is_none());

    // A node past lane 1's slice reports the lane once; any other node, and a
    // second past-slice node, report nothing more.
    let (_, stamp) = plan.replay_instance(1, 1).unwrap();
    let past: Vec<_> = stamp.past_slice_nodes.iter().cloned().collect();
    assert!(
        !past.is_empty(),
        "the recycled instance overruns lane 1's slice"
    );
    let trace = recycled.profiling.trace.id.clone();
    for node in &past {
        remote.observe_return(&trace, node);
    }
    remote.observe_return("unknown-trace", &past[0]);
    control.finish_execution_returns().await.unwrap();
    let passed: Vec<_> = lane
        .reported
        .borrow()
        .iter()
        .filter(|event| matches!(event, WorkerCreditEvent::GraphLoopSlicePassed { .. }))
        .cloned()
        .collect();
    assert_eq!(
        passed,
        vec![WorkerCreditEvent::GraphLoopSlicePassed { phase: 1, lane: 1 }]
    );

    // Refusals: another loop, a lane outside this loop, a primer the lane does
    // not have, and a first replay that drops its primer.
    let mut foreign = instance(0, GraphLoopInstanceKind::Primer);
    foreign.loop_digest[0] ^= 1;
    let refusals = [
        (&remote_warmup, foreign),
        (&remote_warmup, instance(2, GraphLoopInstanceKind::Primer)),
        (
            &remote,
            instance(
                0,
                GraphLoopInstanceKind::Replay {
                    advances: 0,
                    continues_primer: None,
                },
            ),
        ),
    ];
    for (driver, refused) in refusals {
        assert!(driver.build(&refused, 9).is_err(), "{refused:?}");
    }

    assert!(!remote.is_finished());
    remote.finish();
    remote.wait_finished().await;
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
/// lane 0 enters at 13 s with `r`, both copies of `x` and `y` mid-chain.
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

/// A controller-driven worker group rebuilds lane 0's primer from its own
/// lowering with the same per-copy nodes as the local driver, so both copies
/// of the repeated child prime behind the controller too, and the first
/// replay continues both.
#[tokio::test]
async fn a_controller_driven_worker_group_primes_each_repeated_spawn_copy() {
    use crate::scheduling::credit_work::graph_loop::{GraphLoopInstance, GraphLoopInstanceKind};

    let plan = plan_of(repeated_spawn_rows()).await;
    let local = LoopReplay::new(plan.clone(), GraphTraceInstanceSequence::default());
    let control = ControllerGraphLane::new(Rc::new(RecordingLane::default()));
    let remote_warmup = ControllerGraphLoop::new(plan.clone(), 0, true, control.clone()).unwrap();
    let remote = ControllerGraphLoop::new(plan.clone(), 1, false, control).unwrap();
    let instance = |kind| GraphLoopInstance {
        lane: 0,
        kind,
        loop_digest: plan.digest().unwrap(),
    };

    let local_primer = ready(&local);
    let primer = remote_warmup
        .build(&instance(GraphLoopInstanceKind::Primer), 0)
        .unwrap();
    assert_eq!(lineage_labels(&primer), lineage_labels(&local_primer));
    assert_eq!(lineage_labels(&primer), ["r:2", "x#3:0", "x:0", "y:0"]);
    assert_eq!(marks(&primer), marks(&local_primer));

    let replay = remote
        .build(
            &instance(GraphLoopInstanceKind::Replay {
                advances: 0,
                continues_primer: Some(0),
            }),
            2,
        )
        .unwrap();
    assert_eq!(
        replay.request_identity.as_deref(),
        Some(primer.profiling.trace.id.as_str())
    );
    assert_eq!(lineage_labels(&replay), ["r:3", "x#3:1", "x:1", "y:1"]);
}
