// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Recorded-timeline anchoring for a timestamped `dag_jsonl` corpus under a
//! profiling `fixed_schedule`.
//!
//! A `dag_jsonl` turn carries its authored `timestamp` as node metadata
//! ([`TURN_TIMESTAMP_METADATA`]) and never as a scheduling field, so the
//! agentic-replay loop can read the same corpus on its own timeline. A fixed
//! schedule instead replays the recorded instants: each root's first turn must
//! carry one (the oracle's `First turn of … missing timestamp_ms`), and with
//! `auto_offset` the earliest first-turn timestamp is schedule zero. This
//! module stamps the `arrival_offset_us` floor the graph executor already
//! honours for the other recorded formats, relative to that zero. The phase
//! runtime applies the stamp to the input of the fixed-schedule phase alone,
//! so a warmup or ordinary phase of the same run keeps the timestamps inert.
//!
//! [`TURN_TIMESTAMP_METADATA`]: aiperf_core::model::graph::input::TURN_TIMESTAMP_METADATA

use std::collections::HashSet;
use std::sync::Arc;

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphTraceProgram, LlmNode, START_NODE_ID,
};
use aiperf_core::model::graph::timing::milliseconds_to_microseconds;
use anyhow::{Result, bail, ensure};

use crate::graph::loop_plan::{node_timestamp_ms, stamp_arrival_offset};

/// Remedy appended to an untimed first-turn refusal.
const UNTIMED_FIRST_TURN_REMEDY: &str = "a dag_jsonl fixed_schedule replays recorded \
     timestamps, so add a `timestamp` to that turn";

/// The authored turn index of `node`, else its graph node id.
fn turn_label(node: &LlmNode, node_id: &str) -> String {
    node.metadata
        .get("turn_index")
        .and_then(serde_json::Value::as_u64)
        .map_or_else(|| node_id.to_owned(), |index| index.to_string())
}

/// The authored conversation of `node`, else its root trace id.
fn conversation<'a>(node: &'a LlmNode, trace_id: &'a str) -> &'a str {
    node.metadata
        .get("conversation_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or(trace_id)
}

/// A root trace's recorded first-turn timestamp.
///
/// Every request turn entered from START (the root's first turn and the first
/// turn of any pre-session spawn branch) must carry a timestamp, because a
/// fixed schedule would otherwise start it untimed; the first untimed one is
/// refused by its own conversation. The result is the earliest of those entry
/// timestamps, else the earliest timed turn when the entry is request-free.
///
/// A request-free orchestrator root therefore defers to its children's turns,
/// and a post-turn spawned child's untimed first turn is not refused: it fires as soon
/// as its spawn dependency clears, as the oracle's branch orchestrator
/// dispatches an untimed child at offset zero (`_child_dispatch_offset_ms`).
fn first_turn_timestamp_ms(program: &GraphTraceProgram) -> Result<f64> {
    let plan = &program.profiling;
    let mut entry: Option<f64> = None;
    for edge in plan
        .graph
        .edges
        .iter()
        .filter(|e| e.source == START_NODE_ID)
    {
        let Some(ExecutableGraphNode::Llm(node)) = plan.graph.nodes.get(&edge.target) else {
            continue;
        };
        let timestamp = node_timestamp_ms(node).ok_or_else(|| {
            anyhow::anyhow!(
                "First turn of {} missing a finite timestamp_ms; {UNTIMED_FIRST_TURN_REMEDY}",
                conversation(node, &plan.trace.id)
            )
        })?;
        entry = Some(entry.map_or(timestamp, |earliest| earliest.min(timestamp)));
    }
    entry
        .or_else(|| {
            plan.graph
                .nodes
                .values()
                .filter_map(ExecutableGraphNode::as_llm)
                .filter_map(node_timestamp_ms)
                .reduce(f64::min)
        })
        .ok_or_else(|| {
            anyhow::anyhow!(
                "First turn of {} missing a finite timestamp_ms; {UNTIMED_FIRST_TURN_REMEDY}",
                plan.trace.id
            )
        })
}

/// Refuse an untimed turn that authors a positive delay.
///
/// A fixed schedule floors a turn only at its recorded timestamp and treats a
/// predecessor gap as a dependency, never a stopwatch, so a delay on a turn
/// without a timestamp would be silently dropped rather than replayed.
fn refuse_delay_only_turns(program: &GraphTraceProgram) -> Result<()> {
    let graph = &program.profiling.graph;
    for edge in &graph.edges {
        let delayed = [
            edge.delay_after_predecessor_us,
            edge.min_start_delay_us,
            edge.delay_after_predecessor_start_us,
            edge.delay_after_predecessor_first_token_us,
        ]
        .into_iter()
        .flatten()
        .any(|delay| delay > 0.0);
        let Some(ExecutableGraphNode::Llm(node)) = graph.nodes.get(&edge.target) else {
            continue;
        };
        if delayed && node_timestamp_ms(node).is_none() {
            bail!(
                "Turn {} of {} has a delay but no timestamp; a dag_jsonl fixed_schedule \
                 replays recorded timestamps, so every delayed turn must carry one",
                turn_label(node, &edge.target),
                conversation(node, &program.profiling.trace.id)
            );
        }
    }
    Ok(())
}

/// What a fixed schedule over one `dag_jsonl` corpus replays, validated in
/// full before any phase is placed.
#[derive(Debug, Clone, Copy, PartialEq)]
struct DagSchedule {
    /// Schedule zero in dataset milliseconds.
    zero_ms: f64,
    /// Timed turns recorded before schedule zero: their floor is already due
    /// when the phase starts, so they fire as soon as their dependencies allow.
    before_zero: usize,
    /// Timed turns recorded earlier than a timed turn they depend on: their
    /// floor is already past when the dependency releases them.
    before_predecessor: usize,
}

/// Validate a fixed schedule over `programs` and measure what it clamps.
///
/// Every root must carry a recorded first-turn timestamp, no untimed turn may
/// rely on a delay the fixed schedule would drop, and every timed turn's
/// offset from schedule zero must fit the graph clock — the same conversion
/// [`anchor_dag_fixed_schedule`] stamps, run here and discarded so that
/// admission refuses it before any phase is placed.
fn dag_schedule(programs: &[GraphTraceProgram], auto_offset: bool) -> Result<DagSchedule> {
    ensure!(
        !programs.is_empty(),
        "No conversations with valid first-turn timestamps found"
    );
    let mut earliest = f64::INFINITY;
    for program in programs {
        earliest = earliest.min(first_turn_timestamp_ms(program)?);
        refuse_delay_only_turns(program)?;
    }
    let zero_ms = if auto_offset { earliest } else { 0.0 };
    let mut schedule = DagSchedule {
        zero_ms,
        before_zero: 0,
        before_predecessor: 0,
    };
    for program in programs {
        let graph = &program.profiling.graph;
        for (node_id, node) in graph.nodes.iter() {
            let Some(node) = node.as_llm() else {
                continue;
            };
            let Some(timestamp_ms) = node_timestamp_ms(node) else {
                continue;
            };
            if timestamp_ms < zero_ms {
                schedule.before_zero += 1;
            }
            milliseconds_to_microseconds((timestamp_ms - zero_ms).max(0.0)).map_err(|error| {
                anyhow::anyhow!(
                    "Turn {} of {} has timestamp {timestamp_ms}ms that the graph clock cannot \
                     place: {error}",
                    turn_label(node, node_id),
                    conversation(node, &program.profiling.trace.id)
                )
            })?;
        }
        let timestamp_of = |node_id: &str| {
            graph
                .nodes
                .get(node_id)
                .and_then(ExecutableGraphNode::as_llm)
                .and_then(node_timestamp_ms)
        };
        schedule.before_predecessor += graph
            .edges
            .iter()
            .filter(|edge| {
                matches!(
                    (timestamp_of(&edge.source), timestamp_of(&edge.target)),
                    (Some(source), Some(target)) if target < source
                )
            })
            .map(|edge| &edge.target)
            .collect::<HashSet<_>>()
            .len();
    }
    Ok(schedule)
}

/// Refuse a `dag_jsonl` corpus a profiling fixed schedule with `auto_offset`
/// cannot replay, before any phase is placed.
///
/// # Errors
/// Returns `First turn of <conversation> missing a finite timestamp_ms` (the
/// scheduled arm's wording, plus a remedy) for the first untimed entry turn,
/// a refusal naming the first untimed turn that authors a positive delay, a refusal
/// naming a turn whose recorded offset the graph clock cannot hold, the
/// concurrent-lowering refusal, or the empty-corpus refusal.
pub fn check_dag_fixed_schedule_timing(input: &GraphInputBundle, auto_offset: bool) -> Result<()> {
    refuse_concurrent_windows(input)?;
    dag_schedule(&input.programs, auto_offset).map(drop)
}

fn refuse_concurrent_windows(input: &GraphInputBundle) -> Result<()> {
    ensure!(
        input.concurrent_windows.is_none(),
        "dag_jsonl fixed_schedule does not support concurrent graph lowering windows"
    );
    Ok(())
}

/// A copy of `input` with every timed turn's recorded start stamped as its
/// `arrival_offset_us` floor relative to schedule zero, so the profiling fixed
/// schedule replaying it floors each turn at that instant. `input` itself is
/// left unstamped for every other phase of the run.
///
/// A timed turn replays at its timestamp alone, as the oracle schedules it, so
/// the copy also clears the authored delays on that turn's incoming edges;
/// otherwise an entry edge's `min_start_delay_us` would still hold a timed
/// first turn back from its recorded instant.
///
/// A turn recorded before schedule zero is floored at zero, and a turn recorded
/// earlier than a turn it depends on keeps a floor its dependency has already
/// passed: both fire as soon as their dependencies allow, as the oracle fires
/// a past target at once. Neither is refused; their counts are logged as a
/// warning so the replay is not mistaken for an exact one.
///
/// Cost: the shared `input` stays alive for the run's other phases, so this
/// copies the `programs` vector and each root's node map (node metadata and
/// handles; prompt content stays in the shared segment arena) once per
/// profiling fixed-schedule phase, during phase preparation — O(total nodes)
/// memory and time, never on the dispatch path.
///
/// # Errors
/// Fails closed with the [`check_dag_fixed_schedule_timing`] refusals.
pub fn anchor_dag_fixed_schedule(
    input: &GraphInputBundle,
    auto_offset: bool,
) -> Result<GraphInputBundle> {
    refuse_concurrent_windows(input)?;
    let schedule = dag_schedule(&input.programs, auto_offset)?;
    if schedule.before_zero > 0 || schedule.before_predecessor > 0 {
        tracing::warn!(
            before_schedule_zero = schedule.before_zero,
            before_predecessor = schedule.before_predecessor,
            "dag_jsonl fixed_schedule: {} timed turn(s) are recorded before schedule zero and \
             {} earlier than a turn they depend on; they replay as soon as their dependencies \
             allow rather than at their recorded instant",
            schedule.before_zero,
            schedule.before_predecessor,
        );
    }
    let mut programs = input.programs.clone();
    for program in &mut programs {
        let trace_id = program.profiling.trace.id.clone();
        let graph = &mut program.profiling.graph;
        let mut timed = HashSet::new();
        for (id, node) in Arc::make_mut(&mut graph.nodes).iter_mut() {
            let Some(node) = node.as_llm_mut() else {
                continue;
            };
            // `dag_schedule` already converted every offset; a failure here
            // would be a divergence between the two, so it still fails closed.
            if stamp_arrival_offset(node, schedule.zero_ms)
                .map_err(|error| {
                    anyhow::anyhow!(
                        "Turn {} of {} has a timestamp that the graph clock cannot place: \
                         {error}",
                        turn_label(node, id),
                        conversation(node, &trace_id)
                    )
                })?
                .is_some()
            {
                timed.insert(id.clone());
            }
        }
        for edge in graph
            .edges
            .iter_mut()
            .filter(|edge| timed.contains(&edge.target))
        {
            edge.delay_after_predecessor_us = None;
            edge.min_start_delay_us = None;
            edge.delay_after_predecessor_start_us = None;
            edge.delay_after_predecessor_first_token_us = None;
        }
    }
    Ok(GraphInputBundle {
        programs,
        segments: input.segments.clone(),
        metadata: input.metadata.clone(),
        concurrent_windows: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use crate::graph::input::compile_dag_jsonl_input;
    use aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use serde_json::{Value, json};

    async fn bundle(records: Value) -> GraphInputBundle {
        compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(records)),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("compile the fixture")
    }

    fn turn(text: &str, timestamp: Option<u64>) -> Value {
        let mut turn = json!({"messages":[{"role":"user","content":text}],"max_tokens":4});
        if let Some(timestamp) = timestamp {
            turn["timestamp"] = json!(timestamp);
        }
        turn
    }

    fn offsets(bundle: &GraphInputBundle) -> Vec<(String, f64)> {
        let mut offsets = bundle
            .programs
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.values())
            .filter_map(ExecutableGraphNode::as_llm)
            .filter_map(|node| {
                Some((
                    format!(
                        "{}:{}",
                        node.metadata["conversation_id"].as_str()?,
                        node.metadata["turn_index"].as_u64()?
                    ),
                    node.metadata.get(ARRIVAL_OFFSET_US_METADATA)?.as_f64()?,
                ))
            })
            .collect::<Vec<_>>();
        offsets.sort_by(|left, right| left.0.cmp(&right.0));
        offsets
    }

    /// Roots recorded at 1000/3000 ms and 2000/4000 ms: auto-offset makes the
    /// earliest first turn schedule zero.
    fn corpus() -> Value {
        json!([
            {"session_id":"early","turns":[turn("e0", Some(1_000)), turn("e1", Some(3_000))]},
            {"session_id":"late","turns":[turn("l0", Some(2_000)), turn("l1", Some(4_000))]},
        ])
    }

    #[tokio::test]
    async fn auto_offset_anchors_floors_at_the_earliest_first_turn() {
        let anchored = anchor_dag_fixed_schedule(&bundle(corpus()).await, true).expect("anchors");
        assert_eq!(
            offsets(&anchored),
            [
                ("early:0".to_owned(), 0.0),
                ("early:1".to_owned(), 2_000_000.0),
                ("late:0".to_owned(), 1_000_000.0),
                ("late:1".to_owned(), 3_000_000.0),
            ]
        );
    }

    #[tokio::test]
    async fn without_auto_offset_the_recorded_instants_are_absolute() {
        let anchored = anchor_dag_fixed_schedule(&bundle(corpus()).await, false).expect("anchors");
        assert_eq!(
            offsets(&anchored),
            [
                ("early:0".to_owned(), 1_000_000.0),
                ("early:1".to_owned(), 3_000_000.0),
                ("late:0".to_owned(), 2_000_000.0),
                ("late:1".to_owned(), 4_000_000.0),
            ]
        );
    }

    #[tokio::test]
    async fn an_untimed_root_first_turn_is_refused_before_dispatch() {
        let input = bundle(json!([
            {"session_id":"timed","turns":[turn("t0", Some(0))]},
            {"session_id":"untimed","turns":[turn("u0", None), turn("u1", Some(5_000))]},
        ]))
        .await;
        for refusal in [
            check_dag_fixed_schedule_timing(&input, true).unwrap_err(),
            anchor_dag_fixed_schedule(&input, true)
                .err()
                .expect("an untimed root is refused"),
        ] {
            let message = refusal.to_string();
            assert!(
                message.starts_with("First turn of untimed missing a finite timestamp_ms; ")
                    && message.ends_with("add a `timestamp` to that turn"),
                "{message}"
            );
        }
        check_dag_fixed_schedule_timing(&bundle(corpus()).await, true).expect("timed roots pass");
    }

    fn delayed(text: &str, delay: u64) -> Value {
        let mut turn = turn(text, None);
        turn["delay"] = json!(delay);
        turn
    }

    /// A delay is not a recorded instant: a delay-only first turn, or a
    /// delay-only continuation behind a timestamped first turn, would replay
    /// with its delay silently dropped, so both are refused before dispatch.
    #[tokio::test]
    async fn a_delay_only_turn_is_refused_before_dispatch() {
        let first = bundle(json!([
            {"session_id":"timed","turns":[turn("t0", Some(0))]},
            {"session_id":"delayed","turns":[delayed("d0", 500), turn("d1", Some(2_000))]},
        ]))
        .await;
        let message = check_dag_fixed_schedule_timing(&first, true)
            .unwrap_err()
            .to_string();
        assert!(
            message.starts_with("First turn of delayed missing a finite timestamp_ms; "),
            "{message}"
        );

        let continuation = bundle(json!([
            {"session_id":"chain","turns":[turn("c0", Some(0)), delayed("c1", 1_500)]},
        ]))
        .await;
        for refusal in [
            check_dag_fixed_schedule_timing(&continuation, true).unwrap_err(),
            anchor_dag_fixed_schedule(&continuation, true)
                .err()
                .expect("a delay-only continuation is refused"),
        ] {
            assert_eq!(
                refusal.to_string(),
                "Turn 1 of chain has a delay but no timestamp; a dag_jsonl fixed_schedule \
                 replays recorded timestamps, so every delayed turn must carry one"
            );
        }

        // An untimed continuation without a positive delay just follows its predecessor.
        check_dag_fixed_schedule_timing(
            &bundle(json!([
                {"session_id":"chain","turns":[turn("c0", Some(0)), turn("c1", None)]},
            ]))
            .await,
            true,
        )
        .expect("an undelayed continuation is a plain dependency");
    }

    #[tokio::test]
    async fn request_free_orchestrator_uses_its_timestamped_child_turns() {
        let input = bundle(json!([
            {"session_id":"root", "orchestrator":true, "rounds":1,
             "spawns":["child"]},
            {"session_id":"child", "turns":[turn("c0", Some(2_000))]},
        ]))
        .await;
        check_dag_fixed_schedule_timing(&input, true)
            .expect("child timing admits the orchestrator");
        let anchored =
            anchor_dag_fixed_schedule(&input, true).expect("child anchors schedule zero");
        assert_eq!(offsets(&anchored), [("child:0".to_owned(), 0.0)]);
    }

    /// Only entry turns must be timed. A spawned child's untimed first turn is
    /// admitted and carries no floor, so it fires as soon as its spawn
    /// dependency clears — the oracle's branch orchestrator dispatches an
    /// untimed child at offset zero (`_child_dispatch_offset_ms`).
    #[tokio::test]
    async fn an_untimed_spawned_child_first_turn_follows_its_spawn() {
        let input = bundle(json!([
            {"session_id":"root", "orchestrator":true, "rounds":1,
             "spawns":["timed", "untimed"]},
            {"session_id":"timed", "turns":[turn("t0", Some(2_000))]},
            {"session_id":"untimed", "turns":[turn("u0", None)]},
        ]))
        .await;
        check_dag_fixed_schedule_timing(&input, true).expect("an untimed child is admitted");
        let anchored = anchor_dag_fixed_schedule(&input, true).expect("anchors");
        assert_eq!(offsets(&anchored), [("timed:0".to_owned(), 0.0)]);
    }

    /// A turn recorded before schedule zero, or earlier than a turn it
    /// depends on, is not refused (the oracle fires a past target at once) but
    /// is counted for the warning, and the before-zero one is floored at zero.
    #[tokio::test]
    async fn early_and_out_of_order_turns_are_counted_not_refused() {
        let input = bundle(json!([
            {"session_id":"root","turns":[
                turn("r0", Some(5_000)), turn("r1", Some(4_000)), turn("r2", Some(1_000))
            ]},
        ]))
        .await;
        assert_eq!(
            dag_schedule(&input.programs, true).expect("admitted"),
            DagSchedule {
                zero_ms: 5_000.0,
                before_zero: 2,
                before_predecessor: 2,
            }
        );
        assert_eq!(
            offsets(&anchor_dag_fixed_schedule(&input, true).expect("anchors")),
            [
                ("root:0".to_owned(), 0.0),
                ("root:1".to_owned(), 0.0),
                ("root:2".to_owned(), 0.0),
            ]
        );
        assert_eq!(
            dag_schedule(&bundle(corpus()).await.programs, true).expect("admitted"),
            DagSchedule {
                zero_ms: 1_000.0,
                before_zero: 0,
                before_predecessor: 0,
            },
            "control: an ordered corpus clamps nothing"
        );
    }

    #[tokio::test]
    async fn pre_session_entry_without_a_timestamp_is_refused_before_dispatch() {
        let input = bundle(json!([
            {"session_id":"root", "pre_session_spawns":["pre"],
             "turns":[turn("r0", Some(0))]},
            {"session_id":"pre", "turns":[turn("p0", None)]},
        ]))
        .await;
        let error = check_dag_fixed_schedule_timing(&input, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("First turn of pre missing a finite timestamp_ms"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn recorded_timestamp_conversion_checks_the_graph_clock_boundary() {
        let boundary = bundle(json!([
            {"session_id":"boundary", "turns":[turn("b0", Some(9_000_000_000_000))]},
        ]))
        .await;
        let anchored = anchor_dag_fixed_schedule(&boundary, false).expect("in-range boundary");
        assert_eq!(
            offsets(&anchored),
            [("boundary:0".to_owned(), 9_000_000_000_000_000.0)]
        );

        let overflow = bundle(json!([
            {"session_id":"overflow", "turns":[turn("o0", Some(10_000_000_000_000))]},
        ]))
        .await;
        // The admission check runs the same conversion, so the refusal lands
        // before any phase is placed, with the bound named rather than the
        // error variant.
        for error in [
            check_dag_fixed_schedule_timing(&overflow, false).unwrap_err(),
            anchor_dag_fixed_schedule(&overflow, false)
                .err()
                .expect("an out-of-range recorded timestamp must be refused"),
        ] {
            assert_eq!(
                error.to_string(),
                "Turn 0 of overflow has timestamp 10000000000000ms that the graph clock cannot \
                 place: the value is outside the graph clock's signed 64-bit nanosecond range"
            );
        }
        // With auto_offset the same instant is schedule zero and fits.
        check_dag_fixed_schedule_timing(&overflow, true).expect("auto_offset rebases it to zero");
    }

    fn delay_fields(bundle: &GraphInputBundle, target_turn: u64) -> Vec<[Option<f64>; 4]> {
        let graph = &bundle.programs[0].profiling.graph;
        graph
            .edges
            .iter()
            .filter(|edge| {
                graph
                    .nodes
                    .get(&edge.target)
                    .and_then(ExecutableGraphNode::as_llm)
                    .is_some_and(|node| node.metadata["turn_index"].as_u64() == Some(target_turn))
            })
            .map(|edge| {
                [
                    edge.delay_after_predecessor_us,
                    edge.min_start_delay_us,
                    edge.delay_after_predecessor_start_us,
                    edge.delay_after_predecessor_first_token_us,
                ]
            })
            .collect()
    }

    /// A timed turn replays at its timestamp alone, as the oracle schedules
    /// it: an authored `delay` on a timestamped first turn would otherwise
    /// stay on its entry edge as `min_start_delay_us` and hold the turn back
    /// from its recorded instant. The stamped copy clears it (and a timed
    /// continuation's delay); the shared input keeps it for other phases.
    #[tokio::test]
    async fn a_timed_turn_replays_at_its_timestamp_not_its_delay() {
        let mut first = turn("t0", Some(1_000));
        first["delay"] = json!(700);
        let mut second = turn("t1", Some(3_000));
        second["delay"] = json!(900);
        let input = bundle(json!([{"session_id":"timed","turns":[first, second]}])).await;
        assert_eq!(
            delay_fields(&input, 0),
            [[None, Some(700_000.0), None, None]],
            "control: lowering puts the first turn's delay on its entry edge"
        );
        assert_eq!(
            delay_fields(&input, 1),
            [[Some(900_000.0), None, None, None]],
            "control: lowering puts the continuation delay on its predecessor edge"
        );
        let anchored = anchor_dag_fixed_schedule(&input, true).expect("anchors");
        assert_eq!(delay_fields(&anchored, 0), [[None; 4]]);
        assert_eq!(delay_fields(&anchored, 1), [[None; 4]]);
        assert_eq!(
            offsets(&anchored),
            [
                ("timed:0".to_owned(), 0.0),
                ("timed:1".to_owned(), 2_000_000.0)
            ]
        );
        assert_eq!(
            delay_fields(&input, 0),
            [[None, Some(700_000.0), None, None]],
            "the shared input is left untouched"
        );
    }
}
