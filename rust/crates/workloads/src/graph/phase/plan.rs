// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph phase plan state: program selection, the `t*` snapshot split and the
//! warmup handoff.
//!
//! These transforms decide which roots and which turns a phase sends. The
//! phase runtime that admits, places and drains them is the engine's binding.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};

use aiperf_core::model::graph::input::GraphInputBundle;
use aiperf_core::model::graph::model::{
    GraphTracePlan, GraphTraceProgram, ParsedGraph, TraceRecord,
};
use aiperf_core::protocol::protocol_dto::{AdaptiveControlVariableSpec, PhaseSpec};

use crate::graph::errors::TraceError;
use crate::graph::phase::GraphLaneLedger;
use crate::graph::snapshot::{chop_trie_at_tstar, rewrite_for_warmup};
use crate::graph::tstar::TStarWindow;
use crate::graph::tstar::{TStarSampler, WindowTStarSampler, trace_duration_us};
use crate::graph::warmup_handoff::{GraphWarmupHandoff, LaneHandoff};
use aiperf_core::model::graph::model::ExecutableGraphNode;

/// The node-kind tag admission diagnostics report.
fn node_kind_label(node: &ExecutableGraphNode) -> &'static str {
    match node {
        ExecutableGraphNode::Llm(_) => "llm",
        ExecutableGraphNode::NoRequest(_) => "no_request",
        ExecutableGraphNode::Tool(_) => "tool",
    }
}

pub fn static_graph_plans(programs: &[&GraphTraceProgram]) -> Result<Vec<GraphTracePlan>> {
    programs
        .iter()
        .map(|program| {
            if !program.is_static_graph_program() {
                return Err(anyhow::Error::new(TraceError::UnsupportedDriver(
                    program.driver.kind.clone(),
                )));
            }
            // Inference nodes and the request-free orchestrator gates the
            // executor dispatches natively are admitted. A genuine tool node
            // stays refused: static tool replay has no execution semantics
            // yet, and it must reach the typed refusal rather than be
            // mistaken for an inference request (the full executor's tool
            // dispatch is a separate, deliberate surface). One predicate:
            // short-circuiting find() at a gate must never skip a tool node
            // later in the map.
            if let Some((node_id, node)) = program.profiling.graph.nodes.iter().find(|(_, node)| {
                !matches!(
                    node,
                    ExecutableGraphNode::Llm(_) | ExecutableGraphNode::NoRequest(_)
                )
            }) {
                return Err(anyhow::Error::new(TraceError::UnsupportedNode {
                    node_id: node_id.clone(),
                    kind: node_kind_label(node),
                }));
            }
            Ok(program.profiling.clone())
        })
        .collect()
}

/// The programs one phase runs.
///
/// A source that plans a separate warmup tree set (the `generated_agent`
/// source) marks each program's driver with its phase role. When the bundle
/// carries any marked program, a phase selects the programs whose role matches
/// its own; otherwise every program belongs to every phase, which is the
/// shared-corpus behavior every other source has.
pub fn phase_programs(input: &GraphInputBundle, is_warmup: bool) -> Vec<&GraphTraceProgram> {
    if !input
        .programs
        .iter()
        .any(|program| program.driver.is_warmup_phase())
    {
        return input.programs.iter().collect();
    }
    input
        .programs
        .iter()
        .filter(|program| program.driver.is_warmup_phase() == is_warmup)
        .collect()
}

/// Clone authored recorded-replay programs that bypass static-plan transforms.
///
/// The t* split, warmup-handoff frontier rewrite, and cache-pressure recycle all
/// operate on plain static graph plans. Recorded replay carries additional
/// driver, environment, replay, and tool state those transforms cannot preserve,
/// so the phase runtime must feed the authored programs directly into the trace
/// source when every root selects the recorded-replay driver.
pub fn recorded_replay_programs(programs: &[&GraphTraceProgram]) -> Result<Vec<GraphTraceProgram>> {
    programs
        .iter()
        .map(|program| {
            ensure!(
                program.driver.kind == "recorded_replay",
                "recorded replay phase preparation expected only recorded_replay programs, found {:?}",
                program.driver.kind
            );
            Ok((*program).clone())
        })
        .collect()
}

/// Split each trace at a deterministic lane-zero trajectory-start instant.
///
/// Warmup retains boundary priming turns and profiling retains the post-`t*`
/// frontier. The default window returns every plan unchanged.
pub fn apply_tstar_split(
    plans: &[GraphTracePlan],
    phase: &PhaseSpec,
    t_star: TStarWindow,
) -> Vec<GraphTracePlan> {
    apply_tstar_split_into(plans.iter().cloned(), phase, t_star)
}

/// Consuming form of [`apply_tstar_split`].
///
/// Phase preparation owns the plans it splits, so the default window — which is
/// the identity — hands them back instead of copying the corpus. The borrowed
/// form above stays for the resume path, which only has a slice.
pub fn apply_tstar_split_into(
    plans: impl IntoIterator<Item = GraphTracePlan>,
    phase: &PhaseSpec,
    t_star: TStarWindow,
) -> Vec<GraphTracePlan> {
    // The default window disables the snapshot split.
    if t_star.start_min_ratio == 0.0 && t_star.start_max_ratio == 0.0 {
        return plans.into_iter().collect();
    }
    let is_warmup = phase.common().is_warmup();
    let sampler = WindowTStarSampler {
        start_min_ratio: t_star.start_min_ratio,
        start_max_ratio: t_star.start_max_ratio,
        random_seed: t_star.random_seed,
    };
    plans
        .into_iter()
        .map(|plan| {
            // A single-trace `ParsedGraph` view over the already-resolved plan
            // graph. The view trace clears `graph_ref` so `resolve_trace_graph`
            // returns this graph directly (recorded plans carry the resolved
            // graph on the plan, not a named `graph_ref`).
            let view_trace = TraceRecord {
                id: plan.trace.id.clone(),
                graph_ref: None,
                initial_state: plan.trace.initial_state.clone(),
            };
            let parsed = ParsedGraph {
                graph: plan.graph.clone(),
                graphs: std::collections::BTreeMap::new(),
                traces: vec![view_trace.clone()],
            };
            let duration_us = trace_duration_us(&parsed, &view_trace);
            let t = sampler.sample_t_star(&plan.trace.id, 0, duration_us);
            let rewritten = if is_warmup {
                rewrite_for_warmup(&parsed, t)
            } else {
                chop_trie_at_tstar(&parsed, t)
            };
            GraphTracePlan {
                graph: rewritten.graph,
                trace: plan.trace,
                arrival_offset_ns: plan.arrival_offset_ns,
            }
        })
        .collect()
}

/// A single-trace [`ParsedGraph`] view over one already-resolved plan graph.
///
/// The view trace clears `graph_ref` so `resolve_trace_graph` returns this
/// graph directly (recorded plans carry the resolved graph on the plan, not a
/// named `graph_ref`) — the same construction [`apply_tstar_split`] and
/// [`crate::graph::phase::pressure::sample_plan_tstar`] build inline; factored so
/// the frontier resume shares it.
pub fn single_trace_parsed(plan: &GraphTracePlan) -> ParsedGraph {
    let view_trace = TraceRecord {
        id: plan.trace.id.clone(),
        graph_ref: None,
        initial_state: plan.trace.initial_state.clone(),
    };
    ParsedGraph {
        graph: plan.graph.clone(),
        graphs: std::collections::BTreeMap::new(),
        traces: vec![view_trace],
    }
}

/// Assemble warmup handoff from each live instance's identity and returned nodes.
pub fn build_warmup_handoff(
    lanes: &GraphLaneLedger,
    pressure_lane_count: u64,
) -> GraphWarmupHandoff {
    let mut lane_map: BTreeMap<u64, LaneHandoff> = BTreeMap::new();
    for lane in lanes.registered_lanes() {
        let Some(identity) = lanes.lane_identity(lane) else {
            continue;
        };
        lane_map.insert(
            lane,
            LaneHandoff {
                template_trace_id: identity.template_trace_id,
                template_occurrence: identity.template_occurrence,
                instance_id: identity.instance_id,
                request_identity: identity.request_identity,
                t_star_us: identity.t_star_us,
                executed_node_ids: lanes.executed_node_ids(lane),
            },
        );
    }
    GraphWarmupHandoff {
        lanes: lane_map,
        corpus_cursor: lanes.corpus_cursor(),
        pressure_lane_count,
    }
}

/// The one prepared placement width every phase of a graph run agrees on.
///
/// Generic over the allocation token: the engine kernel owns the concrete
/// `PreparedGraphAllocation`; this decision only needs equality.
pub fn uniform_prepared_graph_allocation<A: Copy + PartialEq>(
    allocations: impl IntoIterator<Item = A>,
) -> Result<A> {
    let mut allocations = allocations.into_iter();
    let first = allocations
        .next()
        .context("graph run has no prepared phase placement")?;
    anyhow::ensure!(
        allocations.all(|allocation| allocation == first),
        "graph phase placements have inconsistent prepared widths"
    );
    Ok(first)
}

/// Reject concurrency that over-subscribes a non-wrapping recorded corpus.
///
/// `allow_wrap` is the effective permission: either the authored
/// `dataset.synthesis.allow_dataset_wrap`, or an enabled cache-bust target,
/// which already differentiates recycled recorded content per trace instance
/// and so removes the duplicate-cache-hit hazard the gate exists to prevent.
///
/// The refusal names the remedies an operator can actually take. Only a
/// recorded replay adapter can select a cache-bust target: both authored graph
/// adapters construct `CacheBustTarget::None` unconditionally
/// (`graph_input.rs` `DagJsonlRunnerGraphInputAdapter`/`ConditionalGraphRunnerGraphInputAdapter`)
/// and the file route refuses an authored `cache_bust_target` outright, so that
/// remedy is labelled as recorded-replay-only rather than offered on an
/// authored graph, where following it is impossible.
///
/// `planned_on_demand` exempts a phase whose trees are planned as the run
/// proceeds. The gate protects a finite recorded corpus from being
/// over-subscribed — recycling a trace before its predecessor's cache entry has
/// aged out. A plan-on-demand bundle retains no corpus at all (`programs` is
/// empty) and generates a distinct tree per slot, so there is nothing to
/// over-subscribe and no duplicate-cache-hit hazard to prevent.
pub fn validate_dataset_wrap_policy(
    phases: &[PhaseSpec],
    input: &GraphInputBundle,
    allow_wrap: bool,
    planned_on_demand: bool,
) -> Result<()> {
    if allow_wrap || planned_on_demand {
        return Ok(());
    }
    for phase in phases {
        let common = phase.common();
        let distinct = u64::try_from(phase_programs(input, common.is_warmup()).len())
            .context("graph root count exceeds u64")?;
        let one_pass =
            common.sessions.is_none() && common.requests.is_none() && common.duration.is_none();
        if one_pass
            || common
                .sessions
                .and_then(|sessions| sessions.resolve(Some(distinct)))
                .is_some_and(|sessions| sessions <= distinct)
        {
            continue;
        }
        let concurrency = phase.concurrency().unwrap_or(1);
        if u64::try_from(concurrency).context("graph concurrency exceeds u64")? > distinct {
            bail!(
                "graph phase {:?} concurrency {} exceeds the {} distinct loaded traces while dataset wrapping is disabled; reduce concurrency to at most {}, bound sessions within the loaded corpus, or set dataset.synthesis.allow_dataset_wrap=true. Recorded replay inputs can instead enable a cache-bust target",
                common.name,
                concurrency,
                distinct,
                distinct
            );
        }
    }
    Ok(())
}

/// Record the wrap-policy facts [`validate_dataset_wrap_policy`] just enforced:
/// the distinct loaded traces, each phase's lane population under the
/// validator's own lane model, the resulting duplication factor (average lanes
/// per trace), and whether wrapping was permitted. This is the graph-run
/// counterpart of the oracle's trajectory-lane sampling summary (pinned ai-dynamo/aiperf @ 62510dc2b) and is
/// observability only: the `allow_dataset_wrap`/cache-bust enforcement above is
/// unchanged.
pub fn log_dataset_wrap_observability(
    phases: &[PhaseSpec],
    input: &GraphInputBundle,
    allow_dataset_wrap: bool,
    cache_bust_enabled: bool,
    planned_on_demand: bool,
) {
    let distinct = input.programs.len();
    let mut total_lanes = 0usize;
    let mut per_phase = Vec::with_capacity(phases.len());
    for phase in phases {
        let common = phase.common();
        // Mirror the validator's lane model exactly: a one-pass phase runs each
        // trace once, sessions bounded within the corpus are the lane count,
        // and every other phase is measured by its concurrency.
        let one_pass =
            common.sessions.is_none() && common.requests.is_none() && common.duration.is_none();
        let lanes = if one_pass {
            distinct
        } else {
            match common
                .sessions
                .and_then(|sessions| sessions.resolve(Some(distinct as u64)))
            {
                // The bound keeps `sessions` within `distinct`, so it fits.
                Some(sessions) if sessions <= distinct as u64 => sessions as usize,
                _ => phase.concurrency().unwrap_or(1),
            }
        };
        total_lanes = total_lanes.saturating_add(lanes);
        per_phase.push(format!("{}={lanes}", common.name));
    }
    let average_lanes_per_trace = if distinct == 0 {
        0.0
    } else {
        total_lanes as f64 / distinct as f64
    };
    let wrapping_permitted = allow_dataset_wrap || cache_bust_enabled;
    tracing::info!(
        distinct_traces = distinct,
        total_lanes,
        phase_count = phases.len(),
        avg_lanes_per_trace = average_lanes_per_trace,
        allow_dataset_wrap,
        cache_bust_enabled,
        wrapping_permitted,
        planned_on_demand,
        "graph dataset wrap policy: {distinct} distinct loaded traces, {total_lanes} lane(s) \
         across {} phase(s) [{}], avg {average_lanes_per_trace:.1} lanes per trace; wrapping {} \
         (allow_dataset_wrap={allow_dataset_wrap}, cache_bust_enabled={cache_bust_enabled}, \
         planned_on_demand={planned_on_demand})",
        phases.len(),
        per_phase.join(", "),
        if planned_on_demand {
            "not applicable (trees planned on demand)"
        } else if wrapping_permitted {
            "permitted"
        } else {
            "disabled"
        },
    );
}

pub fn graph_phase_uses_session_admission(phase: &PhaseSpec) -> bool {
    phase.concurrency().is_some()
        || phase
            .common()
            .adaptive_scale
            .as_ref()
            .is_some_and(|adaptive| {
                matches!(
                    adaptive.control_variable,
                    AdaptiveControlVariableSpec::Concurrency
                )
            })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::graph::model::{
        ExecutableGraphNode, GraphRecord, LlmNode, NoRequestNode, NoRequestSpec, ToolNode,
    };
    use std::sync::Arc;

    fn llm(output: &str) -> ExecutableGraphNode {
        ExecutableGraphNode::Llm(LlmNode {
            output: output.into(),
            streaming: true,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: Some(1),
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata: BTreeMap::new(),
        })
    }

    fn orchestrator_entry_gate(output: &str) -> ExecutableGraphNode {
        ExecutableGraphNode::NoRequest(NoRequestNode {
            output: output.into(),
            inputs: Vec::new(),
            control: NoRequestSpec {
                think_time: None,
                round_index: None,
                is_graph_entry: true,
                is_graph_terminal: false,
            },
            metadata: BTreeMap::new(),
        })
    }

    fn program_with(nodes: Vec<(&str, ExecutableGraphNode)>) -> GraphTraceProgram {
        let mut graph = GraphRecord::default();
        for (id, node) in nodes {
            Arc::make_mut(&mut graph.nodes).insert(id.to_string(), node);
        }
        GraphTraceProgram::static_graph(GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: "trace".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        })
    }

    /// The request-free orchestrator contract lowers its root to NoRequest
    /// gate nodes; those plan alongside the inference nodes the phase owns.
    #[test]
    fn static_plans_admit_request_free_orchestrator_gates() {
        let gate_and_llm = program_with(vec![
            ("n00000000", orchestrator_entry_gate("gate_out")),
            ("n00000001", llm("reply")),
        ]);
        let plans = static_graph_plans(&[&gate_and_llm])
            .expect("a request-free orchestrator gate plans alongside inference nodes");
        assert_eq!(plans.len(), 1);
        assert!(plans[0].graph.nodes.contains_key("n00000000"));
    }

    /// Admission must examine every node: a gate early in the map never
    /// hides a tool node behind it (the refusal is not a first-match skip).
    #[test]
    fn static_plans_examine_nodes_past_an_admitted_gate() {
        let gate_then_tool = program_with(vec![
            ("n00000000", orchestrator_entry_gate("gate_out")),
            (
                "n00000001",
                ExecutableGraphNode::Tool(ToolNode {
                    output: "tool_output".into(),
                    commands: vec!["pwd".into()],
                    tool_call_ids: Vec::new(),
                    dispositions: Vec::new(),
                    execution_semantics: Default::default(),
                    timeout_ns: None,
                }),
            ),
        ]);
        let error = static_graph_plans(&[&gate_then_tool])
            .expect_err("a tool node behind an admitted gate is still refused");
        let error = error.downcast::<TraceError>().expect("typed refusal");
        assert!(
            matches!(
                error,
                TraceError::UnsupportedNode { ref node_id, kind: "tool" } if node_id == "n00000001"
            ),
            "the hidden tool node is the one named: {error:?}"
        );
    }

    /// A genuine tool node is still refused: no executor implements it, and
    /// the refusal names the node and its real kind.
    #[test]
    fn static_plans_refuse_a_genuine_tool_node_by_name() {
        let tool = program_with(vec![(
            "n00000000",
            ExecutableGraphNode::Tool(ToolNode {
                output: "tool_output".into(),
                commands: vec!["pwd".into()],
                tool_call_ids: Vec::new(),
                dispositions: Vec::new(),
                execution_semantics: Default::default(),
                timeout_ns: None,
            }),
        )]);
        let error = static_graph_plans(&[&tool]).expect_err("tool nodes stay refused");
        let error = error.downcast::<TraceError>().expect("typed refusal");
        assert!(
            matches!(
                error,
                TraceError::UnsupportedNode { ref node_id, kind: "tool" } if node_id == "n00000000"
            ),
            "genuine tool refusal names the node and its real kind: {error:?}"
        );
    }
    #[test]
    fn static_plans_admit_request_free_gates_but_still_refuse_tools() {
        let gate = program_with(vec![(
            "gate",
            ExecutableGraphNode::NoRequest(NoRequestNode {
                output: "ready".into(),
                inputs: Vec::new(),
                control: NoRequestSpec {
                    think_time: None,
                    round_index: Some(0),
                    is_graph_entry: true,
                    is_graph_terminal: false,
                },
                metadata: BTreeMap::new(),
            }),
        )]);
        assert_eq!(static_graph_plans(&[&gate]).unwrap().len(), 1);

        let tool = program_with(vec![(
            "gate",
            ExecutableGraphNode::Tool(ToolNode {
                output: "observation".into(),
                commands: vec!["pwd".into()],
                tool_call_ids: Vec::new(),
                dispositions: Vec::new(),
                execution_semantics: Default::default(),
                timeout_ns: None,
            }),
        )]);
        let error = static_graph_plans(&[&tool]).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<TraceError>(),
            Some(TraceError::UnsupportedNode { node_id, kind: "tool" }) if node_id == "gate"
        ));
    }
}
