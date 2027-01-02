// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Switchable WEKA replay engines: **trajectory** (byte-exact AgentX
//! reconstruction) and **graph** (the `crate::graph::weka_trace` compiler).
//!
//! WEKA runs default to trajectory; graph is an explicit opt-in. Selection is
//! owned by [`aiperf_core::config::model::replay_engine::ReplayEngine`]. This module
//! drives the **trajectory** engine's reconstruction pipeline ([`crate::agentx::loader`]). The **graph** arm is owned by the runtime's
//! `crate::graph::weka_trace` WEKA compiler (a different output model), so this seam only
//! records the selection and hands off — it never reimplements graph.

use std::collections::HashMap;

use crate::agentx::config::WekaConfig;
use crate::agentx::loader::{
    MainReconstructOptions, TraceConversions, convert_traces_parallel, convert_traces_serial,
};
use crate::agentx::synth::TokenSynth;
use crate::agentx::trace::WekaTrace;

/// Drive WEKA reconstruction under the selected semantics.
///
/// Run the selected trajectory pipeline serially or in parallel. Graph runs use
/// the runtime's `crate::graph::weka_trace` compiler instead; its output model is
/// distinct and owned there.
pub fn reconstruct_legacy<S, MK>(
    traces: &[(String, WekaTrace)],
    model_map: &HashMap<String, String>,
    cfg: &WekaConfig,
    opts: &MainReconstructOptions,
    parallel: bool,
    make_synth: MK,
) -> Vec<TraceConversions>
where
    S: TokenSynth + Send,
    MK: Fn(&str, i64) -> S + Sync,
{
    if parallel {
        convert_traces_parallel(traces, model_map, cfg, opts, make_synth)
    } else {
        convert_traces_serial(traces, model_map, cfg, opts, make_synth)
    }
}

/// Execute the **graph** arm: compile a WEKA trace into the graph
/// input bundle via the `crate::graph::weka_trace` compiler. Unlike a
/// hand-off, this actually *runs* the graph path end-to-end, producing the
/// `GraphInputBundle` the graph engine executes. The output model differs from
/// trajectory `ReconstructedConversation`s — the two semantics are parallel.
pub async fn run_graph(
    config: crate::graph::recorded_trace::RecordedTraceInputConfig,
    tokenizer: &dyn aiperf_core::model::exchange::TextTokenizer,
) -> Result<
    aiperf_core::model::graph::input::GraphInputBundle,
    crate::graph::recorded_trace::RecordedTraceError,
> {
    crate::graph::weka_trace::compile_weka_trace_input(config, tokenizer).await
}

/// Run the complete **trajectory** WEKA replay pipeline for one trace and emit its
/// export-level raw records: reconstruct (root + subagent children + flat chains)
/// → annotate with the agentic-replay dispatch schedule (when `t_star_ms` is
/// given) → serialize to the `artifacts.records` shape. This is the end-to-end
/// trajectory path from trace to export artifact, composed from byte-exact units.
pub fn run_legacy_pipeline<S>(
    trace_id: &str,
    trace: &WekaTrace,
    synth: &mut S,
    model_map: &HashMap<String, String>,
    cfg: &WekaConfig,
    opts: &MainReconstructOptions,
    t_star_ms: Option<f64>,
) -> Result<Vec<serde_json::Value>, crate::agentx::synth::PrefixTooTruncated>
where
    S: TokenSynth,
{
    let convs = crate::agentx::loader::convert_trace_to_conversations(
        trace_id, trace, synth, model_map, cfg, opts,
    )?;
    Ok(crate::agentx::export::raw_export_trace(&convs, t_star_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agentx::trace::{HashIdScope, WekaNormalRequest, WekaRequest};
    use aiperf_core::config::model::replay_engine::ReplayEngine;

    use crate::agentx::test_synth::StubSynth;

    #[test]
    fn resolves_flags() {
        for flag in [None, Some(""), Some("  ")] {
            assert_eq!(
                ReplayEngine::resolve_for_run(Some("weka_trace"), flag, false, false).unwrap(),
                ReplayEngine::Trajectory
            );
        }
        assert_eq!(
            ReplayEngine::parse(Some("graph")).unwrap(),
            Some(ReplayEngine::Graph)
        );
        assert_eq!(
            ReplayEngine::parse(Some("Trajectory")).unwrap(),
            Some(ReplayEngine::Trajectory)
        );
        assert!(ReplayEngine::parse(Some("nope")).is_err());
    }

    #[test]
    fn trajectory_dispatch_reconstructs() {
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![WekaRequest::Normal(WekaNormalRequest {
                t: 0.0,
                model: "m".into(),
                input_length: 8,
                output_length: 4,
                hash_ids: vec![1, 2],
                input_types: vec![],
                output_types: vec![],
                stop: String::new(),
                api_time: Some(0.1),
                think_time: None,
            })],
            totals: None,
        };
        let engine = ReplayEngine::parse(Some("trajectory")).unwrap();
        assert!(engine.is_some_and(ReplayEngine::is_trajectory));
        let out = reconstruct_legacy(
            &[("t".into(), trace)],
            &HashMap::new(),
            &WekaConfig::default(),
            &MainReconstructOptions::default(),
            false,
            |_tid, bs| StubSynth { bs },
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].as_ref().unwrap()[0].turns.len(), 1);
    }

    #[test]
    fn full_legacy_pipeline_emits_scheduled_export_records() {
        // Two timestamped turns; the pipeline reconstructs, schedules at t*, and
        // serializes to export records carrying timing + content + phase.
        let trace = WekaTrace {
            id: "t".into(),
            models: vec!["m".into()],
            block_size: 4,
            hash_id_scope: HashIdScope::Local,
            tool_tokens: 0,
            system_tokens: 0,
            requests: vec![
                WekaRequest::Normal(WekaNormalRequest {
                    t: 0.0,
                    model: "m".into(),
                    input_length: 8,
                    output_length: 4,
                    hash_ids: vec![1, 2],
                    input_types: vec![],
                    output_types: vec![],
                    stop: String::new(),
                    api_time: Some(0.1),
                    think_time: None,
                }),
                WekaRequest::Normal(WekaNormalRequest {
                    t: 1.0,
                    model: "m".into(),
                    input_length: 12,
                    output_length: 4,
                    hash_ids: vec![1, 2, 3],
                    input_types: vec![],
                    output_types: vec![],
                    stop: String::new(),
                    api_time: Some(0.1),
                    think_time: None,
                }),
            ],
            totals: None,
        };
        let mut synth = StubSynth { bs: 4 };
        // t* = 500ms -> turn0 (t=0) warmup, turn1 (t=1000) profiling @ offset 500.
        let records = run_legacy_pipeline(
            "t",
            &trace,
            &mut synth,
            &HashMap::new(),
            &WekaConfig {
                split_flattened_agents: false,
                ..WekaConfig::default()
            },
            &MainReconstructOptions::default(),
            Some(500.0),
        )
        .unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["phase"], serde_json::json!("warmup"));
        assert_eq!(records[1]["phase"], serde_json::json!("profiling"));
        assert_eq!(records[1]["dispatch_offset_ms"], serde_json::json!(500.0));
        // Content + timing present on the export records.
        assert_eq!(records[1]["delay_ms"], serde_json::json!(900.0));
        assert!(!records[0]["raw_messages"].as_array().unwrap().is_empty());
    }
}
