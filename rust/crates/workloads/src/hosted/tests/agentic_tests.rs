// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX seam goldens. The host polls timers BEFORE engine events at a tie.

use super::scripted_engine::{
    FakeEngine, Script, authored_columns, common, disclosure, evidence, instant, ms, phase_columns,
};
use crate::hosted::*;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::protocol::protocol_dto::{PhaseRoleSpec, PhaseSpec};
use aiperf_workloads::agentx::loader::{
    JoinPrerequisite, ReconstructedConversation, ReconstructedTurn, SpawnBranch,
};
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier;
use aiperf_workloads::scheduling::agentic_tree::{AgenticLanePlan, build_tree_specs};
use std::{rc::Rc, sync::Arc};

fn conversation(id: &str, parent: Option<&str>, times: &[f64]) -> ReconstructedConversation {
    ReconstructedConversation {
        session_id: id.into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: parent.map(str::to_owned),
        turns: times
            .iter()
            .enumerate()
            .map(|(index, time)| ReconstructedTurn {
                timestamp_ms: Some(*time),
                // Native AgentX continuation policy consumes end-to-start
                // delays, not timestamp differences. Model a 10ms API return.
                delay_ms: index
                    .checked_sub(1)
                    .map(|previous| (time - times[previous] - 10.0).max(0.0)),
                api_time_ms: Some(10.0),
                source_trace_id: "trace".into(),
                source_outer_idx: index as i64,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "model".into(),
                max_tokens: 1,
                raw_messages: vec![aiperf_workloads::agentx::synth::ChatMessage::plain(
                    "user",
                    format!("{id}-{index}"),
                )],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 0,
                input_kind: None,
                spawn_branch: vec![],
                join_prerequisite: vec![],
            })
            .collect(),
    }
}

fn shape(fork: bool, children: usize) -> Vec<ReconstructedConversation> {
    let mut root = conversation("root", None, &[0.0, 20.0, 40.0]);
    for child in 0..children {
        let id = format!("root::sa:{child}");
        root.turns[0].spawn_branch.push(SpawnBranch {
            branch_id: format!("branch-{child}"),
            child_session_ids: vec![id.clone()],
            background: false,
            mode_fork: fork,
            start_timestamp_ms: Some(5.0),
            overlaps_parent_issue: !fork,
            source_order: child,
        });
        root.turns[2].join_prerequisite.push(JoinPrerequisite {
            branch_id: format!("branch-{child}"),
            child_session_ids: vec![id],
        });
    }
    let mut conversations = vec![root];
    for child in 0..children {
        conversations.push(conversation(
            &format!("root::sa:{child}"),
            Some("root"),
            &[5.0, 60.0],
        ));
    }
    conversations
}

fn source(
    conversations: Vec<ReconstructedConversation>,
) -> crate::hosted::scheduled::SourceFactory {
    std::sync::Arc::new(move |_| {
        use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
        use aiperf_workloads::multiturn::{
            NativeDatasetConversationSource, PreparedEndpointTableResolver,
            prepare_resident_dataset,
        };
        let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
            &conversations,
            true,
            false,
            CacheBustTarget::None,
            aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let endpoint_id = aiperf_core::registry::EndpointId::new("chat").unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(&endpoint_id, RawEndpointConfig::default())
            .unwrap();
        let mut table = PreparedEndpointTable::new();
        let key = table.push(endpoint).unwrap();
        let resolver = Rc::new(
            PreparedEndpointTableResolver::single(
                Rc::new(table),
                PreparedEndpointReference { key, endpoint_id },
            )
            .unwrap(),
        );
        let dataset = prepare_resident_dataset(
            dataset,
            resolver.as_ref(),
            "model",
            &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        Box::new(
            NativeDatasetConversationSource::sequential_with_prepared_resolver(
                aiperf_workloads::dataset::ResidentDatasetView::full(dataset),
                "model",
                1,
                resolver,
            )
            .unwrap(),
        )
    })
}

fn phase(role: PhaseRoleSpec, duration: Option<f64>) -> PhaseSpec {
    let mut common = common(
        if role == PhaseRoleSpec::Warmup {
            "warmup"
        } else {
            "profiling"
        },
        role,
    );
    common.exclude_from_results = role == PhaseRoleSpec::Warmup;
    common.duration = duration;
    common.grace_period = Some(0.0);
    PhaseSpec::AgenticReplay {
        common,
        start_min_ratio: 0.0,
        start_max_ratio: 0.0,
        idle_gap_cap_seconds: None,
        system_idle_gap_cap_seconds: None,
        burst_phase_starts: false,
        finite_replay: duration.is_none(),
        concurrency: 1,
    }
}

fn workload(
    conversations: Vec<ReconstructedConversation>,
    snapshot_ms: f64,
    warmup: bool,
    duration: Option<f64>,
    scrape: Option<i64>,
) -> HostedWorkload {
    let index = CanonicalTraceIndex::build(&conversations).unwrap();
    let inputs = crate::hosted::agentic::AgenticInputs {
        benchmark_id: "seam-agentic".into(),
        trees: Arc::new(build_tree_specs(&conversations).unwrap()),
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![index.snapshot_at("root", snapshot_ms).unwrap().unwrap()],
            recycle_roots: if duration.is_some() {
                vec!["root".into()]
            } else {
                vec![]
            },
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_bust_target: CacheBustTarget::None,
        warmup_handoff: new_warmup_handoff_carrier(),
    };
    let mut run = crate::hosted::scheduled::ScheduledRun::new(7).agentic_inputs(inputs);
    if let Some(interval) = scrape {
        run = run.scrape_interval_ns(interval);
    }
    if warmup {
        run = run.phase(
            phase(PhaseRoleSpec::Warmup, None),
            source(conversations.clone()),
        );
    }
    run.phase(
        phase(PhaseRoleSpec::Profiling, duration),
        source(conversations),
    )
    .participant(disclosure())
    .unwrap()
}

#[derive(Debug)]
struct Seen {
    at: i64,
    id: RequestId,
    session: crate::hosted::SessionRef,
    prompt_ids: Arc<[u32]>,
}

fn drive(
    mut work: HostedWorkload,
    latency: i64,
) -> (crate::hosted::WorkloadReport, Vec<Seen>, Vec<i64>) {
    let mut engine = FakeEngine::new(Script::fixed(latency));
    let mut now = 0;
    let mut output = work
        .start(
            instant(now),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .expect("agentic start");
    let mut seen = Vec::new();
    let mut scrapes = Vec::new();
    for _ in 0..20_000 {
        output = super::scripted_engine::zero_delay_host(output, &mut work);
        for submit in &output.submits {
            seen.push(Seen {
                at: now,
                id: submit.id,
                session: submit.session.clone().unwrap(),
                prompt_ids: submit.prompt.ids.clone(),
            });
        }
        if output.scrape {
            scrapes.push(now);
        }
        let mut facts = engine.apply(now, output);
        if facts.is_empty() && !work.is_finished() {
            let timer = work.next_wakeup().unwrap().map(SimInstant::as_nanos);
            let due = engine.next_due();
            now = timer.into_iter().chain(due).min().expect("host dead end");
            // Real AISim's rule: participant timers first, then cancellations,
            // then physical completions at the same instant. Do NOT use drive_scripted.
            if timer == Some(now) {
                output = work
                    .step(StepInput {
                        now: instant(now),
                        observations: &[],
                        halt: None,
                    })
                    .unwrap();
                continue;
            }
            facts = engine.complete_due(now);
        }
        if work.is_finished() {
            let (digest, _) = engine.into_digest();
            return (
                work.finish(digest, evidence()).unwrap_or_else(|failed| {
                    panic!("matching independent engine digest: {:?}", failed.cause)
                }),
                seen,
                scrapes,
            );
        }
        // A timer turn can leave a physical event due at the same instant.
        facts.extend(engine.complete_due(now));
        output = work
            .step(StepInput {
                now: instant(now),
                observations: &facts,
                halt: None,
            })
            .expect("agentic step");
    }
    panic!("agentic host did not drain");
}

fn weka_document() -> String {
    serde_json::json!({
        "schemaVersion": "2.0", "benchmark": {
            "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
            "tokenizer": {"name": "builtin"}, "replay_engine": "trajectory",
            "runtime": {"dispatch": "centralized"}, "finite_replay": true,
            "dataset": {"type": "file", "format": "weka_trace", "sampling": "sequential",
                "prompts": {"corpus": "sonnet"}, "synthesis": {"cache_bust_target": "none"},
                "records": [{"id": "root", "models": ["mock-model"], "block_size": 8, "hash_id_scope": "local", "requests": [
                    {"t": 0.0, "type": "n", "model": "mock-model", "in": 16, "out": 1, "hash_ids": [1,2], "api_time": 0.001},
                    {"t": 0.01, "type": "n", "model": "mock-model", "in": 24, "out": 1, "hash_ids": [1,2,3], "api_time": 0.001}
                ]}]},
            "phases": {"type": "concurrency", "concurrency": 1}
        }
    }).to_string()
}

#[test]
fn weka_trace_prepares_and_runs_end_to_end() {
    let text = weka_document();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Scheduled
    );
    assert_eq!(
        prepared.summary().replay_engine,
        Some((
            crate::hosted::ReplayEngine::Trajectory,
            crate::hosted::EngineReason::Explicit
        ))
    );
    let (report, seen, _) = drive(prepared.participant(disclosure()).unwrap(), ms(1));
    assert_eq!(seen.len(), 2);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    assert_eq!(
        report.simulation().unwrap().phases.len(),
        2,
        "canonical lowerer synthesizes the warmup barrier"
    );
}

/// The AgentX lowering synthesizes a warmup barrier ahead of the one authored
/// profiling phase, so the profiling phase executes at position 1 but was
/// authored at position 0. Its rows export the authored position, as live
/// capture does; the nonempty priming barrier exports no authored identity.
#[test]
fn agentic_rows_export_the_authored_phase_position_not_the_execution_one() {
    let mut document: serde_json::Value = serde_json::from_str(&weka_document()).unwrap();
    // Finite replay cold-starts and ignores t*. Use a one-request bounded
    // profiling replay instead, and pin t* between the two recorded turns so
    // the synthesized warmup barrier dispatches the first turn as its
    // mandatory snapshot primer.
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("finite_replay");
    document["benchmark"]["phases"]["requests"] = serde_json::json!(1);
    document["benchmark"]["trajectoryStartMinRatio"] = serde_json::json!(0.5);
    document["benchmark"]["trajectoryStartMaxRatio"] = serde_json::json!(0.5);
    let text = document.to_string();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    let (report, seen, _) = drive(prepared.participant(disclosure()).unwrap(), ms(1));
    assert_eq!(seen.len(), 2);
    let phases = &report.simulation().unwrap().phases;
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].role, crate::hosted::PhaseRole::Warmup);
    assert_eq!(phases[1].role, crate::hosted::PhaseRole::Profiling);
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    let profiling = authored_columns("profiling", 0, &phases[1].name, "profiling", Some(0));
    let barrier = [
        serde_json::json!("warmup"),
        serde_json::Value::Null,
        serde_json::Value::Null,
        serde_json::json!("warmup"),
        serde_json::Value::Null,
    ];
    let mut profiling_rows = 0;
    let mut barrier_rows = 0;
    for row in records {
        let columns = phase_columns(row);
        if row["in_results"] == true {
            profiling_rows += 1;
            assert_eq!(columns, profiling, "{row}");
        } else {
            barrier_rows += 1;
            assert_eq!(columns, barrier, "{row}");
        }
    }
    assert_eq!(
        profiling_rows, phases[1].requests_sent,
        "every profiling request is in results: {records:?}"
    );
    assert_eq!(
        barrier_rows, phases[0].requests_sent,
        "every priming-barrier request is excluded from results: {records:?}"
    );
    assert!(
        barrier_rows > 0,
        "the priming-barrier arm must execute: {records:?}"
    );
}

#[test]
fn weka_legacy_submits_complete_recorded_prefix_tokens() {
    let text = weka_document();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    let (report, seen, _) = drive(prepared.participant(disclosure()).unwrap(), ms(1));
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0].prompt_ids.len(),
        16,
        "first submitted prompt ids: {:?}",
        seen[0].prompt_ids
    );
    assert!(
        seen[0].prompt_ids.windows(2).any(|ids| ids[0] != ids[1]),
        "uniform placeholder ids are not an authored prefix"
    );
    assert!(seen[1].prompt_ids.len() > seen[0].prompt_ids.len());
    assert_eq!(
        &seen[1].prompt_ids[..seen[0].prompt_ids.len()],
        seen[0].prompt_ids.as_ref(),
        "the submitted second request must retain the complete first prompt, not just its new delta"
    );
}

#[test]
fn agentx_scenario_prepares_and_submits_complete_recorded_prefix_tokens() {
    let mut document: serde_json::Value = serde_json::from_str(&weka_document()).unwrap();
    // The named AgentX scenario uses the same canonical source-program producer.
    // This local fixture explicitly opts out of the pinned corpus and
    // duration/comparability locks; no hand-built driver inputs bypass prepare.
    document["benchmark"]["scenario"] = serde_json::json!("inferencex-agentx-mvp");
    document["benchmark"]["unsafe_override"] = serde_json::json!(true);
    // The scenario supplies a duration even with finite replay; use its supported
    // bounded replay form and explicitly start at original turn zero.
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("finite_replay");
    document["benchmark"]["trajectory_start_min_ratio"] = serde_json::json!(0.0);
    document["benchmark"]["trajectory_start_max_ratio"] = serde_json::json!(0.0);
    document["benchmark"]["phases"]["requests"] = serde_json::json!(2);
    let text = document.to_string();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Scheduled
    );
    let (report, seen, _) = drive(prepared.participant(disclosure()).unwrap(), ms(1));
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[0].prompt_ids.len(),
        16,
        "first submitted prompt ids: {:?}",
        seen[0].prompt_ids
    );
    assert!(
        seen[0].prompt_ids.windows(2).any(|ids| ids[0] != ids[1]),
        "uniform placeholder ids are not an authored prefix"
    );
    assert!(seen[1].prompt_ids.len() > seen[0].prompt_ids.len());
    assert_eq!(
        &seen[1].prompt_ids[..seen[0].prompt_ids.len()],
        seen[0].prompt_ids.as_ref(),
        "AgentX production preparation must submit the full recorded prefix"
    );
}

fn weka_tool_document() -> String {
    let mut document: serde_json::Value = serde_json::from_str(&weka_document()).unwrap();
    // Two new blocks retain an assistant tool call paired with its tool result.
    document["benchmark"]["dataset"]["records"][0]["requests"][1]["in"] = serde_json::json!(32);
    document["benchmark"]["dataset"]["records"][0]["requests"][1]["hash_ids"] =
        serde_json::json!([1, 2, 3, 4]);
    document["benchmark"]["dataset"]["records"][0]["requests"][1]["input_types"] =
        serde_json::json!(["tool_result"]);
    document.to_string()
}

#[test]
fn weka_legacy_public_prepare_renders_a_tool_window_with_documented_opt_in() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::weka_legacy_public_prepare_renders_a_tool_window_with_documented_opt_in"
        ),
        &[(
            aiperf_core::config::model::dataset::WEKA_TOOL_SHAPED_MESSAGES_ENV,
            Some("true"),
        )],
    ) {
        return;
    }
    // Recorded tool calls render by function name and arguments, so the
    // resolved window prepares with authored ids, never length-only ones.
    let text = weka_tool_document();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap_or_else(|error| panic!("the tool window renders: {error:?}"));
    let identity = &prepared.summary().prompt_identity;
    assert_eq!(identity.length_only_tokens, 0);
    assert!(identity.authored_tokens > 0);
}

#[test]
fn weka_legacy_resolved_tool_window_renders_authored_ids() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::weka_legacy_resolved_tool_window_renders_authored_ids"
        ),
        &[(
            aiperf_core::config::model::dataset::WEKA_TOOL_SHAPED_MESSAGES_ENV,
            None,
        )],
    ) {
        return;
    }
    let text = weka_tool_document();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    let run = prepared.resolved_run().run.clone();
    let mut plan =
        crate::hosted::corpus::lower(&run, &crate::hosted::HostEnvironment::default()).unwrap();
    // Compile the exact canonical source representation consumed by tokenize.
    // File Config-v2 and the strict trajectory loader options cannot carry the
    // tool-shaping option; avoid changing those contracts or global environment
    // just to reach this independent renderer-admission boundary.
    let mut recorded = conversation("root", None, &[0.0, 10.0]);
    recorded.turns[0].raw_messages = vec![aiperf_workloads::agentx::synth::ChatMessage::plain(
        "user", "first",
    )];
    let mut call =
        aiperf_workloads::agentx::synth::ChatMessage::plain("assistant", "recorded call");
    call.tool_calls = Some(vec![aiperf_workloads::agentx::synth::ToolCall {
        id: "recorded-call".into(),
        name: "recorded_tool".into(),
        arguments: "{}".into(),
    }]);
    let mut reply = aiperf_workloads::agentx::synth::ChatMessage::plain("tool", "recorded result");
    reply.tool_call_id = Some("recorded-call".into());
    recorded.turns[1].raw_messages = vec![call, reply];
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &[recorded],
        true,
        true,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let crate::hosted::plan::HostedDataset::Linear(input) = &mut plan.plan.dataset else {
        panic!("prepared linear plan");
    };
    input.dataset = Arc::new(dataset);
    let mut summary = prepared.summary().clone();
    summary.prompt_identity = Default::default();
    crate::hosted::corpus::tokenize(&plan, &run, &mut summary)
        .unwrap_or_else(|error| panic!("the recorded tool call renders: {error:?}"));
    assert_eq!(
        summary.prompt_identity.length_only_tokens, 0,
        "a full source window never becomes length-only ids"
    );
    assert!(summary.prompt_identity.authored_tokens > 0);
}

#[test]
fn weka_legacy_declared_unresolvable_window_is_refused_without_length_only_prompt() {
    let text = weka_document();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    let run = prepared.resolved_run().run.clone();
    let mut plan =
        crate::hosted::corpus::lower(&run, &crate::hosted::HostEnvironment::default()).unwrap();
    let crate::hosted::plan::HostedDataset::Linear(input) = &mut plan.plan.dataset else {
        panic!("prepared linear plan");
    };
    // Dataset::new rejects this fault at construction; inject it only through
    // the dev-only seam to exercise embed's distinct error mapping itself.
    Arc::make_mut(&mut input.dataset).test_only_inject_recorded_window_count_fault(0, 0);
    let mut summary = prepared.summary().clone();
    summary.prompt_identity = Default::default();
    let result = crate::hosted::corpus::tokenize(&plan, &run, &mut summary);
    assert!(
        result.is_err(),
        "an unresolved window must not yield prepared prompts"
    );
    assert_eq!(summary.prompt_tokens, 0, "no prompt tokens may be produced");
    assert_eq!(
        summary.prompt_identity.length_only_tokens, 0,
        "no length-only substitution"
    );
    let error = result.err().unwrap();
    assert!(
        matches!(&error, crate::hosted::EmbedError::Unsupported { what, why }
            if what == "dataset weka_trace recorded window"
                && why.contains("cannot resolve a complete authored source window")
                && why.contains("token count")),
        "{error:?}"
    );
}

#[test]
fn weka_legacy_ignore_trace_delays_survives_preparation() {
    let mut document: serde_json::Value = serde_json::from_str(&weka_document()).unwrap();
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("finite_replay");
    document["benchmark"]["ignore_trace_delays"] = serde_json::json!(true);
    document["benchmark"]["phases"]["requests"] = serde_json::json!(2);
    let text = document.to_string();
    let prepared = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .expect("trajectory replay accepts ignore-trace-delays");
    let corpus = crate::hosted::corpus::lower(
        &prepared.resolved_run().run,
        &crate::hosted::HostEnvironment::default(),
    )
    .unwrap();
    assert!(corpus.plan.ignore_trace_delays);
    let crate::hosted::plan::HostedDataset::Linear(input) = &corpus.plan.dataset else {
        panic!("trajectory replay must retain its linear source");
    };
    assert!(!input.dataset.conversations().is_empty());
    for conversation in input.dataset.conversations() {
        for turn in &conversation.turns {
            assert_eq!(turn.timestamp_ms, None);
            assert_eq!(turn.delay_ms, None);
            assert_eq!(
                turn.recorded_outcome
                    .and_then(|outcome| outcome.duration_e2e_ms),
                None
            );
        }
    }
}

#[test]
fn weka_legacy_fixed_schedule_refusal_survives_preparation() {
    let mut document: serde_json::Value = serde_json::from_str(&weka_document()).unwrap();
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("finite_replay");
    document["benchmark"]["phases"] =
        serde_json::json!({"type":"fixed_schedule", "auto_offset":true, "requests":2});
    let text = document.to_string();
    let error = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .err()
    .expect("trajectory replay still refuses a fixed schedule");
    assert!(format!("{error:?}").contains("fixed_schedule"), "{error:?}");
}

#[test]
fn poisoned_agentic_wakeup_is_an_error_and_finish_retains_original_cause() {
    let mut work = crate::hosted::scheduled::ScheduledRun::new(7)
        .phase(
            phase(PhaseRoleSpec::Profiling, None),
            source(shape(false, 0)),
        )
        .participant(disclosure())
        .unwrap();
    let error = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .err()
        .expect("missing run-scoped agentic inputs");
    assert!(matches!(
        work.next_wakeup(),
        Err(crate::hosted::EmbedError::Contract(
            crate::hosted::ContractViolation::Poisoned
        ))
    ));
    let failed = work
        .finish(LedgerDigestBuilder::new().finish(), evidence())
        .err()
        .expect("poisoned failure report");
    match failed.cause {
        crate::hosted::FailureCause::Aborted(crate::hosted::AbortCause::Participant(reason)) => {
            assert!(
                reason.contains(&error.to_string()),
                "original error survives: {reason}"
            );
            assert!(!reason.contains("dead end"));
        }
        other => panic!("original participant cause lost: {other:?}"),
    }
}

#[test]
fn root_only_finite_replay_golden() {
    let (report, seen, _) = drive(workload(shape(false, 0), 0.0, false, None, None), ms(10));
    assert_eq!(report.ledger().by_status, [3, 0, 0, 0]);
    assert_eq!(
        seen.iter()
            .map(|s| (s.at, s.session.position))
            .collect::<Vec<_>>(),
        vec![(0, 0), (ms(20), 1), (ms(40), 2)]
    );
}

#[test]
fn overlap_children_and_multi_join_golden() {
    let (report, seen, _) = drive(workload(shape(false, 2), 0.0, false, None, None), ms(10));
    assert_eq!(report.ledger().by_status, [7, 0, 0, 0]);
    let root = seen[0].session.key.clone();
    let root_join = seen
        .iter()
        .find(|s| s.session.key == root && s.session.position == 2)
        .unwrap();
    assert!(
        root_join.at >= ms(70),
        "last child terminal releases the join"
    );
    assert_eq!(
        seen.iter()
            .filter(|s| s.session.key != root && s.session.position == 0)
            .map(|s| s.at)
            .collect::<Vec<_>>(),
        vec![ms(5), ms(5)]
    );
}

#[test]
fn forked_child_waits_for_declaring_return_golden() {
    let (report, seen, _) = drive(workload(shape(true, 1), 0.0, false, None, None), ms(10));
    assert_eq!(report.ledger().by_status, [5, 0, 0, 0]);
    let child = seen
        .iter()
        .find(|s| s.session.key != seen[0].session.key)
        .unwrap();
    assert!(child.at >= ms(10));
}

#[test]
fn warmup_handoff_keeps_session_and_original_cursor() {
    let (report, seen, _) = drive(workload(shape(false, 0), 30.0, true, None, None), ms(10));
    assert_eq!(
        seen.iter().map(|s| s.session.position).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(seen[0].session.key, seen[1].session.key);
    assert_ne!(seen[0].id, seen[1].id);
    assert_eq!(report.simulation().unwrap().results.requests, 1);
}

#[test]
fn warmup_handoff_keeps_branched_graph_identities_cursors_and_join() {
    let (report, seen, _) = drive(workload(shape(false, 2), 30.0, true, None, None), ms(10));
    let mut cursors = std::collections::BTreeMap::<String, Vec<u32>>::new();
    for request in &seen {
        cursors
            .entry(request.session.key.as_str().to_owned())
            .or_default()
            .push(request.session.position);
    }
    let mut histories: Vec<_> = cursors.values().cloned().collect();
    histories.sort();
    assert_eq!(histories, vec![vec![0, 1], vec![0, 1], vec![1, 2]]);
    let root = cursors
        .iter()
        .find(|(_, positions)| **positions == [1, 2])
        .unwrap()
        .0;
    let root_join = seen
        .iter()
        .find(|request| {
            request.session.key.as_str() == root.as_str() && request.session.position == 2
        })
        .unwrap();
    let last_child_return = seen
        .iter()
        .filter(|request| {
            request.session.key.as_str() != root.as_str() && request.session.position == 1
        })
        .map(|request| request.at + ms(10))
        .max()
        .unwrap();
    assert!(
        root_join.at >= last_child_return,
        "carried join waits for both carried children"
    );
    assert_eq!(report.ledger().by_status, [6, 0, 0, 0]);
    assert_eq!(report.simulation().unwrap().results.requests, 3);
}

#[test]
fn recycled_lane_lives_never_collide_and_deadline_wins_tie() {
    let (report, seen, _) = drive(
        workload(
            vec![conversation("root", None, &[0.0])],
            0.0,
            false,
            Some(0.03),
            None,
        ),
        ms(10),
    );
    assert_eq!(seen.len(), 3);
    assert_eq!(
        seen.iter()
            .map(|s| s.id)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        seen.iter()
            .map(|s| s.session.key.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        3
    );
    assert_eq!(
        report.ledger().by_status,
        [2, 0, 1, 0],
        "timer at 30ms cancels before completion at 30ms"
    );
}

#[test]
fn agentic_server_metrics_schedule_fires_without_test_only_request_scrape() {
    let (_, _, scrapes) = drive(
        workload(shape(false, 0), 0.0, false, None, Some(ms(15))),
        ms(10),
    );
    // The synchronous phase-end hook requests the final boundary scrape at
    // 50ms, in addition to the configured 15ms collection cadence.
    assert_eq!(scrapes, vec![0, ms(15), ms(30), ms(45), ms(50)]);
}

#[test]
fn prepared_agentic_tree_owner_is_transferred_once_and_shared_across_phases() {
    let conversations = shape(false, 2);
    let trees = Arc::new(build_tree_specs(&conversations).unwrap());
    let prepared_storage = trees.as_ptr();
    let index = CanonicalTraceIndex::build(&conversations).unwrap();
    let local = crate::hosted::agentic::AgenticInputs {
        benchmark_id: "shared-tree-owner".into(),
        trees,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![index.snapshot_at("root", 0.0).unwrap().unwrap()],
            recycle_roots: vec![],
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_bust_target: CacheBustTarget::None,
        warmup_handoff: new_warmup_handoff_carrier(),
    }
    .into_local();
    assert_eq!(
        local.trees.as_ptr(),
        prepared_storage,
        "unique prepared storage must not be cloned"
    );
    let warmup = local.clone();
    let profiling = local.clone();
    assert!(Rc::ptr_eq(&warmup.trees, &profiling.trees));
    assert_eq!(*warmup.trees, build_tree_specs(&conversations).unwrap());
}

#[test]
fn overlap_child_waits_for_delayed_transport_start_plus_recorded_five_ms() {
    let mut work = workload(shape(false, 1), 0.0, false, None, None);
    let initial = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(initial.submits.len(), 1);
    let parent = &initial.submits[0];
    assert_eq!(parent.ready_at, instant(0));
    // With no start fact there is no issue+5ms overlap release to overshoot.
    assert!(initial.next_wakeup.is_none_or(|at| at >= instant(ms(10))));
    let started = work
        .step(StepInput {
            now: instant(ms(10)),
            observations: &[Observation::TransportStarted {
                id: parent.id,
                at: instant(ms(10)),
            }],
            halt: None,
        })
        .unwrap();
    assert!(started.submits.is_empty());
    assert_eq!(started.next_wakeup, Some(instant(ms(15))));
    work.step(StepInput {
        now: instant(ms(10)),
        observations: &[Observation::RequestSent {
            id: parent.id,
            at: instant(ms(10)),
        }],
        halt: None,
    })
    .unwrap();
    work.step(StepInput {
        now: instant(ms(10)),
        observations: &[
            Observation::EngineArrived {
                id: parent.id,
                at: instant(ms(10)),
            },
            Observation::Admitted {
                id: parent.id,
                at: instant(ms(10)),
                reused_tokens: 0,
            },
        ],
        halt: None,
    })
    .unwrap();
    let child_ready = work
        .step(StepInput {
            now: instant(ms(15)),
            observations: &[],
            halt: None,
        })
        .unwrap();
    assert_eq!(
        child_ready.submits.len(),
        1,
        "overlap releases before parent return, at actual start+5ms"
    );
    let child = &child_ready.submits[0];
    assert_ne!(
        child.session.as_ref().unwrap().key,
        parent.session.as_ref().unwrap().key
    );
    assert_eq!(child.ready_at, instant(ms(15)));
    let child_started = work
        .step(StepInput {
            now: instant(ms(20)),
            observations: &[Observation::TransportStarted {
                id: child.id,
                at: instant(ms(20)),
            }],
            halt: None,
        })
        .unwrap();
    assert!(
        child_started.submits.is_empty(),
        "child owns its independent client delay"
    );
    work.step(StepInput {
        now: instant(ms(20)),
        observations: &[Observation::RequestSent {
            id: child.id,
            at: instant(ms(20)),
        }],
        halt: None,
    })
    .unwrap();
    let output = work
        .step(StepInput {
            now: instant(ms(20)),
            observations: &[
                Observation::EngineArrived {
                    id: child.id,
                    at: instant(ms(20)),
                },
                Observation::Admitted {
                    id: child.id,
                    at: instant(ms(20)),
                    reused_tokens: 0,
                },
            ],
            halt: None,
        })
        .unwrap();
    let live = std::collections::BTreeMap::from([
        (parent.id, (ms(10), parent.prompt.ids.len() as u32, ms(30))),
        (child.id, (ms(20), child.prompt.ids.len() as u32, ms(30))),
    ]);
    let (report, _) = drain_agentic_lifecycle(work, output, live, ms(20));
    assert_eq!(report.ledger().by_status, [5, 0, 0, 0]);
}

/// Finish the actual AgentX source with explicit disabled-delay client rounds
/// and an independent physical engine ledger. Requests already in engine custody
/// retain their separately supplied arrival and completion times.
fn drain_agentic_lifecycle(
    mut work: HostedWorkload,
    mut output: StepOutput,
    mut live: std::collections::BTreeMap<RequestId, (i64, u32, i64)>,
    mut now: i64,
) -> (WorkloadReport, Vec<Seen>) {
    let mut ledger = LedgerDigestBuilder::new();
    let mut seen = Vec::new();
    for _ in 0..100 {
        output = super::scripted_engine::zero_delay_host(output, &mut work);
        assert!(output.cancels.is_empty());
        for request in output.submits {
            seen.push(Seen {
                at: now,
                id: request.id,
                session: request.session.clone().unwrap(),
                prompt_ids: request.prompt.ids.clone(),
            });
            assert!(
                live.insert(
                    request.id,
                    (now, request.prompt.ids.len() as u32, now + ms(10))
                )
                .is_none()
            );
        }
        if work.is_finished() {
            assert!(live.is_empty());
            let report = work
                .finish(ledger.finish(), evidence())
                .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
            return (report, seen);
        }
        let timer = work.next_wakeup().unwrap().map(SimInstant::as_nanos);
        let due = live.values().map(|(_, _, due)| *due).min();
        now = timer
            .into_iter()
            .chain(due)
            .min()
            .expect("remaining workload obligation");
        if timer == Some(now) {
            output = work
                .step(StepInput {
                    now: instant(now),
                    observations: &[],
                    halt: None,
                })
                .unwrap();
            if work.is_finished() || !output.submits.is_empty() || !output.cancels.is_empty() {
                continue;
            }
        }
        let mut facts = Vec::new();
        live.retain(|id, (arrival, input_tokens, due)| {
            if *due != now {
                return true;
            }
            facts.push(Observation::Token {
                id: *id,
                at: instant(now),
                token_id: 7,
            });
            facts.push(Observation::Terminal {
                id: *id,
                at: instant(now),
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: instant(*arrival),
                    input_tokens: *input_tokens,
                },
                usage: Default::default(),
                cause: None,
            });
            ledger
                .record(*id, TerminalStatus::Completed, instant(now), 1)
                .unwrap();
            false
        });
        output = work
            .step(StepInput {
                now: instant(now),
                observations: &facts,
                halt: None,
            })
            .unwrap();
    }
    panic!("AgentX lifecycle fixture did not drain");
}

#[test]
fn zero_delay_overlap_child_is_returned_inside_the_delayed_start_feedback_round() {
    let mut rows = shape(false, 1);
    // At snapshot 0 the declaring request and explicit branch start are still
    // in the future, so this child is Unborn, not a snapshot-seeded peer. The
    // phase's minimum-frontier normalization issues the parent at host 0.
    for turn in &mut rows[0].turns {
        *turn.timestamp_ms.as_mut().unwrap() += 10.0;
    }
    rows[0].turns[0].spawn_branch[0].start_timestamp_ms = Some(10.0);
    for turn in &mut rows[1].turns {
        *turn.timestamp_ms.as_mut().unwrap() += 5.0;
    }
    let mut work = workload(rows, 0.0, false, None, None);
    let initial = work
        .start(
            instant(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    assert_eq!(
        initial.submits.len(),
        1,
        "the child must not be snapshot seeded"
    );
    let parent = &initial.submits[0];
    assert_eq!(parent.ready_at, instant(0));
    let started = work
        .step(StepInput {
            now: instant(ms(10)),
            observations: &[Observation::TransportStarted {
                id: parent.id,
                at: instant(ms(10)),
            }],
            halt: None,
        })
        .unwrap();
    assert_eq!(
        started.submits.len(),
        1,
        "zero-delay child must be returned by the start round itself"
    );
    let child = &started.submits[0];
    assert_eq!(child.ready_at, instant(ms(10)));
    assert_ne!(
        child.session.as_ref().unwrap().key,
        parent.session.as_ref().unwrap().key
    );
    assert!(!work.is_finished());
    // No send, engine arrival, token or terminal has enabled this child.
    for fact in [
        Observation::RequestSent {
            id: parent.id,
            at: instant(ms(10)),
        },
        Observation::EngineArrived {
            id: parent.id,
            at: instant(ms(10)),
        },
    ] {
        let output = work
            .step(StepInput {
                now: instant(ms(10)),
                observations: &[fact],
                halt: None,
            })
            .unwrap();
        assert!(
            output.submits.is_empty(),
            "the child is released exactly once"
        );
    }
    for fact in [
        Observation::TransportStarted {
            id: child.id,
            at: instant(ms(20)),
        },
        Observation::RequestSent {
            id: child.id,
            at: instant(ms(20)),
        },
    ] {
        let output = work
            .step(StepInput {
                now: instant(ms(20)),
                observations: &[fact],
                halt: None,
            })
            .unwrap();
        assert!(output.submits.is_empty());
    }
    let output = work
        .step(StepInput {
            now: instant(ms(20)),
            observations: &[Observation::EngineArrived {
                id: child.id,
                at: instant(ms(20)),
            }],
            halt: None,
        })
        .unwrap();
    let live = std::collections::BTreeMap::from([
        (parent.id, (ms(10), parent.prompt.ids.len() as u32, ms(30))),
        (child.id, (ms(20), child.prompt.ids.len() as u32, ms(30))),
    ]);
    let (report, later) = drain_agentic_lifecycle(work, output, live, ms(20));
    assert_eq!(report.ledger().by_status, [5, 0, 0, 0]);
    assert_eq!(
        later
            .iter()
            .filter(
                |request| request.session.key == child.session.as_ref().unwrap().key
                    && request.session.position == 0
            )
            .count(),
        0
    );
    let raw = report.to_json();
    let child_id = serde_json::json!(child.id.as_uuid_bytes());
    let row = raw["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == child_id)
        .unwrap();
    assert_eq!(row["simulation_timing"]["ready_at_ns"], ms(10));
    assert_eq!(row["simulation_timing"]["transport_started_at_ns"], ms(20));
}

#[test]
fn agentic_withdrawal_before_start_uses_admission_fallback_and_releases_child_once() {
    for cancel_at in [ms(3), ms(7)] {
        let mut work = workload(shape(false, 1), 0.0, false, None, None);
        let initial = work
            .start(
                instant(0),
                aiperf_results::metrics::native_report_observer_factory(),
                aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
            )
            .unwrap();
        assert_eq!(initial.submits.len(), 1);
        let parent = &initial.submits[0];
        let waiting = work
            .step(StepInput {
                now: instant(cancel_at),
                observations: &[],
                halt: None,
            })
            .unwrap();
        assert!(
            waiting.submits.is_empty(),
            "an unstarted parent cannot release an overlap child"
        );
        {
            let reactor = work.reactor().unwrap();
            // Exercise the same owner-drop cancellation intent as a native
            // dispatch future, without halting the AgentX phase or mutating facts.
            drop(crate::hosted::executor::CancelOnDrop {
                state: reactor.executor.state.clone(),
                clock: reactor.clock.clone(),
                id: parent.id,
            });
        }
        let actions = work
            .step(StepInput {
                now: instant(cancel_at),
                observations: &[],
                halt: None,
            })
            .unwrap();
        assert_eq!(actions.cancels, [parent.id]);
        assert!(actions.submits.is_empty());
        assert!(
            !work.is_finished(),
            "cancellation intent is not custody settlement"
        );
        let mut output = work
            .step(StepInput {
                now: instant(cancel_at),
                observations: &[Observation::WithdrawnBeforeDispatch {
                    id: parent.id,
                    at: instant(cancel_at),
                }],
                halt: None,
            })
            .unwrap();
        let child_at = cancel_at.max(ms(5));
        if cancel_at < ms(5) {
            assert!(output.submits.is_empty());
            assert_eq!(
                output.next_wakeup,
                Some(instant(ms(5))),
                "fallback uses admission0+5, not cancellation3+5"
            );
            output = work
                .step(StepInput {
                    now: instant(ms(5)),
                    observations: &[],
                    halt: None,
                })
                .unwrap();
        }
        assert_eq!(
            output.submits.len(),
            1,
            "fallback releases one child, immediately if its admission-relative target elapsed"
        );
        let child_session = output.submits[0].session.as_ref().unwrap().key.clone();
        assert_ne!(child_session, parent.session.as_ref().unwrap().key);
        assert_eq!(output.submits[0].ready_at, instant(child_at));
        let (report, seen) = drain_agentic_lifecycle(work, output, Default::default(), child_at);
        assert_eq!(report.ledger().submitted, 5);
        assert_eq!(report.ledger().withdrawn, 1);
        assert_eq!(report.ledger().engine_arrived, 4);
        assert_eq!(report.ledger().by_status, [4, 0, 0, 0]);
        assert_eq!(
            seen.iter()
                .filter(|request| request.session.key == child_session)
                .map(|request| request.session.position)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        let raw = report.to_json();
        let parent_id = serde_json::json!(parent.id.as_uuid_bytes());
        let row = raw["records"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["id"] == parent_id)
            .unwrap();
        assert_eq!(row["outcome"], "Withdrawn");
        assert!(row["metrics"].is_null());
        assert!(row["simulation_timing"]["transport_started_at_ns"].is_null());
        assert!(row["simulation_timing"]["engine_arrived_at_ns"].is_null());
    }
}

#[test]
fn agentic_prestart_withdrawal_drains_at_phase_cutoff_or_halt_and_refuses_stale_start() {
    for host_halt in [false, true] {
        for stale_start in [false, true] {
            let duration = (!host_halt).then_some(0.003);
            let mut work = workload(shape(false, 1), 0.0, false, duration, None);
            let initial = work
                .start(
                    instant(0),
                    aiperf_results::metrics::native_report_observer_factory(),
                    aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
                )
                .unwrap();
            assert_eq!(initial.submits.len(), 1);
            let parent = &initial.submits[0];
            let cutoff = ms(3);
            let actions = work
                .step(StepInput {
                    now: instant(cutoff),
                    observations: &[],
                    halt: host_halt.then(|| HaltCause::Host("AgentX before-start stop".into())),
                })
                .unwrap();
            assert_eq!(actions.cancels, [parent.id]);
            assert!(actions.submits.is_empty());
            assert!(!work.is_finished());
            let drained = work
                .step(StepInput {
                    now: instant(cutoff),
                    observations: &[Observation::WithdrawnBeforeDispatch {
                        id: parent.id,
                        at: instant(cutoff),
                    }],
                    halt: None,
                })
                .unwrap();
            assert!(
                drained.submits.is_empty(),
                "cutoff suppresses the pending overlap fallback"
            );
            assert!(drained.cancels.is_empty());
            assert!(
                work.is_finished(),
                "AgentX must retire its pending child and tree holds without an engine event"
            );
            assert_eq!(work.next_wakeup().unwrap(), None);
            if stale_start {
                let error = work
                    .step(StepInput {
                        now: instant(cutoff),
                        observations: &[Observation::TransportStarted {
                            id: parent.id,
                            at: instant(cutoff),
                        }],
                        halt: None,
                    })
                    .err()
                    .expect("a late start cannot resurrect the withdrawn parent or child");
                assert!(
                    matches!(error, EmbedError::Contract(ContractViolation::AfterTerminal(id)) if id == parent.id),
                    "{error:?}"
                );
                let state = work.reactor().unwrap().executor.state.borrow();
                assert_eq!(state.records.len(), 1);
                assert!(
                    state.records[&parent.id]
                        .lifecycle
                        .transport_started_at
                        .is_none()
                );
                drop(state);
                assert!(
                    work.finish(LedgerDigestBuilder::new().finish(), evidence())
                        .is_err()
                );
            } else {
                let report = work
                    .finish(LedgerDigestBuilder::new().finish(), evidence())
                    .unwrap_or_else(|failed| panic!("{:?}", failed.cause));
                assert_eq!(report.ledger().submitted, 1);
                assert_eq!(report.ledger().withdrawn, 1);
                assert_eq!(report.ledger().engine_arrived, 0);
                assert_eq!(report.ledger().by_status, [0; 4]);
                if host_halt {
                    assert_eq!(report.verdict(), RunVerdict::Halted);
                } else {
                    assert!(report.simulation().unwrap().phases[0].duration_expired);
                }
                let raw = report.to_json();
                assert!(raw["records"][0]["metrics"].is_null());
                assert!(
                    raw["records"][0]["simulation_timing"]["transport_started_at_ns"].is_null()
                );
            }
        }
    }
}
