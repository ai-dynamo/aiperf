// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--scenario agentperf-v2` through the public host flow on both replay
//! engines: `prepare` from a timestamped `dag_jsonl` file, drive the hosted
//! participant against the scripted engine, and read the loop's behaviour
//! from what the host sees — submissions, the finished report and its rows.
//!
//! The datasets are the CLI end-to-end designs. The trajectory loop
//! (`test_dag_agentic_replay`) is one recorded hour of four roots whose lane
//! entries land on recorded turns, so concurrency 1 has exactly one primer
//! and no lane waits on an entry offset; the graph loop
//! (`test_agentperf_v2_graph_loop`) is the 30-minute
//! `tests/fixtures/dag/agentperf_v2_loop.dag.jsonl` with a spawned child and a
//! fork, run with burst phase starts.

use super::scripted_engine::{FakeEngine, Script, disclosure, evidence, instant, phase_columns};
use crate::hosted::*;
use serde_json::{Value, json};
use std::sync::Arc;

/// The repository's graph loop fixture.
fn graph_fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_loop.dag.jsonl")
}

/// The trajectory loop of `test_dag_agentic_replay`: timestamps in loop ms.
const LOOP_ROOTS: [(&str, &[u64]); 4] = [
    ("A", &[0, 450_000]),
    ("B", &[900_000, 1_350_000]),
    ("C", &[1_800_000, 2_250_000]),
    ("D", &[2_500_000, 2_700_000, 3_150_000, 3_600_000]),
];

fn loop_rows() -> String {
    loop_rows_by(|_, _| None)
}

/// [`loop_rows`] with `tools(root, turn index)` authored on each turn.
fn loop_rows_by(tools: impl Fn(&str, usize) -> Option<Value>) -> String {
    loop_rows_edited(|root, index, turn| {
        if let Some(tools) = tools(root, index) {
            turn["tools"] = tools;
        }
    })
}

/// [`loop_rows`] with `edit(root, turn index, turn)` applied to each turn.
fn loop_rows_edited(edit: impl Fn(&str, usize, &mut Value)) -> String {
    LOOP_ROOTS
        .iter()
        .map(|(root, stamps)| {
            let turns: Vec<Value> = stamps
                .iter()
                .enumerate()
                .map(|(index, timestamp)| {
                    let user = json!({"role": "user", "content": format!("loop-{root}-{index}")});
                    let messages = if index == 0 {
                        vec![json!({"role": "system", "content": "loop-sys"}), user]
                    } else {
                        let reply = format!("recorded-{root}-{}", index - 1);
                        vec![json!({"role": "assistant", "content": reply}), user]
                    };
                    let mut turn =
                        json!({"messages": messages, "max_tokens": 4, "timestamp": timestamp});
                    edit(root, index, &mut turn);
                    turn
                })
                .collect();
            let row = json!({"session_id": root, "context_mode": "deltas_with_responses", "turns": turns});
            format!("{row}\n")
        })
        .collect()
}

/// The same loop with cumulative message-array snapshots and a leading system
/// repeated in every prefix, so chopped and full replays exercise live replies.
fn snapshot_loop_rows() -> String {
    LOOP_ROOTS
        .iter()
        .map(|(root, stamps)| {
            let turns: Vec<Value> = stamps
                .iter()
                .enumerate()
                .map(|(index, timestamp)| {
                    let mut messages = vec![json!({"role":"system","content":"loop-sys"})];
                    messages.extend((0..=index).map(|turn| {
                        json!({"role":"user","content":format!("loop-{root}-{turn}")})
                    }));
                    json!({"messages":messages,"max_tokens":4,"timestamp":timestamp})
                })
                .collect();
            let row = json!({"session_id":root,"context_mode":"message_array_without_responses","turns":turns});
            format!("{row}\n")
        })
        .collect()
}

/// One AgentPerf v2 document over a local `dag_jsonl` file.
fn document(path: &std::path::Path, concurrency: usize, extra: Value) -> String {
    let mut document = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
        "tokenizer": {"name": "builtin"}, "scenario": "agentperf-v2",
        "runtime": {"dispatch": "centralized"},
        "dataset": {"type": "file", "format": "dag_jsonl", "path": path.to_string_lossy()},
        "phases": {"type": "concurrency", "concurrency": concurrency}
    }});
    for (key, value) in extra.as_object().unwrap() {
        if key == "duration" {
            document["benchmark"]["phases"]["duration"] = value.clone();
        } else {
            document["benchmark"][key] = value.clone();
        }
    }
    document.to_string()
}

fn prepare_text(text: &str) -> crate::hosted::PreparedWorkload {
    prepare_in(text, &crate::hosted::HostEnvironment::default())
}

fn prepare_in(text: &str, env: &crate::hosted::HostEnvironment) -> crate::hosted::PreparedWorkload {
    crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(text),
            overrides: Default::default(),
        },
        env,
    )
    .unwrap_or_else(|error| panic!("agentperf-v2 prepares for hosting: {error:?}"))
}

fn prepare_text_error(text: &str) -> String {
    let error = crate::hosted::prepare(
        crate::hosted::AuthoredRun {
            config: crate::hosted::ConfigSource::Text(text),
            overrides: Default::default(),
        },
        &crate::hosted::HostEnvironment::default(),
    )
    .map(|_| ())
    .expect_err("preparation refuses");
    format!("{error:?}")
}

fn trajectory_loop(dir: &tempfile::TempDir, concurrency: usize, extra: Value) -> String {
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(&path, loop_rows()).unwrap();
    document(&path, concurrency, extra)
}

fn graph_loop(extra: Value) -> String {
    let mut extra = extra;
    extra["replay_engine"] = json!("graph");
    extra["burst_phase_starts"] = json!(true);
    document(&graph_fixture(), 2, extra)
}

/// What the host saw of one submission.
#[derive(Debug)]
struct Sent {
    id: RequestId,
    max_output_tokens: u32,
    is_prewarm: bool,
    session: String,
    position: u32,
    cache_salt: Option<Arc<str>>,
    prompt: Arc<[u32]>,
}

/// Drive at the scripted engine's pace, participant timers before engine
/// completions at a tie (the AISim host rule), until the workload finishes.
fn drive(work: HostedWorkload) -> (crate::hosted::WorkloadReport, Vec<Sent>) {
    try_drive(work).unwrap_or_else(|error| panic!("{error}"))
}

/// [`drive`], returning the first start or step failure instead.
fn try_drive(
    mut work: HostedWorkload,
) -> Result<(crate::hosted::WorkloadReport, Vec<Sent>), String> {
    let mut engine = FakeEngine::new(Script::fixed(1_000_000).distinct_replies());
    let mut now = 0;
    let mut output = work
        .start(
            instant(now),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .map_err(|error| format!("loop start: {error:?}"))?;
    let mut sent = Vec::new();
    for _ in 0..100_000 {
        output = super::scripted_engine::zero_delay_host(output, &mut work);
        for submit in &output.submits {
            sent.push(Sent {
                id: submit.id,
                max_output_tokens: submit.max_output_tokens,
                is_prewarm: submit.is_prewarm,
                session: submit
                    .session
                    .as_ref()
                    .expect("loop request session")
                    .key
                    .as_str()
                    .to_owned(),
                position: submit
                    .session
                    .as_ref()
                    .expect("loop request session")
                    .position,
                cache_salt: submit.cache_salt.clone(),
                prompt: submit.prompt.ids.clone(),
            });
        }
        let mut facts = engine.apply(now, output);
        if facts.is_empty() && !work.is_finished() {
            let timer = work.next_wakeup().unwrap().map(SimInstant::as_nanos);
            let due = engine.next_due();
            now = timer.into_iter().chain(due).min().expect("host dead end");
            if timer == Some(now) {
                output = work
                    .step(StepInput {
                        now: instant(now),
                        observations: &[],
                        halt: None,
                    })
                    .map_err(|error| format!("loop timer step: {error:?}"))?;
                continue;
            }
            facts = engine.complete_due(now);
        }
        if work.is_finished() {
            let (digest, _) = engine.into_digest();
            let report = work
                .finish(digest, evidence())
                .unwrap_or_else(|failed| panic!("loop run finishes: {:?}", failed.cause));
            return Ok((report, sent));
        }
        facts.extend(engine.complete_due(now));
        output = work
            .step(StepInput {
                now: instant(now),
                observations: &facts,
                halt: None,
            })
            .map_err(|error| format!("loop step: {error:?}"))?;
    }
    panic!("the loop did not end on its own");
}

/// The report's request rows with their native record fields.
struct Row {
    id: RequestId,
    in_results: bool,
    outside_slice: bool,
    slice_lane: Option<u64>,
    asked_for_one_token: bool,
}

fn rows(report: &crate::hosted::WorkloadReport) -> Vec<Row> {
    let json = report.to_json();
    json["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            assert_eq!(row["outcome"], "Completed", "{row}");
            let metrics = &row["metrics"];
            assert!(metrics.is_object(), "every request has a native row: {row}");
            let lane = metrics["slice_lane"].as_u64();
            assert_eq!(row["slice_lane"].as_u64(), lane, "{row}");
            let bytes: Vec<u8> = serde_json::from_value(row["id"].clone()).unwrap();
            Row {
                id: RequestId::from_uuid_bytes(bytes.try_into().unwrap()),
                in_results: row["in_results"].as_bool().unwrap(),
                outside_slice: metrics["outside_slice"].as_bool().unwrap(),
                slice_lane: lane,
                asked_for_one_token: metrics["asked_for_one_token"].as_bool().unwrap(),
            }
        })
        .collect()
}

/// Every loop-run invariant the host can read off a finished report.
fn assert_loop_finished(
    report: &crate::hosted::WorkloadReport,
    sent: &[Sent],
    lanes: u64,
    primers: usize,
    measured: u64,
) -> Vec<Row> {
    assert_eq!(report.verdict(), crate::hosted::RunVerdict::Ok);
    let simulation = report.simulation().expect("loop diagnostics");
    let profiling = simulation
        .phases
        .iter()
        .find(|phase| phase.role == crate::hosted::PhaseRole::Profiling)
        .expect("profiling phase");
    // Ended on its own: every lane passed its slice long before the
    // scenario's 12-hour limit.
    assert!(!profiling.duration_expired, "{profiling:?}");
    assert!(!profiling.grace_expired, "{profiling:?}");

    let rows = rows(report);
    assert_eq!(rows.len(), sent.len());
    // Priming: one-token requests, never measured, never in a slice.
    let primed: Vec<&Row> = rows.iter().filter(|row| row.asked_for_one_token).collect();
    assert_eq!(primed.len(), primers, "primers");
    for row in &primed {
        let submit = sent.iter().find(|sent| sent.id == row.id).unwrap();
        assert_eq!(submit.max_output_tokens, 1, "{submit:?}");
        assert!(!row.in_results && row.slice_lane.is_none());
    }
    for submit in sent {
        let row = rows.iter().find(|row| row.id == submit.id).unwrap();
        if !row.asked_for_one_token {
            assert_eq!(submit.max_output_tokens, 4, "{submit:?}");
            // Each replayed request is measured in one lane's slice or sent
            // for load, never both.
            assert!(
                row.outside_slice != row.slice_lane.is_some(),
                "{submit:?}: outside={} lane={:?}",
                row.outside_slice,
                row.slice_lane
            );
            assert_eq!(row.in_results, row.slice_lane.is_some(), "{submit:?}");
        }
        if let Some(lane) = row.slice_lane {
            assert!(lane < lanes, "{submit:?}");
        }
    }
    // Results count the slice requests only, over the mean slice window.
    assert_eq!(simulation.results.requests, measured);
    assert_eq!(simulation.results.by_status, [measured, 0, 0, 0]);
    assert!(
        simulation
            .results
            .mean_slice
            .is_some_and(|window| window.as_nanos() > 0),
        "{:?}",
        simulation.results
    );
    assert!(report.render_text().contains("Loop: mean slice window"));
    rows
}

/// Exercise AIPerf's submission/report seam with an explicitly conforming fake
/// host. This does not establish conformance of an external AISim adapter.
fn assert_mixed_prewarm_report(report: &WorkloadReport, sent: &[Sent]) {
    use aiperf_core::model::metrics::{ExportContext, Phase, RecordIngest};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_results::metrics::MetricsAccumulator;

    assert_eq!(sent.len(), 2, "{sent:#?}");
    assert_eq!(sent.iter().filter(|submit| submit.is_prewarm).count(), 1);
    assert!(sent.iter().all(|submit| submit.max_output_tokens == 7));
    // finish() has reconciled both terminal obligations with the fake engine's
    // independent digest, including the prewarm's zero-output terminal.
    assert_eq!(report.ledger().submitted, 2);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    assert_eq!(report.simulation().unwrap().results.requests, 1);
    assert_eq!(report.simulation().unwrap().results.by_status, [1, 0, 0, 0]);

    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("published");
    report.write_artifacts(&destination).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(destination.join("report.json")).unwrap()).unwrap();
    let records = raw["records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    let mut all = MetricsAccumulator::new();
    let mut generating_only = MetricsAccumulator::new();
    let mut controlled_counts = MetricsAccumulator::new();
    let mut controlled_generating_only = MetricsAccumulator::new();
    for submit in sent {
        let row = records.iter().find(|row| row_id(row) == submit.id).unwrap();
        assert_eq!(row["outcome"], "Completed");
        assert_eq!(row["in_results"], !submit.is_prewarm, "{row}");
        assert_eq!(row["output_tokens"], if submit.is_prewarm { 0 } else { 2 });
        assert_eq!(row["first_token_ns"].is_null(), submit.is_prewarm);
        assert_eq!(row["metrics"]["is_prewarm"], submit.is_prewarm);
        let ingest: RecordIngest = serde_json::from_value(row["metrics"].clone()).unwrap();
        // The default hosted observer does not currently receive a measured
        // visible-output count. Seam output_tokens above is a different fact.
        assert_eq!(ingest.tokens.output, None);
        all.process_record(&ingest);
        if !submit.is_prewarm {
            assert_eq!(ingest.tokens.requested_output, Some(7));
            generating_only.process_record(&ingest);
        }
        // Separate accumulator-only control, never written into the report:
        // populate explicit counts so token exclusion cannot pass vacuously.
        // The nonzero prewarm count is deliberately contradictory test input.
        let mut controlled = ingest.clone();
        controlled.tokens.output = Some(if submit.is_prewarm { 99 } else { 2 });
        controlled_counts.process_record(&controlled);
        if !submit.is_prewarm {
            controlled_generating_only.process_record(&controlled);
        }
    }
    let window = ExportContext::phase(Phase::Profiling);
    let actual = all.export_results(&window);
    assert_eq!(
        actual.finite_value(MetricTagId::CompletedRequestCount),
        Some(1.0)
    );
    // This compares the native rows' available measurements, including request
    // counts and timings; absent output-token totals/rates are not measured.
    assert_eq!(actual, generating_only.export_results(&window));
    let controlled = controlled_counts.export_results(&window);
    assert_eq!(
        controlled.finite_value(MetricTagId::TotalOutputSequenceLength),
        Some(2.0)
    );
    assert!(
        controlled
            .finite_value(MetricTagId::OutputTokenThroughput)
            .is_some_and(|value| value > 0.0)
    );
    assert_eq!(
        controlled,
        controlled_generating_only.export_results(&window)
    );
}

#[test]
fn scheduled_prewarm_keeps_terminal_and_budget_but_not_results_or_aggregates() {
    let text = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential","records":[
            {"text":"prewarm", "output_length":7, "extra":{"generate":false}},
            {"text":"generate", "output_length":7, "extra":{"generate":true}}
        ]},
        "phases":{"type":"concurrency","concurrency":1,"requests":2}
    }})
    .to_string();
    let prepared = prepare_text(&text);
    assert_eq!(prepared.summary().family, WorkloadFamily::Scheduled);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_mixed_prewarm_report(&report, &sent);
    for row in report.to_json()["records"].as_array().unwrap() {
        // Native scheduled capture leaves the report key to the observer's
        // UUID fallback, independently of the session's wire correlation.
        let id = uuid::Uuid::from_bytes(row_id(row).as_uuid_bytes()).to_string();
        assert_eq!(row["metrics"]["correlation_id"], id, "{row}");
        let submit = sent.iter().find(|submit| submit.id == row_id(row)).unwrap();
        assert_ne!(id, submit.session);
    }
}

#[test]
fn scheduled_raw_rows_measure_the_emitted_prompt_not_dataset_accounting() {
    let dir = tempfile::tempdir().unwrap();
    let payloads = dir.path().join("payloads.jsonl");
    std::fs::write(
        &payloads,
        format!(
            "{}\n",
            json!({"model":"mock-model", "token_ids": [11854, 28, 39598, 12, 15, 742], "max_tokens":7})
        ),
    )
    .unwrap();
    let documents = [
        // An opaque raw_payload row carries no authored length and no content
        // the endpoint can format, so hosted preparation can measure only the
        // token-native form: a token-native endpoint reads the row's authored
        // token_ids, and the emitted prompt is exactly those ids.
        json!({"schemaVersion":"2.0", "benchmark": {
            "model":"mock-model", "endpoint":{"type":"nvext_token_data","url":"http://127.0.0.1:9"},
            "tokenizer":{"name":"builtin"},
            "dataset":{"type":"file","format":"raw_payload","path":payloads,"sampling":"sequential"},
            "phases":{"type":"concurrency","concurrency":1,"requests":1}
        }}),
        json!({"schemaVersion":"2.0", "benchmark": {
            "model":"mock-model", "endpoint":{"type":"completions","url":"http://127.0.0.1:9",
                "extra":{"payload_template":r#"{"prompt":"rendered session={{ request_info.conversation_id }}"}"#}},
            "tokenizer":{"name":"builtin"},
            "dataset":{"type":"file","format":"single_turn","sampling":"sequential","records":[
                {"text":"seed", "output_length":7}
            ]},
            "phases":{"type":"concurrency","concurrency":1,"requests":1}
        }}),
    ];
    for (index, document) in documents.into_iter().enumerate() {
        let prepared = prepare_text(&document.to_string());
        assert_eq!(prepared.summary().family, WorkloadFamily::Scheduled);
        let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
        assert_eq!(sent.len(), 1);
        assert!(!sent[0].prompt.is_empty());
        let destination = dir.path().join(format!("published-{index}"));
        report.write_artifacts(&destination).unwrap();
        let raw: Value =
            serde_json::from_slice(&std::fs::read(destination.join("report.json")).unwrap())
                .unwrap();
        let records = raw["records"].as_array().unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0]["metrics"]["tokens"]["input"].as_u64(),
            Some(sent[0].prompt.len() as u64),
            "the native artifact must measure the actual hosted submission"
        );
    }
}

#[test]
fn graph_authored_generate_false_keeps_terminal_but_not_results_or_aggregates() {
    let text = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"dag_jsonl","sampling":"sequential","records":[
            {"session_id":"prewarm", "turns":[{"messages":[{"role":"user","content":"prewarm"}],
                "max_tokens":7, "extra":{"generate":false}}]},
            {"session_id":"generate", "turns":[{"messages":[{"role":"user","content":"generate"}],
                "max_tokens":7, "extra":{"generate":true}}]}
        ]},
        "phases":{"type":"concurrency","concurrency":1,"requests":2}
    }})
    .to_string();
    let prepared = prepare_text(&text);
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_mixed_prewarm_report(&report, &sent);
}

#[test]
fn graph_unauthored_output_length_stays_absent_in_the_published_native_row() {
    let text = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"dag_jsonl","sampling":"sequential","records":[
            {"session_id":"no-authored-cap", "turns":[{"messages":[{"role":"user","content":"hello"}]}]}
        ]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let prepared = prepare_text(&text);
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_eq!(sent.len(), 1);
    assert!(sent[0].max_output_tokens > 0, "dispatch still has a budget");
    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("published");
    report.write_artifacts(&destination).unwrap();
    let raw: Value =
        serde_json::from_slice(&std::fs::read(destination.join("report.json")).unwrap()).unwrap();
    let records = raw["records"].as_array().unwrap();
    assert_eq!(records.len(), 1);
    let ingest: aiperf_core::model::metrics::RecordIngest =
        serde_json::from_value(records[0]["metrics"].clone()).unwrap();
    assert_eq!(ingest.tokens.input, Some(sent[0].prompt.len() as u64));
    assert!(ingest.tokens.input.is_some_and(|count| count > 0));
    assert_eq!(ingest.tokens.requested_output, None);
}

// ---------- trajectory engine (default) ----------

/// One lane covers the whole loop: it primes D-0, burns in D-1 and D-2,
/// measures D-3 and lap 1 through D-2, and retires on the lap-1 D-3.
#[test]
fn trajectory_loop_one_lane_primes_measures_its_slice_and_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let prepared = prepare_text(&trajectory_loop(&dir, 1, json!({})));
    let summary = prepared.summary();
    assert_eq!(summary.family, crate::hosted::WorkloadFamily::Scheduled);
    assert_eq!(
        summary.replay_engine,
        Some((
            crate::hosted::ReplayEngine::Trajectory,
            crate::hosted::EngineReason::Default
        ))
    );
    let layout = summary.loop_replay.expect("the prepared loop layout");
    assert_eq!((layout.lanes, layout.roots), (1, 4));
    assert_eq!(layout.loop_length.as_nanos(), 3_600_000_000_000);
    assert_eq!(layout.slice, layout.loop_length);
    assert_eq!(layout.burn_in.as_nanos(), 900_000_000_000);
    assert_eq!(layout.ramp.as_nanos(), 300_000_000_000);

    let ((report, sent), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        drive(prepared.participant(disclosure()).unwrap())
    });
    // D-1, D-2, D-3 lap 0; A-0..D-3 lap 1: 13 replays and one primer.
    assert_eq!(sent.len(), 14);
    let rows = assert_loop_finished(&report, &sent, 1, 1, 10);
    // The primer is the first submission; burn-in D-1, D-2 are load, D-3 is
    // lane 0's first measured request, and the lap-1 D-3 past the slice is
    // load again.
    let in_order: Vec<&Row> = sent
        .iter()
        .map(|submit| rows.iter().find(|row| row.id == submit.id).unwrap())
        .collect();
    assert!(in_order[0].asked_for_one_token);
    assert!(in_order[1].outside_slice && in_order[2].outside_slice);
    assert_eq!(in_order[3].slice_lane, Some(0));
    assert!(in_order[13].outside_slice);
    assert!(
        logs.contains("Loop: lane 0 passed its slice, 0 left"),
        "{logs}"
    );
    assert!(!logs.contains("slices unfinished"), "{logs}");
    // The scenario's first-turn-prefix cache bust reaches every request as
    // its cache salt.
    assert!(sent.iter().all(|submit| submit.cache_salt.is_some()));
}

/// Two lanes split the loop: together their slices replay every loop turn
/// once, and the lane that finishes first keeps replaying unmeasured.
#[test]
fn trajectory_loop_two_lanes_split_the_loop_into_slices() {
    let dir = tempfile::tempdir().unwrap();
    let prepared = prepare_text(&trajectory_loop(&dir, 2, json!({})));
    assert_eq!(prepared.summary().loop_replay.unwrap().lanes, 2);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    let rows = assert_loop_finished(&report, &sent, 2, 1, 10);
    for lane in 0..2 {
        assert_eq!(
            rows.iter()
                .filter(|row| row.slice_lane == Some(lane))
                .count(),
            5,
            "lane {lane}"
        );
    }
    assert!(rows.iter().filter(|row| row.outside_slice).count() >= 6);
}

/// A run its time limit cuts short ends with lanes still in their slices
/// and says that its results do not cover the loop.
#[test]
fn trajectory_loop_cut_short_warns_its_slices_are_unfinished() {
    let dir = tempfile::tempdir().unwrap();
    // Four 1 ms round trips of lane 0's 13-request loop.
    let prepared = prepare_text(&trajectory_loop(&dir, 1, json!({"duration": 0.004})));
    let ((report, _), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        drive(prepared.participant(disclosure()).unwrap())
    });
    let simulation = report.simulation().unwrap();
    assert!(
        simulation.phases.iter().any(
            |phase| phase.role == crate::hosted::PhaseRole::Profiling && phase.duration_expired
        ),
        "{:?}",
        simulation.phases
    );
    assert!(
        logs.contains(
            "Loop: stopped with 1 of 1 slices unfinished, so these results do not cover the whole loop."
        ),
        "{logs}"
    );
}

/// A loop's lanes are laid out from its concurrency, so a fork cannot change it.
#[test]
fn trajectory_loop_fork_refuses_a_concurrency_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let prepared = prepare_text(&trajectory_loop(&dir, 1, json!({})));
    let error = prepared
        .fork(&crate::hosted::LoadOverlay {
            concurrency: std::num::NonZeroUsize::new(2),
            ..Default::default()
        })
        .err()
        .expect("the loop's lanes are prepared");
    assert!(error.to_string().contains("concurrency"), "{error}");
}

/// The documented public form, `--public-dataset agentperf_v2 --hf-subset
/// <model>/public`, from a Hugging Face hub cache the hub's own
/// `HF_HUB_OFFLINE` keeps local. The host opts out of `HostEnvironment::offline`:
/// its cache-only precheck refuses every graph-family Hugging Face source,
/// which is acquired outside the cache-only dataset route.
#[test]
fn trajectory_loop_runs_from_the_public_dataset() {
    const COMMIT: &str = "89abcdef0123456789abcdef0123456789abcdef";
    const SUBSET: &str = "kimi-k3/public";
    let home = tempfile::tempdir().unwrap();
    let home_path = home.path().to_string_lossy().into_owned();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::trajectory_loop_runs_from_the_public_dataset"
        ),
        &[
            ("AIPERF_TEST_HF_HOME", Some(home_path.as_str())),
            ("HF_HOME", Some(home_path.as_str())),
            ("HF_HUB_OFFLINE", Some("1")),
            ("HF_ENDPOINT", Some("http://127.0.0.1:9")),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
        ],
    ) {
        return;
    }
    // In the child: lay out the hub cache the parent named. The load keys its
    // hub cache on the injected `HF_ENDPOINT` authority, so the warmed
    // repository sits under that endpoint's namespaced root.
    let home = std::path::PathBuf::from(std::env::var("AIPERF_TEST_HF_HOME").unwrap());
    let repo = crate::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.join("hub"),
        "http://127.0.0.1:9",
    )
    .join("datasets--ArtificialAnalysis--agentperf-v2");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    let file = repo
        .join("snapshots")
        .join(COMMIT)
        .join(format!("{SUBSET}.dag.jsonl"));
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, loop_rows()).unwrap();
    let text = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
        "tokenizer": {"name": "builtin"}, "scenario": "agentperf-v2",
        "runtime": {"dispatch": "centralized"},
        "dataset": {"type": "public", "name": "agentperf_v2", "hf_subset": SUBSET},
        "phases": {"type": "concurrency", "concurrency": 1}
    }})
    .to_string();
    let offline = prepare_text_error(&text);
    assert!(offline.contains("cannot be proven cached"), "{offline}");
    let prepared = prepare_in(
        &text,
        &crate::hosted::HostEnvironment {
            offline: false,
            ..Default::default()
        },
    );
    assert_eq!(prepared.summary().loop_replay.unwrap().roots, 4);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_loop_finished(&report, &sent, 1, 1, 10);
}

fn session_root(session: &str) -> &str {
    session.split("::").nth(1).unwrap_or(session)
}

fn sent_request<'a>(sent: &'a [Sent], session: &str, position: u32) -> &'a Sent {
    sent.iter()
        .find(|submit| submit.session == session && submit.position == position)
        .unwrap_or_else(|| panic!("missing {session} request at position {position}"))
}

fn is_loop_primer(sent: &[Sent], session: &str, position: u32) -> bool {
    sent_request(sent, session, position).max_output_tokens == 1
}

/// The exact two-token sequence the fake engine emitted for any request,
/// including a primer, identified by full session and submission position.
fn engine_reply_ids_for(sent: &[Sent], session: &str, position: u32) -> Vec<u32> {
    let prior = sent_request(sent, session, position);
    let sequence = sent
        .iter()
        .position(|submit| submit.id == prior.id)
        .unwrap() as u32;
    let first = 1_000 + sequence * 10;
    vec![first, first + 1]
}

/// Ordinary reply IDs expected in graph history. Reply channels are trace-local:
/// a separate replay chops the primed turn, so its primer reply is absent even
/// in the immediate continuation. Same-trace fork children can still use real IDs.
fn reply_ids_for(sent: &[Sent], session: &str, position: u32) -> Vec<u32> {
    if is_loop_primer(sent, session, position) {
        return Vec::new();
    }
    engine_reply_ids_for(sent, session, position)
}

/// Prove omission from the immediate continuation using the primer's raw fake
/// engine sequence, not the filtered ordinary-reply oracle.
fn assert_primer_replies_absent(sent: &[Sent]) {
    let mut checked = 0;
    for primer in sent.iter().filter(|submit| submit.max_output_tokens == 1) {
        let position = primer.position.checked_add(1).unwrap();
        let continuation = sent
            .iter()
            .find(|submit| submit.session == primer.session && submit.position == position)
            .unwrap_or_else(|| panic!("missing continuation after {primer:?}"));
        let ids = engine_reply_ids_for(sent, &primer.session, primer.position);
        assert_eq!(ids.len(), 2, "{primer:?}");
        assert!(
            !continuation
                .prompt
                .windows(ids.len())
                .any(|window| window == ids.as_slice()),
            "{continuation:?} carries the primer's reply {ids:?} from {primer:?}"
        );
        checked += 1;
    }
    assert!(checked > 0, "no primer continuation was checked");
}

// ---------- graph engine (`replay_engine: graph`) ----------

/// The graph loop: lane 0 enters `beta` mid-chain (two primers, root and
/// spawned child), lane 1 enters `alpha` at its start. Lane 0 measures six
/// turns, lane 1 four, and the run ends when both have passed their slices.
#[test]
fn graph_loop_primes_measures_slices_and_stops_itself() {
    let prepared = prepare_text(&graph_loop(json!({})));
    let summary = prepared.summary();
    assert_eq!(summary.family, crate::hosted::WorkloadFamily::Graph);
    assert_eq!(
        summary.replay_engine,
        Some((
            crate::hosted::ReplayEngine::Graph,
            crate::hosted::EngineReason::Explicit
        ))
    );
    let layout = summary.loop_replay.expect("the prepared loop layout");
    assert_eq!((layout.lanes, layout.roots), (2, 2));
    assert_eq!(layout.loop_length.as_nanos(), 1_800_000_000_000);

    let ((report, sent), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        drive(prepared.participant(disclosure()).unwrap())
    });
    let rows = assert_loop_finished(&report, &sent, 2, 2, 10);
    let lane = |lane| {
        rows.iter()
            .filter(|row| row.slice_lane == Some(lane))
            .count()
    };
    assert_eq!((lane(0), lane(1)), (6, 4));
    assert!(
        rows.iter().any(|row| row.outside_slice),
        "burn-in and overrun"
    );
    assert!(logs.contains("passed its slice, 0 left"), "{logs}");
    assert!(!logs.contains("slices unfinished"), "{logs}");
    assert!(
        report.to_json()["stamp"]["weakened_conditions"]
            .as_array()
            .unwrap()
            .contains(&json!(
                "Reply-spliced graph prompts are segment-composed; cross-reply BPE and live-count parity are not claimed"
            ))
    );

    // Every primer is submitted before any replay request, and each primed
    // chain resumes in its primer's session under its cache-bust salt.
    let primers: Vec<&Sent> = sent
        .iter()
        .filter(|submit| submit.max_output_tokens == 1)
        .collect();
    assert!(
        sent[..primers.len()]
            .iter()
            .all(|s| s.max_output_tokens == 1)
    );
    assert!(sent.iter().all(|submit| submit.cache_salt.is_some()));
    for primer in &primers {
        assert!(
            sent.iter().any(|submit| submit.max_output_tokens != 1
                && submit.session == primer.session
                && submit.cache_salt == primer.cache_salt),
            "{primer:?} continues: {:#?}",
            sent
        );
    }
}

fn row_id(row: &Value) -> RequestId {
    let bytes: Vec<u8> = serde_json::from_value(row["id"].clone()).unwrap();
    RequestId::from_uuid_bytes(bytes.try_into().unwrap())
}

/// The hosted report exports each request's observer record as is, so the
/// record must carry the phase columns the live capture stamps. The loop's
/// two primers run in its synthesized WARMUP, which has no authored origin:
/// warmup, with no authored index, name or profiling index. Every other
/// request runs in the authored profiling phase 0, burn-in and overrun load
/// included.
#[test]
fn graph_loop_rows_carry_the_live_phase_identity() {
    let prepared = prepare_text(&graph_loop(json!({})));
    // The loop lowering synthesizes the primer-only WARMUP ahead of the one
    // authored profiling phase.
    assert_eq!(
        prepared.graph_authored_phase_indices_for_test(),
        [None, Some(0)]
    );
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    let primers: Vec<RequestId> = sent
        .iter()
        .filter(|submit| submit.max_output_tokens == 1)
        .map(|submit| submit.id)
        .collect();
    assert_eq!(primers.len(), 2, "{sent:#?}");
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), sent.len());
    let warmup = [
        json!("warmup"),
        Value::Null,
        Value::Null,
        json!("warmup"),
        Value::Null,
    ];
    let profiling = [
        json!("profiling"),
        json!(0),
        json!("profiling"),
        json!("profiling"),
        json!(0),
    ];
    let mut warmup_rows = 0;
    for row in records {
        let expected = if primers.contains(&row_id(row)) {
            warmup_rows += 1;
            &warmup
        } else {
            &profiling
        };
        assert_eq!(&phase_columns(row), expected, "{row}");
    }
    assert_eq!(warmup_rows, 2);
}

/// Drive real hosted graph execution and inspect exported native rows, not a
/// private correlation formatter. The edited lowered plan supplies flat,
/// branched and pinned cases under a fresh wire session. A continued wire
/// session is a runtime continuation coordinate (`request_identity`) minted by
/// the loop/resume producers the loop tests drive through this same runtime;
/// the static phase pipeline rebuilds its executing programs from the lowered
/// plans, so an authored program can never carry one here.
#[test]
fn graph_raw_rows_keep_native_report_keys_separate_from_wire_sessions() {
    use crate::hosted::plan::HostedDataset;
    use aiperf_core::model::graph::input::RECORD_CORRELATION_ID_METADATA;
    use aiperf_core::model::graph::model::{ExecutableGraphNode, graph_trace_instance_id};

    let turns: Vec<_> = (0..6)
        .map(|index| {
            json!({
                "messages":[{"role":"user","content":format!("turn-{index}")}], "max_tokens":4
            })
        })
        .collect();
    let text = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"template","url":"http://127.0.0.1:9",
            "extra":{"payload_template":r#"{"prompt":"session={{ request_info.conversation_id }} correlation={{ request_info.x_correlation_id }}"}"#}},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"dag_jsonl","sampling":"sequential","records":[
            {"session_id":"authored-root","turns":turns}
        ]},
        "phases":{"type":"concurrency","concurrency":1,"requests":6}
    }}).to_string();
    let prepared = prepare_text(&text);
    let run = &prepared.resolved_run().run;
    let mut corpus = crate::hosted::corpus::lower(run, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &mut corpus.plan.dataset else {
        panic!("graph")
    };
    let bundle = Arc::get_mut(&mut input.input).expect("lowered bundle is not shared yet");
    assert_eq!(bundle.programs.len(), 1);
    let program = &mut bundle.programs[0];
    let trace = graph_trace_instance_id(&program.profiling.trace.id, Some(0), 0);
    let mut expected = Vec::new();
    for (id, node) in Arc::make_mut(&mut program.profiling.graph.nodes) {
        let ExecutableGraphNode::Llm(node) = node else {
            panic!("llm")
        };
        let index = node.metadata["turn_index"].as_u64().unwrap();
        node.metadata.remove("lineage_session");
        node.metadata.remove(RECORD_CORRELATION_ID_METADATA);
        let correlation = match index {
            0 | 1 => format!("{trace}:{id}"),
            2 | 3 => {
                node.metadata
                    .insert("lineage_session".into(), json!("branch-a"));
                format!("{trace}:branch-a")
            }
            4 => {
                node.metadata
                    .insert("lineage_session".into(), json!("branch-b"));
                format!("{trace}:branch-b")
            }
            5 => {
                node.metadata
                    .insert("lineage_session".into(), json!("branch-b"));
                node.metadata
                    .insert(RECORD_CORRELATION_ID_METADATA.into(), json!("pinned-call"));
                "pinned-call".into()
            }
            _ => panic!("unexpected turn"),
        };
        expected.push((index, correlation));
    }
    expected.sort_by_key(|(index, _)| *index);
    assert_eq!(expected.len(), 6);
    let mut summary = prepared.summary().clone();
    let prompts = crate::hosted::corpus::tokenize(&corpus, run, &mut summary).unwrap();
    let body = crate::hosted::corpus::factory(corpus, prompts).unwrap();
    let (report, sent) = drive(HostedWorkload::scripted(
        body.factory("identity-test"),
        disclosure(),
    ));
    assert_eq!(sent.len(), 6, "{sent:#?}");
    let wire: &str = &trace;
    let raw = report.to_json();
    let records = raw["records"].as_array().unwrap();
    assert_eq!(records.len(), 6);
    for (submit, (index, correlation)) in sent.iter().zip(&expected) {
        assert_eq!(submit.position, *index as u32);
        assert_eq!(
            submit.session, wire,
            "wire session must not become the report key"
        );
        let body_identity = if *index == 5 { "pinned-call" } else { wire };
        let prompt = format!("session={body_identity} correlation={body_identity}");
        assert_eq!(&*submit.prompt, builtin().encode(&prompt).unwrap());
        let row = records.iter().find(|row| row_id(row) == submit.id).unwrap();
        assert_eq!(row["metrics"]["correlation_id"], *correlation, "{row}");
    }
    assert_ne!(expected[0].1, expected[1].1, "flat nodes are distinct");
    assert_eq!(expected[2].1, expected[3].1, "branch turns share identity");
    assert_ne!(expected[3].1, expected[4].1, "branches are distinct");
}

/// The two rows of [`authored_two_phase_graph`]: the warmup phase drains
/// first, so submission order is execution order.
fn authored_two_phase_columns(prepared: &crate::hosted::PreparedWorkload) -> [[Value; 5]; 2] {
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_eq!(sent.len(), 2, "{sent:#?}");
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), 2);
    let columns = |id: RequestId| {
        phase_columns(
            records
                .iter()
                .find(|row| row_id(row) == id)
                .unwrap_or_else(|| panic!("no row for {id:?}")),
        )
    };
    [columns(sent[0].id), columns(sent[1].id)]
}

/// A graph document with an authored warmup phase and an authored profiling
/// phase, one request each.
fn authored_two_phase_graph() -> String {
    json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
        "tokenizer": {"name": "builtin"},
        "dataset": {"type": "file", "format": "dag_jsonl", "sampling": "sequential", "records": [
            {"session_id": "root", "turns": [
                {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
            ]}
        ]},
        "phases": [
            {"name": "warmup", "kind": "warmup", "type": "concurrency",
             "concurrency": 1, "requests": 1},
            {"name": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1}
        ]
    }})
    .to_string()
}

/// Control: a graph run whose phases are all authored exports each phase's
/// authored position, the warmup row as authored phase 0 and the profiling
/// row as authored phase 1, the first profiling phase. The graph lowering
/// carries the explicit identity origin map `[Some(0), Some(1)]`; the empty
/// map, which `phase_identities` reads as the same identity and no current
/// lowering emits, is driven as well and must export identical rows.
#[test]
fn authored_graph_phases_rows_carry_their_execution_positions() {
    let prepared = prepare_text(&authored_two_phase_graph());
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Graph
    );
    assert_eq!(
        prepared.graph_authored_phase_indices_for_test(),
        [Some(0), Some(1)]
    );
    let expected = [
        [
            json!("warmup"),
            json!(0),
            json!("warmup"),
            json!("warmup"),
            Value::Null,
        ],
        [
            json!("profiling"),
            json!(1),
            json!("profiling"),
            json!("profiling"),
            json!(0),
        ],
    ];
    assert_eq!(authored_two_phase_columns(&prepared), expected);

    let mut empty_map = prepare_text(&authored_two_phase_graph());
    empty_map.replace_graph_authored_phase_indices_for_test(Vec::new());
    assert!(empty_map.graph_authored_phase_indices_for_test().is_empty());
    assert_eq!(authored_two_phase_columns(&empty_map), expected);
}

/// One Hermès request-only trace file holding a single recorded call.
fn hermes_single_call_trace(task_id: &str) -> Value {
    json!({
        "config": "sanitized-config", "model": "sanitized-model",
        "hardware": "sanitized-hardware", "engine": "sanitized-engine",
        "harness": "sanitized-harness", "task_id": task_id, "trial": 1,
        "tools": [],
        "turns": [{
            "prompt_tokens": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
            "input_messages": [{"role": "user", "content": format!("request-{task_id}")}],
            "output_message": {"role": "assistant", "content": format!("recorded-{task_id}")},
            "prefill_s": 0.125, "decode_s": 0.25
        }],
        "totals": {
            "prompt_tokens_peak": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
            "prefill_s": 0.125, "decode_s": 0.25, "total_s": 0.375
        }
    })
}

/// A request-only replay ramp and boundary call is warmup traffic sent inside
/// the authored profiling phase: its row exports the binary `warmup` phase
/// while keeping the profiling phase's identity, as the live graph sink does.
/// Unlike the loop's primers, which run in a synthesized WARMUP phase, these
/// requests separate the per-request phase from the phase's own phase.
#[test]
fn request_replay_exclusions_keep_the_profiling_phase_identity() {
    let temporary = tempfile::tempdir().expect("request-replay fixture directory");
    let traces = temporary.path().join("traces");
    std::fs::create_dir(&traces).expect("trace directory");
    for task in ["a-task", "b-task", "c-task"] {
        std::fs::write(
            traces.join(format!("{task}.json")),
            serde_json::to_vec(&hermes_single_call_trace(task)).unwrap(),
        )
        .expect("request-replay fixture writes");
    }
    let text = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:9"},
        "tokenizer": {"name": "builtin"},
        "dataset": {"type": "file", "format": "agent_recording", "sampling": "sequential",
            "path": traces.to_string_lossy(), "graph": {"source_format": "hermes"}},
        "phases": {"type": "concurrency", "name": "profiling", "concurrency": 1,
            "concurrency_ramp": {"duration": 2.0, "strategy": "linear"}}
    }})
    .to_string();
    let prepared = prepare_text(&text);
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Graph
    );
    assert_eq!(prepared.graph_authored_phase_indices_for_test(), [Some(0)]);
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    // Concurrency 1 marks the first call `ramp` and the second `boundary`.
    assert_eq!(sent.len(), 3, "{sent:#?}");
    let json = report.to_json();
    let records = json["records"].as_array().unwrap();
    assert_eq!(records.len(), 3);
    let identity = [json!(0), json!("profiling"), json!("profiling"), json!(0)];
    // Concurrency 1 admits the single-call traces in canonical order, so the
    // first two submissions are the ramp and boundary calls.
    let expected_phases = ["warmup", "warmup", "profiling"];
    for (submit, expected_phase) in sent.iter().zip(expected_phases) {
        let row = records
            .iter()
            .find(|row| row_id(row) == submit.id)
            .unwrap_or_else(|| panic!("no row for {:?}", submit.id));
        let [phase, index, name, kind, profiling_index] = phase_columns(row);
        assert_eq!(phase, json!(expected_phase), "{row}");
        assert_eq!(
            [index, name, kind, profiling_index],
            identity,
            "every request keeps the profiling phase identity: {row}"
        );
    }
}

/// A snapshot lane primes D-0 and replays the chopped remainder without
/// inventing missing replies. The later full D replay captures D-0's actual
/// two-token engine reply exactly once more than the chopped prompt contains.
#[test]
fn graph_snapshot_loop_chops_then_full_replay_uses_live_reply() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("snapshot-loop.dag.jsonl");
    std::fs::write(&path, snapshot_loop_rows()).unwrap();
    let prepared = prepare_text(&document(
        &path,
        1,
        json!({"replay_engine":"graph","burst_phase_starts":true}),
    ));
    let (report, sent) = drive(prepared.participant(disclosure()).unwrap());
    assert_loop_finished(&report, &sent, 1, 1, 10);
    assert_eq!(sent.len(), 14, "primer, chopped remainder, then full loop");
    assert_eq!(sent[0].max_output_tokens, 1, "D-0 boundary primer");
    assert_eq!(sent[1].max_output_tokens, 4, "chopped D-1 replay");
    let chopped = &sent[1];
    let full_d1 = &sent[11];
    assert_eq!(full_d1.max_output_tokens, 4);
    let ids = engine_reply_ids_for(&sent, &full_d1.session, 0);
    let occurrences = |prompt: &[u32]| {
        prompt
            .windows(ids.len())
            .filter(|window| *window == ids.as_slice())
            .count()
    };
    assert_eq!(
        occurrences(&full_d1.prompt),
        occurrences(&chopped.prompt) + 1,
        "full D-1 must splice D-0's actual two-token engine reply once more than the chopped prompt"
    );
}

/// Trajectory primers are warmup traffic and carry the isolation marker,
/// while their profiling continuations carry no warmup salt. The graph route
/// accepts only `first_turn_prefix`, so its positive control uses the original
/// fixture rather than pretending graph warmup-isolation targets are valid.
#[test]
fn graph_loop_primer_marker_uses_enclosing_phase() {
    let tokenizer = builtin();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    let rows = std::fs::read_to_string(graph_fixture())
        .unwrap()
        .lines()
        .map(|line| {
            let mut row: Value = serde_json::from_str(line).unwrap();
            row["context_mode"] = json!("deltas_with_responses");
            let session = row["session_id"].as_str().unwrap().to_owned();
            for (index, turn) in row["turns"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
                .skip(1)
            {
                turn["messages"].as_array_mut().unwrap().insert(
                    0,
                    json!({"role":"assistant","content":format!("recorded-{session}-{}", index - 1)}),
                );
            }
            row.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, rows).unwrap();
    for target in ["warmup_isolation_system", "warmup_isolation_first_turn"] {
        let mut document: Value =
            serde_json::from_str(&document(&path, 2, json!({"burst_phase_starts": true}))).unwrap();
        document["benchmark"]["dataset"]["cache_bust"] = json!({"target": target});
        let (_, sent) = drive(
            prepare_text(&document.to_string())
                .participant(disclosure())
                .unwrap(),
        );
        let primers: Vec<_> = sent
            .iter()
            .filter(|submit| submit.max_output_tokens == 1)
            .collect();
        assert_eq!(primers.len(), 2, "{target}: beta and beta-sub primers");
        let mut sessions = Vec::new();
        for primer in primers {
            assert_eq!(
                primer.cache_salt.as_deref(),
                Some("[warmup]\n\n"),
                "{target}: trajectory primer is warmup traffic"
            );
            let name = ["beta", "beta-sub"]
                .into_iter()
                .find(|name| {
                    let mut messages = match *name {
                        "beta" => vec![
                            json!({"role":"system","content":"beta-sys"}),
                            json!({"role":"user","content":"beta-0"}),
                        ],
                        "beta-sub" => vec![json!({"role":"user","content":"sub-0"})],
                        _ => panic!("unexpected test case"),
                    };
                    let marker_index = if target == "warmup_isolation_system" {
                        messages
                            .iter()
                            .position(|message| message["role"] == "system")
                            .unwrap_or(0)
                    } else {
                        messages
                            .iter()
                            .position(|message| message["role"] == "user")
                            .unwrap()
                    };
                    messages[marker_index]["content"] = json!(format!(
                        "[warmup]\n\n{}",
                        messages[marker_index]["content"].as_str().unwrap()
                    ));
                    let live = live_input("chat", &tokenizer, false, messages, None, None);
                    primer.prompt[..] == live.ids[..] && primer.prompt.len() == live.count
                })
                .unwrap_or_else(|| panic!("{target}: primer is not beta/beta-sub: {primer:?}"));
            sessions.push(name);
            let decoded = tokenizer.decode(&primer.prompt).unwrap();
            assert!(decoded.contains("[warmup]"), "{target}: {decoded:?}");
            let continuations: Vec<_> = sent
                .iter()
                .filter(|submit| submit.session == primer.session && submit.max_output_tokens != 1)
                .collect();
            assert!(!continuations.is_empty(), "{target}: missing continuation");
            assert!(
                continuations
                    .iter()
                    .all(|submit| submit.cache_salt.is_none()),
                "{target}: profiling continuation received warmup salt"
            );
        }
        sessions.sort_unstable();
        assert_eq!(sessions, ["beta", "beta-sub"], "{target}: unique primers");
    }

    // Non-isolated markers remain a positive control: the same primer carries
    // the live prefix marker and its continuation shares that salt.
    let mut document: Value = serde_json::from_str(&graph_loop(json!({}))).unwrap();
    document["benchmark"]["dataset"]["cache_bust"] = json!({"target": "first_turn_prefix"});
    let (_, sent) = drive(
        prepare_text(&document.to_string())
            .participant(disclosure())
            .unwrap(),
    );
    let primer = &sent[0];
    let salt = primer.cache_salt.as_deref().unwrap();
    assert!(salt.contains("[rid:"));
    let decoded = tokenizer.decode(&primer.prompt).unwrap();
    assert!(decoded.contains("[rid:"), "{decoded:?}");
    assert!(sent.iter().any(|submit| {
        submit.session == primer.session
            && submit.max_output_tokens != 1
            && submit.cache_salt == primer.cache_salt
    }));
}

/// The graph loop cut short by its time limit warns that its slices are
/// unfinished.
#[test]
fn graph_loop_cut_short_warns_its_slices_are_unfinished() {
    let prepared = prepare_text(&graph_loop(json!({"duration": 0.002})));
    let ((report, _), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        drive(prepared.participant(disclosure()).unwrap())
    });
    assert_eq!(report.verdict(), crate::hosted::RunVerdict::Ok);
    assert!(
        logs.contains("slices unfinished, so these results do not cover the whole loop."),
        "{logs}"
    );
}

/// The graph loop's lanes are fixed at preparation: a fork refuses a
/// concurrency overlay instead of failing at start.
#[test]
fn graph_loop_fork_refuses_a_concurrency_overlay() {
    let prepared = prepare_text(&graph_loop(json!({})));
    let error = prepared
        .fork(&crate::hosted::LoadOverlay {
            concurrency: std::num::NonZeroUsize::new(3),
            ..Default::default()
        })
        .err()
        .expect("the loop's lanes are prepared");
    assert!(
        error
            .to_string()
            .contains("one lane per unit of concurrency"),
        "{error}"
    );
}

// ---------- prompts equal live client input by construction ----------

fn loop_tools() -> Value {
    json!([{"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the workspace",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
    }}])
}

fn vendor_system() -> Value {
    json!([{"type": "text", "text": "vendor rules"}])
}

/// What the live path records for one turn's body: the endpoint `endpoint`
/// formats it, its own extractor reads it, live accounting counts it, and
/// the ids are an independent tokenization of the same rendering.
struct LiveInput {
    count: usize,
    ids: Vec<u32>,
}

fn live_input(
    endpoint: &str,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    template: bool,
    messages: Vec<Value>,
    tools: Option<&Value>,
    raw_system: Option<&Value>,
) -> LiveInput {
    live_input_with(
        endpoint, tokenizer, template, messages, tools, raw_system, None,
    )
}

/// [`live_input`] with the turn's authored body overrides (`extra`).
fn live_input_with(
    endpoint: &str,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    template: bool,
    messages: Vec<Value>,
    tools: Option<&Value>,
    raw_system: Option<&Value>,
    extra: Option<&Value>,
) -> LiveInput {
    let array = |value: Option<&Value>| value.map(|value| value.as_array().unwrap().clone());
    let turn = aiperf_core::endpoints::models::Turn {
        raw_messages: Some(messages),
        raw_tools: array(tools),
        raw_system: array(raw_system),
        extra_body: extra.map(|extra| extra.as_object().unwrap().clone()),
        ..Default::default()
    };
    live_turn_input(endpoint, None, None, tokenizer, template, turn)
}

/// [`live_input`] for one formatted `turn`, under a profile whose body
/// defaults are `profile_extra` (`benchmark.endpoint.extra`) and whose
/// request template is `body_template`.
fn live_turn_input(
    endpoint: &str,
    profile_extra: Option<&Value>,
    body_template: Option<&str>,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    template: bool,
    turn: aiperf_core::endpoints::models::Turn,
) -> LiveInput {
    live_request_input(
        endpoint,
        aiperf_core::endpoints::RawEndpointConfig {
            extra: profile_extra.map(|extra| extra.as_object().unwrap().clone()),
            template: body_template.map(str::to_owned),
            ..aiperf_core::endpoints::RawEndpointConfig::default()
        },
        tokenizer,
        template,
        turn,
        None,
    )
}

/// [`live_turn_input`] under an explicit endpoint `config` and the live
/// graph worker's `session` (its correlation and conversation id).
fn live_request_input(
    endpoint: &str,
    config: aiperf_core::endpoints::RawEndpointConfig,
    tokenizer: &Arc<dyn aiperf_core::model::exchange::TextTokenizer>,
    template: bool,
    turn: aiperf_core::endpoints::models::Turn,
    session: Option<&str>,
) -> LiveInput {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new(endpoint).unwrap(),
            config,
        )
        .unwrap();
    let request = aiperf_core::endpoints::PreparedRequest::new(
        "mock-model",
        std::slice::from_ref(&turn),
        None,
        None,
        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        None,
        session,
        session,
    );
    let body = endpoint
        .format_payload(&request)
        .unwrap()
        .materialize_standalone()
        .unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let extracted = endpoint.extract_payload_inputs(&body);
    let count = aiperf_core::request_execution::token_accounting::EndpointInputTokenCounter::new(
        tokenizer.clone(),
        template,
    )
    .count_extracted(&extracted)
    .unwrap()
    .expect("a tokenizable body");
    let templated = extracted
        .messages
        .as_deref()
        .filter(|messages| template && !messages.is_empty())
        .and_then(|messages| {
            tokenizer
                .encode_prompt_template(messages, true, std::time::SystemTime::UNIX_EPOCH)
                .ok()
                .flatten()
        });
    let ids = match templated {
        Some(mut ids) => {
            if !extracted.tool_texts.is_empty() {
                ids.extend(tokenizer.encode(&extracted.tool_texts.join(" ")).unwrap());
            }
            ids
        }
        None => tokenizer.encode(&extracted.texts.join(" ")).unwrap(),
    };
    LiveInput { count, ids }
}

/// Root `root`'s resolved window through turn `last`, with the session
/// marker on its first user message as live projection places it.
fn window(root: &str, last: usize, marker: &str) -> Vec<Value> {
    let mut messages = vec![
        json!({"role": "system", "content": "loop-sys"}),
        json!({"role": "user", "content": format!("{marker}loop-{root}-0")}),
    ];
    for index in 1..=last {
        messages.push(
            json!({"role": "assistant", "content": format!("recorded-{root}-{}", index - 1)}),
        );
        messages.push(json!({"role": "user", "content": format!("loop-{root}-{index}")}));
    }
    messages
}

/// Loop rows with tools on every turn and `raw_system` from D's first turn.
fn rich_rows() -> String {
    let tools = loop_tools();
    loop_rows_edited(|root, index, turn| {
        turn["tools"] = tools.clone();
        if root == "D" && index == 0 {
            turn["raw_system"] = vendor_system();
        }
    })
}

/// D0 authors tools and D1 omits them: live delta-context projection inherits
/// D0's tools, and the hosted D1 prompt preserves those schemas and token count.
#[test]
fn trajectory_delta_successor_inherits_omitted_tools() {
    let tokenizer = builtin();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tools.dag.jsonl");
    let tools = loop_tools();
    std::fs::write(
        &path,
        loop_rows_edited(|root, index, turn| {
            if root == "D" && index == 0 {
                turn["tools"] = tools.clone();
            }
        }),
    )
    .unwrap();
    let (_, sent) = drive(
        prepare_text(&document(&path, 1, json!({})))
            .participant(disclosure())
            .unwrap(),
    );
    let live = |salt: &str| {
        live_input(
            "chat",
            &tokenizer,
            false,
            window("D", 1, salt),
            Some(&tools),
            None,
        )
    };
    let without_tools =
        |salt: &str| live_input("chat", &tokenizer, false, window("D", 1, salt), None, None);
    assert!(
        sent.iter().any(|submit| {
            let salt = submit.cache_salt.as_deref().unwrap_or("");
            let expected = live(salt);
            submit.position == 1
                && submit.prompt[..] == expected.ids[..]
                && submit.prompt.len() == expected.count
                && submit.prompt[..] != without_tools(salt).ids[..]
        }),
        "no D1 prompt inherited D0's tools with its actual cache salt"
    );
}

fn with_endpoint(document: &str, endpoint: &str) -> String {
    let mut document: Value = serde_json::from_str(document).unwrap();
    document["benchmark"]["endpoint"]["type"] = json!(endpoint);
    document.to_string()
}

fn builtin() -> Arc<dyn aiperf_core::model::exchange::TextTokenizer> {
    Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin())
}

/// Every D request of the trajectory loop submits exactly the ids live
/// client accounting records for its Chat body, its session marker included:
/// the tools reach the body and Chat drops the authored `raw_system`, as the
/// live endpoint does. (The trajectory route compiles Chat message programs
/// only, so it refuses Messages.)
#[test]
fn trajectory_prompts_equal_live_chat_input() {
    let tokenizer = builtin();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(&path, rich_rows()).unwrap();
    let (_, sent) = drive(
        prepare_text(&document(&path, 1, json!({})))
            .participant(disclosure())
            .unwrap(),
    );
    // The primer replays D-0; D alone has turns 2 and 3.
    let d: Vec<&Sent> = std::iter::once(&sent[0])
        .chain(sent.iter().filter(|submit| submit.position >= 2))
        .collect();
    assert!(d.len() > 2, "the loop replays D's later turns");
    for submit in d {
        let marker = submit.cache_salt.as_deref().expect("the session marker");
        assert!(marker.starts_with("[rid:"), "{marker:?}");
        let live = live_input(
            "chat",
            &tokenizer,
            false,
            window("D", submit.position as usize, marker),
            Some(&loop_tools()),
            Some(&vendor_system()),
        );
        assert_eq!(submit.prompt[..], live.ids[..], "{submit:?}");
        assert_eq!(submit.prompt.len(), live.count);
        // The body Chat sends carries no raw_system tokens.
        let without = live_input(
            "chat",
            &tokenizer,
            false,
            window("D", submit.position as usize, marker),
            Some(&loop_tools()),
            None,
        );
        assert_eq!(live.ids, without.ids);
    }
}

/// With a chat template the hosted ids are the template's rendering plus
/// the tool text, as the live count reads it.
#[test]
fn trajectory_prompts_equal_live_input_with_a_chat_template() {
    let dir = tempfile::tempdir().unwrap();
    let vocabulary: serde_json::Map<String, Value> =
        ["[UNK]", "BOS", "user", "assistant", "system"]
            .iter()
            .enumerate()
            .map(|(id, word)| ((*word).to_owned(), json!(id)))
            .collect();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"}})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"chat_template": "BOS {% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"})
            .to_string(),
    )
    .unwrap();
    let tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer> = Arc::new(
        aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(dir.path()).unwrap(),
    );
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(&path, rich_rows()).unwrap();
    let mut document: Value = serde_json::from_str(&document(&path, 1, json!({}))).unwrap();
    document["benchmark"]["tokenizer"] =
        json!({"name": dir.path().to_string_lossy(), "apply_chat_template": true});
    let (_, sent) = drive(
        prepare_text(&document.to_string())
            .participant(disclosure())
            .unwrap(),
    );
    let marker = sent[0].cache_salt.as_deref().unwrap();
    let live = live_input(
        "chat",
        &tokenizer,
        true,
        window("D", 0, marker),
        Some(&loop_tools()),
        Some(&vendor_system()),
    );
    assert_eq!(live.ids[0], 1, "the template renders");
    assert_eq!(sent[0].prompt[..], live.ids[..]);
    assert_eq!(sent[0].prompt.len(), live.count);
}

/// Reply-free graph prompts equal live client input on Chat and Messages.
/// Reply-spliced prompts preserve every static segment, complete engine reply
/// sequence and one-time tool rendering, without claiming cross-reply BPE
/// parity against unavailable server text.
#[test]
fn graph_prompts_match_live_unspliced_and_preserve_spliced_sequences() {
    let tokenizer = builtin();
    let mut messages_raw_system = 0;
    for endpoint in ["chat", "messages"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("loop.dag.jsonl");
        std::fs::write(&path, graph_rows(rich_rows())).unwrap();
        let (_, sent) = drive(
            prepare_text(&with_endpoint(
                &document(
                    &path,
                    1,
                    json!({"replay_engine": "graph", "burst_phase_starts": true}),
                ),
                endpoint,
            ))
            .participant(disclosure())
            .unwrap(),
        );
        let (mut whole, mut spliced) = (0, 0);
        for submit in &sent {
            let marker = submit.cache_salt.as_deref().unwrap();
            let matched = ["A", "B", "C", "D"].iter().any(|root| {
                if session_root(&submit.session) != *root {
                    return false;
                }
                // Delta-context successors inherit D0's omitted raw_system.
                let raw_system = (*root == "D").then(vendor_system);
                let live = live_input(
                    endpoint,
                    &tokenizer,
                    false,
                    window(root, submit.position as usize, marker),
                    Some(&loop_tools()),
                    raw_system.as_ref(),
                );
                if submit.prompt[..] != live.ids[..] {
                    return false;
                }
                assert_eq!(submit.prompt.len(), live.count);
                if endpoint == "messages" && raw_system.is_some() {
                    // The same window on Chat, which drops raw_system. Use the
                    // submitted position: comparing every turn against turn 0
                    // would make the comparison vacuous for D>0.
                    let chat = live_input(
                        "chat",
                        &tokenizer,
                        false,
                        window(root, submit.position as usize, marker),
                        Some(&loop_tools()),
                        raw_system.as_ref(),
                    );
                    assert!(live.count > chat.count, "{submit:?}");
                    messages_raw_system += 1;
                }
                true
            });
            if !matched {
                // A prompt carrying live replies cannot equal a live body,
                // which holds their text. Compare the complete rendering: the
                // first turn as live input, every distinct two-token reply and
                // authored delta, then the tool text after the final message.
                assert!(submit.position > 0, "{endpoint}: {submit:?}");
                let position = submit.position as usize;
                let exact = ["A", "B", "C", "D"].iter().any(|root| {
                    if session_root(&submit.session) != *root {
                        return false;
                    }
                    // The inherited raw_system renders once in the initial
                    // segment, not again for each authored delta.
                    let raw_system = (*root == "D").then(vendor_system);
                    let mut expected = live_input(
                        endpoint,
                        &tokenizer,
                        false,
                        window(root, 0, marker),
                        None,
                        raw_system.as_ref(),
                    )
                    .ids;
                    for index in 1..=position {
                        let tools = (index == position).then(loop_tools);
                        // Ordinary predecessors retain their engine replies.
                        // A primer's separate reply is absent everywhere.
                        if !is_loop_primer(&sent, &submit.session, (index - 1) as u32) {
                            expected.extend(tokenizer.encode(" ").unwrap());
                            expected.extend(reply_ids_for(
    &sent,
    &submit.session,
    (index - 1) as u32,
));
                        }
                        expected.extend(
                            live_input(
                                endpoint,
                                &tokenizer,
                                false,
                                vec![
                                    json!({"role": "assistant", "content": format!(" recorded-{root}-{}", index - 1)}),
                                    json!({"role": "user", "content": format!("loop-{root}-{index}")}),
                                ],
                                tools.as_ref(),
                                None,
                            )
                            .ids,
                        );
                    }
                    assert_eq!(&submit.prompt[..], expected.as_slice(), "{submit:?} expected {expected:?}");
                    true
                });
                assert!(exact, "{endpoint}: {submit:?}");
                spliced += 1;
            } else {
                whole += 1;
            }
        }
        assert!(whole > 0, "{endpoint}: no whole-prompt arm executed");
        assert!(spliced > 0, "{endpoint}: no reply-spliced arm executed");
        assert_eq!(whole + spliced, sent.len(), "{endpoint}: dropped prompts");
        assert_primer_replies_absent(&sent);
    }
    // Messages renders D's raw_system where Chat drops it.
    assert!(messages_raw_system > 0);
}

/// The graph loop rows on the engine's `dag_jsonl` default context mode.
fn graph_rows(rows: String) -> String {
    let rows = rows
        .replace("\"context_mode\":\"deltas_with_responses\",", "")
        .replace(",\"context_mode\":\"deltas_with_responses\"", "");
    assert!(!rows.contains("context_mode"));
    rows
}

/// System-target markers on a session whose `raw_system` would carry them
/// live (`request::cache_bust`) never reach the Chat body, which drops
/// `raw_system` and the marker with it. The same precedence holds for D1,
/// which omits raw_system and inherits D0's value under delta replay.
#[test]
fn trajectory_chat_drops_raw_system_and_its_marker() {
    let tokenizer = builtin();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("system.dag.jsonl");
    std::fs::write(
        &path,
        loop_rows_edited(|_, index, turn| {
            if index == 0 {
                turn["raw_system"] = vendor_system();
            }
        }),
    )
    .unwrap();
    for target in ["system_prefix", "system_suffix", "warmup_isolation_system"] {
        let mut document: Value = serde_json::from_str(&document(&path, 1, json!({}))).unwrap();
        document["benchmark"]["dataset"]["cache_bust"] = json!({"target": target});
        let prepared = prepare_text(&document.to_string());
        let prompts = prepared.prepared_prompts_for_test();
        let host = prepared.participant(disclosure()).unwrap();
        let (_, sent) = drive(host);
        let salt = sent[0].cache_salt.as_deref();
        assert!(salt.is_some(), "{target}: marker fixture must be active");
        let expected = |index| {
            live_input(
                "chat",
                &tokenizer,
                false,
                window("D", index, ""),
                None,
                Some(&vendor_system()),
            )
        };
        let first = expected(0);
        assert_eq!(sent[0].prompt[..], first.ids[..], "{target}");
        assert_eq!(sent[0].prompt.len(), first.count, "{target}");

        // Force fallback rendering with no materialized body for D0 and for
        // omitted-successor D1. raw_system and its inheritance still win over
        // the intrinsic system-message patch for every system target.
        let mut cache = crate::hosted::corpus::MarkedPromptCache::default();
        for index in 0..=1 {
            let expected = expected(index);
            let emitted = prompts
                .emitted_prompt(
                    ("D", index),
                    None,
                    salt,
                    aiperf_core::model::exchange::credit::CreditPhase::Warmup,
                    &mut cache,
                )
                .unwrap();
            assert_eq!(emitted.ids[..], expected.ids[..], "{target}: D{index}");
            assert_eq!(emitted.ids.len(), expected.count, "{target}: D{index}");
        }
    }
}

/// A graph node's authored body override reaches its hosted prompt exactly as
/// the live Messages body merges it: `extra.system` replaces the system text.
#[test]
fn graph_body_overrides_reach_the_prompt_as_live() {
    let tokenizer = builtin();
    let extra = json!({"system": [{"type": "text", "text": "vendor rules"}]});
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(
        &path,
        graph_rows(loop_rows_edited(|_, index, turn| {
            if index == 0 {
                turn["extra"] = extra.clone();
            }
        })),
    )
    .unwrap();
    let (_, sent) = drive(
        prepare_text(&with_endpoint(
            &document(
                &path,
                1,
                json!({"replay_engine": "graph", "burst_phase_starts": true}),
            ),
            "messages",
        ))
        .participant(disclosure())
        .unwrap(),
    );
    let mut overridden = 0;
    for submit in sent.iter().filter(|submit| submit.position == 0) {
        let marker = submit.cache_salt.as_deref().unwrap();
        let matched = ["A", "B", "C", "D"].iter().any(|root| {
            let live = live_input_with(
                "messages",
                &tokenizer,
                false,
                window(root, 0, marker),
                None,
                None,
                Some(&extra),
            );
            let plain = live_input(
                "messages",
                &tokenizer,
                false,
                window(root, 0, marker),
                None,
                None,
            );
            // Messages merges the override over the hoisted system text.
            assert_ne!(live.ids, plain.ids, "the override renders");
            submit.prompt[..] == live.ids[..] && submit.prompt.len() == live.count
        });
        assert!(matched, "{submit:?}");
        overridden += 1;
    }
    assert!(overridden > 0);
}

/// The profile's body defaults (`benchmark.endpoint.extra`) appear once in the
/// live body, so they render once in a hosted graph prompt across a reply
/// splice: the turn before the first reply is the live input under the
/// profile, and the authored delta after the last reply renders as the
/// endpoint without the defaults formats it, with no second `extra.system`.
#[test]
fn graph_profile_body_defaults_render_once_across_a_reply_splice() {
    let tokenizer = builtin();
    let extra = json!({"system": [{"type": "text", "text": "vendor rules"}]});
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(&path, graph_rows(loop_rows())).unwrap();
    let mut document: Value = serde_json::from_str(&with_endpoint(
        &document(
            &path,
            1,
            json!({"replay_engine": "graph", "burst_phase_starts": true}),
        ),
        "messages",
    ))
    .unwrap();
    document["benchmark"]["endpoint"]["extra"] = extra.clone();
    let (_, sent) = drive(
        prepare_text(&document.to_string())
            .participant(disclosure())
            .unwrap(),
    );
    let messages_turn = |messages: Vec<Value>| aiperf_core::endpoints::models::Turn {
        raw_messages: Some(messages),
        ..Default::default()
    };
    let vendor = tokenizer.encode("vendor rules").unwrap();
    let occurrences = |ids: &[u32]| {
        ids.windows(vendor.len())
            .filter(|window| *window == vendor.as_slice())
            .count()
    };
    let (mut whole, mut spliced) = (0, 0);
    for submit in &sent {
        let marker = submit.cache_salt.as_deref().unwrap();
        assert_eq!(occurrences(&submit.prompt), 1, "{submit:?}");
        let live = |root: &str, last: usize| {
            live_turn_input(
                "messages",
                Some(&extra),
                None,
                &tokenizer,
                false,
                messages_turn(window(root, last, marker)),
            )
        };
        let position = submit.position as usize;
        let matched = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let live = live(root, position);
            submit.prompt[..] == live.ids[..] && submit.prompt.len() == live.count
        });
        if matched {
            whole += 1;
            continue;
        }
        // A reply-spliced prompt (the graph route threads live replies into
        // the history): the live input of the turn before the first reply
        // under the profile, every distinct two-token reply and authored
        // delta, then the last delta rendered without the profile's defaults.
        let found = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let mut expected = live(root, 0).ids;
            for index in 1..=position {
                // Keep every ordinary predecessor's reply; the primer's
                // separate one-token reply is absent everywhere.
                if !is_loop_primer(&sent, &submit.session, (index - 1) as u32) {
                    expected.extend(tokenizer.encode(" ").unwrap());
                    expected.extend(reply_ids_for(
    &sent,
    &submit.session,
    (index - 1) as u32,
));
                }
                expected.extend(
                    live_turn_input(
                        "messages",
                        None,
                        None,
                        &tokenizer,
                        false,
                        messages_turn(vec![
                            json!({"role": "assistant", "content": format!(" recorded-{root}-{}", index - 1)}),
                            json!({"role": "user", "content": format!("loop-{root}-{index}")}),
                        ]),
                    )
                    .ids,
                );
            }
            assert_eq!(&submit.prompt[..], expected.as_slice(), "{submit:?} expected {expected:?}");
            true
        });
        assert!(found, "{submit:?}");
        spliced += 1;
    }
    assert!(whole > 0, "some prompt carries no reply");
    assert!(spliced > 0, "some prompt splices a reply");
    assert_primer_replies_absent(&sent);
}

/// A graph turn as the live graph worker formats it: the authored messages,
/// with their logical text for an endpoint that reads only text.
fn graph_turn(messages: Vec<Value>) -> aiperf_core::endpoints::models::Turn {
    aiperf_core::endpoints::models::Turn {
        texts: aiperf_workloads::graph::materialize::logical_text::from_messages(&messages)
            .into_iter()
            .collect(),
        raw_messages: Some(messages),
        ..Default::default()
    }
}

/// The loop rows replayed as a plain `dag_jsonl` graph run (no
/// `agentperf-v2` scenario, whose required cache bust Completions and
/// templates do not support) on `endpoint`, with `edit` applied.
fn graph_endpoint_run(endpoint: &str, edit: impl Fn(&mut Value)) -> Vec<Sent> {
    try_graph_endpoint_run(loop_rows(), endpoint, edit).unwrap_or_else(|error| panic!("{error}"))
}

/// [`graph_endpoint_run`] over `rows`, returning the first run failure.
fn try_graph_endpoint_run(
    rows: String,
    endpoint: &str,
    edit: impl Fn(&mut Value),
) -> Result<Vec<Sent>, String> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(&path, graph_rows(rows)).unwrap();
    let mut document: Value = serde_json::from_str(&with_endpoint(
        &document(
            &path,
            1,
            json!({"replay_engine": "graph", "burst_phase_starts": true}),
        ),
        endpoint,
    ))
    .unwrap();
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("scenario");
    document["benchmark"]["phases"]["sessions"] = json!(LOOP_ROOTS.len());
    edit(&mut document);
    try_drive(
        prepare_text(&document.to_string())
            .participant(disclosure())
            .unwrap(),
    )
    .map(|(_, sent)| sent)
}

/// Completions reads only `Turn.texts`, which the live graph worker fills
/// with the messages' logical text. Reply-free prompts equal live input.
/// Reply-spliced prompts preserve the first turn, every complete reply and
/// each authored delta under the segment-composition scope, not cross-reply
/// BPE parity.
#[test]
fn graph_completions_prompts_preserve_static_segments_and_reply_sequences() {
    let tokenizer = builtin();
    let sent = graph_endpoint_run("completions", |_| {});
    let live = |messages: Vec<Value>| {
        live_turn_input(
            "completions",
            None,
            None,
            &tokenizer,
            false,
            graph_turn(messages),
        )
    };
    let (mut whole, mut spliced) = (0, 0);
    for submit in &sent {
        assert!(!submit.prompt.is_empty(), "{submit:?}");
        let marker = submit.cache_salt.as_deref().unwrap_or("");
        let position = submit.position as usize;
        let matched = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let live = live(window(root, position, marker));
            submit.prompt[..] == live.ids[..] && submit.prompt.len() == live.count
        });
        if matched {
            whole += 1;
            continue;
        }
        let found = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let mut expected = live(window(root, 0, marker)).ids;
            for index in 1..=position {
                // Each scripted engine reply has a distinct two-token ID
                // sequence; every occurrence must survive between its deltas.
                let reply_ids = reply_ids_for(&sent, &submit.session, (index - 1) as u32);
                if !reply_ids.is_empty() {
                    expected.extend(tokenizer.encode(" ").unwrap());
                    expected.extend(reply_ids);
                }
                expected.extend(live(vec![
                    json!({"role": "assistant", "content": format!(" recorded-{root}-{}", index - 1)}),
                    json!({"role": "user", "content": format!("loop-{root}-{index}")}),
                ]).ids);
            }
            if submit.prompt[..] != expected[..] {
                let index = submit
                    .prompt
                    .iter()
                    .zip(&expected)
                    .position(|(actual, expected)| actual != expected)
                    .unwrap();
                for offset in 0..=1 {
                    eprintln!(
                        "mismatch token {}: actual={:?} expected={:?}",
                        index + offset,
                        tokenizer.decode(&submit.prompt[index + offset..index + offset + 1]),
                        tokenizer.decode(&expected[index + offset..index + offset + 1])
                    );
                }
            }
            assert_eq!(&submit.prompt[..], expected.as_slice(), "{submit:?} expected {expected:?}");
            true
        });
        assert!(found, "{submit:?}");
        spliced += 1;
    }
    assert!(whole > 0, "some prompt carries no reply");
    assert!(spliced > 0, "some prompt splices a reply");
}

/// A request template that renders only its own literal text never carries
/// the graph history, so its live body is that literal whatever the history
/// or replies hold: every hosted prompt, after a reply too, is exactly the
/// literal's live input, never repeated per chunk.
#[test]
fn graph_template_literal_renders_once_across_a_reply_splice() {
    let tokenizer = builtin();
    let body = r#"{"prompt": "fixed instructions", "texts": {{ texts|tojson }}}"#;
    let live = live_turn_input(
        "template",
        None,
        Some(body),
        &tokenizer,
        false,
        graph_turn(vec![json!({"role": "user", "content": "loop-A-0"})]),
    );
    assert_eq!(live.ids, tokenizer.encode("fixed instructions").unwrap());
    // Both documented template sources: the typed `template` and the
    // profile's `extra.payload_template`, which the body must keep.
    for typed in [true, false] {
        let sent = graph_endpoint_run("template", |document| {
            if typed {
                document["benchmark"]["endpoint"]["template"] = json!({"body": body});
            } else {
                document["benchmark"]["endpoint"]["extra"] = json!({"payload_template": body});
            }
        });
        assert!(sent.iter().any(|submit| submit.position > 0));
        for submit in &sent {
            assert_eq!(submit.prompt[..], live.ids[..], "{typed}: {submit:?}");
        }
    }
}

/// A template that reads only the assistant messages carries every reply:
/// its engine ids land where the live body holds the reply text, never a
/// placeholder or probe text, and the authored assistant text follows.
#[test]
fn graph_assistant_only_template_splices_reply_ids() {
    let tokenizer = builtin();
    let body = r#"{"prompt": "assistant:{% for m in turn.raw_messages %}{% if m.role == 'assistant' %} {{ m.content }}{% endif %}{% endfor %}"}"#;
    let sent = graph_endpoint_run("template", |document| {
        document["benchmark"]["endpoint"]["template"] = json!({"body": body});
    });
    let head = tokenizer.encode("assistant:").unwrap();
    let mut spliced = 0;
    for submit in &sent {
        assert!(submit.prompt.starts_with(&head), "{submit:?}");
        if submit.position == 0 {
            assert_eq!(submit.prompt[..], head[..], "{submit:?}");
            continue;
        }
        // Engine ids are opaque, not necessarily UTF-8. Compare the complete
        // sequence: each reply follows the template's literal space, then its
        // authored assistant delta, with no placeholder or sentinel ids.
        let position = submit.position as usize;
        let matched = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let mut expected = head.clone();
            for index in 0..position {
                let reply_ids = reply_ids_for(&sent, &submit.session, index as u32);
                if !reply_ids.is_empty() {
                    expected.extend(tokenizer.encode(" ").unwrap());
                    expected.extend(reply_ids);
                }
                expected.extend(
                    tokenizer
                        .encode(&format!(" recorded-{root}-{index}"))
                        .unwrap(),
                );
            }
            assert_eq!(
                &submit.prompt[..],
                expected.as_slice(),
                "{submit:?} expected {expected:?}"
            );
            true
        });
        assert!(matched, "{submit:?}");
        spliced += 1;
    }
    assert!(spliced > 0);
}

/// A profile-level override that replaces the prompt (Completions'
/// `extra.prompt`) leaves a live body without history or reply: every hosted
/// prompt, after a reply too, is that override's live input.
#[test]
fn graph_profile_prompt_override_renders_once() {
    let tokenizer = builtin();
    let extra = json!({"prompt": "fixed profile"});
    let sent = graph_endpoint_run("completions", |document| {
        document["benchmark"]["endpoint"]["extra"] = extra.clone();
    });
    let live = live_turn_input(
        "completions",
        Some(&extra),
        None,
        &tokenizer,
        false,
        graph_turn(vec![json!({"role": "user", "content": "loop-A-1"})]),
    );
    assert_eq!(live.ids, tokenizer.encode("fixed profile").unwrap());
    assert!(sent.iter().any(|submit| submit.position > 0));
    for submit in &sent {
        assert_eq!(submit.prompt[..], live.ids[..], "{submit:?}");
    }
}

/// A template-endpoint graph run whose body template is `body`, with every
/// request's hosted ids compared against the live body formatted under the
/// node's authored cap (`max_tokens: 4`) and the given `session`.
fn assert_graph_template_equals_live(
    body: &str,
    session: impl Fn(&Sent) -> Option<String>,
    expected: impl Fn(&Sent) -> String,
) {
    let tokenizer = builtin();
    let sent = graph_endpoint_run("template", |document| {
        document["benchmark"]["endpoint"]["template"] = json!({"body": body});
    });
    assert!(!sent.is_empty());
    for submit in &sent {
        let mut turn = graph_turn(vec![json!({"role": "user", "content": "loop"})]);
        turn.max_tokens = Some(4);
        let live = live_request_input(
            "template",
            aiperf_core::endpoints::RawEndpointConfig {
                template: Some(body.into()),
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
            &tokenizer,
            false,
            turn,
            session(submit).as_deref(),
        );
        assert_eq!(live.ids, tokenizer.encode(&expected(submit)).unwrap());
        assert_eq!(submit.prompt[..], live.ids[..], "{submit:?}");
    }
}

/// The live graph body carries the node's authored output cap; a template
/// reading it renders the same cap in the hosted prompt.
#[test]
fn graph_body_carries_the_authored_output_cap() {
    assert_graph_template_equals_live(
        r#"{"prompt": "max={{ max_tokens }}"}"#,
        |_| None,
        |_| "max=4".into(),
    );
}

/// The live graph worker formats each body under its trace instance as
/// correlation and conversation id; a template reading them renders the same
/// identity in the hosted prompt.
#[test]
fn graph_body_carries_the_session_identity() {
    assert_graph_template_equals_live(
        r#"{"prompt": "session={{ request_info.conversation_id }} correlation={{ request_info.x_correlation_id }}"}"#,
        |submit| Some(submit.session.clone()),
        |submit| format!("session={0} correlation={0}", submit.session),
    );
}

/// A node override that replaces the prompt (Completions' `prompt`) leaves a
/// live body that reads no history and so holds no reply: a reply-carrying
/// request renders the override once, with no splice, rather than being
/// refused.
#[test]
fn graph_prompt_replacing_override_renders_once_instead_of_refusing() {
    let tokenizer = builtin();
    let extra = json!({"prompt": "fixed override"});
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loop.dag.jsonl");
    std::fs::write(
        &path,
        graph_rows(loop_rows_edited(|_, index, turn| {
            if index > 0 {
                turn["extra"] = extra.clone();
            }
        })),
    )
    .unwrap();
    let mut document: Value = serde_json::from_str(&with_endpoint(
        &document(
            &path,
            1,
            json!({"replay_engine": "graph", "burst_phase_starts": true}),
        ),
        "completions",
    ))
    .unwrap();
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("scenario");
    document["benchmark"]["phases"]["sessions"] = json!(LOOP_ROOTS.len());
    let (_, sent) = drive(
        prepare_text(&document.to_string())
            .participant(disclosure())
            .unwrap(),
    );
    let mut turn = graph_turn(vec![json!({"role": "user", "content": "loop-A-1"})]);
    turn.extra_body = Some(extra.as_object().unwrap().clone());
    let live = live_turn_input("completions", None, None, &tokenizer, false, turn);
    assert_eq!(live.ids, tokenizer.encode("fixed override").unwrap());
    let overridden: Vec<&Sent> = sent.iter().filter(|submit| submit.position > 0).collect();
    assert!(!overridden.is_empty());
    for submit in overridden {
        assert_eq!(submit.prompt[..], live.ids[..], "{submit:?}");
        assert_eq!(submit.prompt.len(), live.count);
    }
}

/// Under a real chat template (role markers and a generation prompt), a
/// reply-spliced graph prompt is the template's rendering of the live body
/// with each reply's engine ids where the template placed the reply: the
/// templated history before the reply, the reply, then the templated
/// remainder through the generation prompt. A prompt without a reply equals
/// live templated input exactly.
#[test]
fn graph_chat_template_splices_reply_ids_into_the_rendering() {
    let dir = tempfile::tempdir().unwrap();
    let mut words = vec![
        "[UNK]".to_owned(),
        "BOS".into(),
        "user".into(),
        "assistant".into(),
        "system".into(),
        "loop-sys".into(),
    ];
    for (root, stamps) in LOOP_ROOTS {
        for index in 0..stamps.len() {
            words.push(format!("loop-{root}-{index}"));
            words.push(format!("recorded-{root}-{index}"));
        }
    }
    let vocabulary: serde_json::Map<String, Value> = words
        .into_iter()
        .enumerate()
        .map(|(id, word)| (word, json!(id)))
        .collect();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "[UNK]"}})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"chat_template": "BOS {% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"})
            .to_string(),
    )
    .unwrap();
    let tokenizer: Arc<dyn aiperf_core::model::exchange::TextTokenizer> = Arc::new(
        aiperf_core::tokenizers::HuggingFaceTokenizer::from_directory(dir.path()).unwrap(),
    );
    let sent = graph_endpoint_run("chat", |document| {
        document["benchmark"]["tokenizer"] =
            json!({"name": dir.path().to_string_lossy(), "apply_chat_template": true});
    });
    let encode = |text: &str| tokenizer.encode(text).unwrap();
    let (mut whole, mut spliced) = (0, 0);
    for submit in &sent {
        let position = submit.position as usize;
        if position == 0 {
            assert!(
                ["A", "B", "C", "D"].iter().any(|root| {
                    if session_root(&submit.session) != *root {
                        return false;
                    }
                    let live =
                        live_input("chat", &tokenizer, true, window(root, 0, ""), None, None);
                    assert_eq!(live.ids[0], 1, "the template renders");
                    submit.prompt[..] == live.ids[..] && submit.prompt.len() == live.count
                }),
                "{submit:?}"
            );
            whole += 1;
            continue;
        }
        // The graph route threads a live reply after every earlier user turn;
        // the template renders the reply's role marker, then its engine ids.
        let matched = ["A", "B", "C", "D"].iter().any(|root| {
            if session_root(&submit.session) != *root {
                return false;
            }
            let mut expected = encode(&format!(
                "BOS system loop-sys user loop-{root}-0 assistant "
            ));
            for index in 1..=position {
                expected.extend(reply_ids_for(&sent, &submit.session, (index - 1) as u32));
                expected.extend(encode(&format!(
                    "assistant recorded-{root}-{} user loop-{root}-{index} assistant ",
                    index - 1
                )));
            }
            // Every authored word is in the vocabulary, so no sentinel or
            // placeholder text reached the ids as an unknown word.
            assert_eq!(
                &submit.prompt[..],
                expected.as_slice(),
                "{submit:?} expected {expected:?}"
            );
            !submit.prompt.contains(&0)
        });
        assert!(matched, "{submit:?}");
        spliced += 1;
    }
    assert!(whole > 0 && spliced > 0, "whole {whole}, spliced {spliced}");
}

/// A template that renders the reply text's length uses the reply other than
/// verbatim: the hosted reply is engine ids with no text, so the run is
/// refused rather than submitting ids derived from a reply marker.
#[test]
fn graph_reply_length_template_is_refused() {
    let body =
        r#"{"prompt": "{% for m in turn.raw_messages %}{{ m.content | length }} {% endfor %}"}"#;
    let error = try_graph_endpoint_run(loop_rows(), "template", |document| {
        document["benchmark"]["endpoint"]["template"] = json!({"body": body});
    })
    .expect_err("a reply-length template has no hosted rendering");
    assert!(error.contains("other than verbatim"), "{error}");
}

/// Authored text that spells a reply marker is authored text: a reply-carrying Chat prompt holds each
/// reply once and ends with the authored delta's live input.
#[test]
fn graph_authored_marker_text_is_never_a_reply() {
    let tokenizer = builtin();
    let collision =
        aiperf_core::request_execution::token_accounting::ReplySplice::new(0, 0, &[]).probe;
    for authored in [
        format!("explain {collision} behavior"),
        "explain \u{E000}aiperf-reply-0\u{E001} behavior".to_owned(),
        "explain aiperf-reply- behavior".to_owned(),
    ] {
        let rows = loop_rows_edited(|root, index, turn| {
            if index > 0 {
                turn["messages"][1]["content"] = json!(format!("{authored} {root}-{index}"));
            }
        });
        let sent = try_graph_endpoint_run(rows, "chat", |_| {})
            .unwrap_or_else(|error| panic!("{authored:?}: {error}"));
        let spliced: Vec<&Sent> = sent.iter().filter(|submit| submit.position > 0).collect();
        assert!(!spliced.is_empty());
        for submit in spliced {
            let position = submit.position as usize;
            let matched = ["A", "B", "C", "D"].iter().any(|root| {
                if session_root(&submit.session) != *root {
                    return false;
                }
                let mut expected =
                    live_input("chat", &tokenizer, false, window(root, 0, ""), None, None).ids;
                for index in 1..=position {
                    let reply_ids = reply_ids_for(&sent, &submit.session, (index - 1) as u32);
                    if !reply_ids.is_empty() {
                        expected.extend(tokenizer.encode(" ").unwrap());
                        expected.extend(reply_ids);
                    }
                    expected.extend(
                        live_input(
                            "chat",
                            &tokenizer,
                            false,
                            vec![
                                json!({"role": "assistant", "content": format!(" recorded-{root}-{}", index - 1)}),
                                json!({"role": "user", "content": format!("{authored} {root}-{index}")}),
                            ],
                            None,
                            None,
                        )
                        .ids,
                    );
                }
                assert_eq!(&submit.prompt[..], expected.as_slice(), "{submit:?} expected {expected:?}");
            true
            });
            assert!(matched, "{authored:?}: {submit:?}");
        }
    }
}
