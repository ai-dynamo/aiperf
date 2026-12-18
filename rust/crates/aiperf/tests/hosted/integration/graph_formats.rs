// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Format-specific public hosted-path proof; these are not baseline goldens.

use super::zero_delay_host;
use aiperf_workloads::hosted::{
    AuthoredRun, ConfigSource, EngineEvidence, HostEnvironment, Observation, RunOverrides,
    StepInput, TerminalEcho, Usage, WorkloadFamily, prepare,
};
use aiperf_workloads::hosted::{HostDisclosure, LedgerDigestBuilder, SimInstant, TerminalStatus};
use serde_json::{Value, json};

fn run(format: &str, filename: &str, body: &str, options: Value) -> Vec<Value> {
    run_requests(format, filename, body, options, 1)
}

fn run_requests(
    format: &str,
    filename: &str,
    body: &str,
    options: Value,
    requests: u64,
) -> Vec<Value> {
    run_requests_with(format, filename, body, options, requests, |_| {})
}

/// [`run_requests`] with `edit` applied to the authored document.
fn run_requests_with(
    format: &str,
    filename: &str,
    body: &str,
    options: Value,
    requests: u64,
    edit: impl Fn(&mut Value),
) -> Vec<Value> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(filename);
    std::fs::write(&path, body).unwrap();
    let artifact = dir.path().join("must-not-be-published");
    let mut doc = json!({"schemaVersion":"2.0", "randomSeed":7, "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","path":path,"format":format,"sampling":"sequential"},
        "server_metrics":{"enabled":false},
        "artifacts":{"dir":artifact},
        "phases":{"type":"concurrency","concurrency":1,"requests":requests}
    }});
    for (key, value) in options.as_object().unwrap() {
        doc["benchmark"]["dataset"][key] = value.clone();
    }
    if matches!(
        format,
        "dynamo_trace" | "aiperf_trace" | "tracelab" | "weka_trace"
    ) {
        doc["benchmark"]["dataset"]["synthesis"] = json!({"cache_bust_target":"none"});
    }
    if format == "weka_trace" {
        doc["benchmark"]["replay_engine"] = json!("graph");
    }
    if format == "generated_agent" {
        // A finite num_sessions profile is eagerly lowered, but still owns its
        // pacing and seed: SourcePaced does not imply lazy generation.
        doc.as_object_mut().unwrap().remove("randomSeed");
        doc["benchmark"]["phases"] = json!({"type":"source_paced","requests":requests});
    }
    edit(&mut doc);
    let doc = doc.to_string();
    let prepared = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap_or_else(|error| panic!("{format}: {error:?}"));
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    if format == "weka_trace" {
        assert_eq!(
            prepared.summary().replay_engine,
            Some((
                aiperf_workloads::hosted::ReplayEngine::Graph,
                aiperf_workloads::hosted::EngineReason::Explicit,
            ))
        );
    }
    let mut host = prepared
        .participant(HostDisclosure {
            label: "A5 format stand-in engine".into(),
            facts: Default::default(),
        })
        .unwrap();
    let mut now = SimInstant::from_nanos(700);
    let output = host
        .start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let mut output = zero_delay_host(output, &mut host);
    let mut ledger = LedgerDigestBuilder::new();
    let mut rows: Vec<Value> = Vec::new();
    for _ in 0..100 {
        assert!(output.next_wakeup.is_none_or(|at| at > now));
        assert!(output.cancels.is_empty());
        assert!(!output.scrape);
        let mut facts = Vec::new();
        let end = SimInstant::from_nanos(now.as_nanos() + 1);
        for submit in output.submits {
            // Raw boundary output, not the prepared plan or a summary counter.
            let row = json!({"at_ns":now.as_nanos(), "id":format!("{:?}", submit.id),
                "uuid_bytes":submit.id.as_uuid_bytes(),
                "model":submit.model.as_str(), "prompt_ids":submit.prompt.ids.as_ref(),
                "source":format!("{:?}", submit.prompt.provenance.source),
                "identity":format!("{:?}", submit.prompt.provenance.identity),
                "max_output_tokens":submit.max_output_tokens,
                "session":submit.session.as_ref().map(|s| s.key.as_str())});
            let raw = serde_json::to_string(&row).unwrap();
            println!("{format} RAW_SUBMIT {raw}");
            rows.push(serde_json::from_str(&raw).unwrap());
            facts.push(Observation::Admitted {
                id: submit.id,
                at: now,
                reused_tokens: 0,
            });
            facts.push(Observation::Token {
                id: submit.id,
                at: end,
                token_id: 0xfedc_ba98,
            });
            facts.push(Observation::Terminal {
                id: submit.id,
                at: end,
                status: TerminalStatus::Completed,
                echo: TerminalEcho {
                    arrival: now,
                    input_tokens: submit.prompt.ids.len().try_into().unwrap(),
                },
                usage: Usage::default(),
                cause: None,
            });
            ledger
                .record(submit.id, TerminalStatus::Completed, end, 1)
                .unwrap();
        }
        if host.is_finished() {
            let report = host
                .finish(
                    ledger.finish(),
                    EngineEvidence {
                        format: "a5-format-test".into(),
                        body: json!({"stand_in":true}),
                    },
                )
                .unwrap_or_else(|failure| panic!("{format} finish: {:?}", failure.cause));
            let raw = serde_json::to_string(&report.to_json()).unwrap();
            println!("{format} RAW_REPORT {raw}");
            let report: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(report["ledger"]["by_status"], json!([rows.len(), 0, 0, 0]));
            assert_eq!(report["verdict"], "Ok");
            let records = report["records"].as_array().unwrap();
            assert_eq!(records.len(), rows.len());
            for row in &rows {
                let record = records
                    .iter()
                    .find(|record| record["id"] == row["uuid_bytes"])
                    .unwrap();
                assert_eq!(record["simulation_timing"]["ready_at_ns"], row["at_ns"]);
                assert_eq!(record["end_ns"], row["at_ns"].as_i64().unwrap() + 1);
                assert_eq!(record["first_token_ns"], record["end_ns"]);
                assert_eq!(record["output_tokens"], 1);
                assert_eq!(
                    record["metrics"]["tokens"]["client_input"],
                    row["prompt_ids"].as_array().unwrap().len()
                );
            }
            // Each row also reports whether its request entered results.
            for row in &mut rows {
                let record = records
                    .iter()
                    .find(|record| record["id"] == row["uuid_bytes"])
                    .unwrap();
                row["in_results"] = record["in_results"].clone();
            }
            if format == "generated_agent" {
                assert_eq!(report["stamp"]["provenance"]["seed"], 7);
            }
            assert!(
                !artifact.exists(),
                "hosted runtime may not publish artifacts"
            );
            assert_eq!(
                std::fs::read_dir(dir.path()).unwrap().count(),
                1,
                "only the authored source file remains; no runtime sidecar artifacts"
            );
            assert!(!rows.is_empty());
            return rows;
        }
        now = if facts.is_empty() {
            host.next_wakeup()
                .unwrap()
                .expect("unfinished host must have work")
        } else {
            end
        };
        output = host
            .step(StepInput {
                now,
                observations: &facts,
                halt: None,
            })
            .unwrap();
        output = zero_delay_host(output, &mut host);
    }
    panic!("{format} did not finish");
}

fn assert_shape(rows: &[Value], input: Option<usize>, output: u32) {
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["model"], "mock-model");
    assert_eq!(rows[0]["identity"], "Authored");
    let ids = rows[0]["prompt_ids"].as_array().unwrap();
    assert!(!ids.is_empty());
    if let Some(input) = input {
        assert_eq!(ids.len(), input);
    }
    assert_eq!(rows[0]["max_output_tokens"], output);
}

// Full raw-output, terminal and independent-digest proofs for these two formats
// live here.
#[test]
fn dag_jsonl_raw_output_reconciles_and_finishes() {
    let body = json!({"session_id":"root", "turns":[{
        "messages":[{"role":"user","content":"hello"}],"max_tokens":2
    }]})
    .to_string();
    let rows = run("dag_jsonl", "dag.jsonl", &body, json!({}));
    assert_shape(&rows, Some(1), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339]));
    assert_eq!(rows[0]["at_ns"], 700);
}

#[test]
fn weka_graph_raw_output_reconciles_and_finishes() {
    let body = json!({"id":"root","models":["mock-model"],"block_size":8,
        "hash_id_scope":"local","requests":[{"t":0.0,"type":"n",
        "model":"mock-model","in":16,"out":2,"hash_ids":[1,2],"api_time":0.001}]})
    .to_string();
    let rows = run(
        "weka_trace",
        "weka.jsonl",
        &body,
        json!({"prompts":{"corpus":"sonnet"}}),
    );
    assert_shape(&rows, Some(16), 2);
    assert_eq!(rows[0]["at_ns"], 700);
    assert!(rows[0]["session"].as_str().is_some_and(|s| !s.is_empty()));
}

#[test]
fn ambient_worker_group_conflict_refuses_before_generated_acquisition() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ambient_worker_group_conflict_refuses_before_generated_acquisition"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", Some("4")),
        ],
    ) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let missing = root.path().join("must-not-be-acquired.json");
    assert!(!missing.exists());
    let document = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":"generated_agent","path":missing},
        "runtime":{"worker_groups":1},
        "phases":{"type":"source_paced","requests":1}
    }})
    .to_string();
    let Err(error) = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    ) else {
        panic!("conflicting ambient partition must refuse before acquisition");
    };
    assert!(
        matches!(&error, aiperf_workloads::hosted::EmbedError::Unsupported { what, why }
            if what == "graph worker-group environment"
                && why.contains("AIPERF_WORKER_GROUP_COUNT=4")
                && why.contains("prepared worker_group_count=1")),
        "expected the typed worker-group refusal, not a missing-path acquisition error: {error:?}"
    );
    assert!(!missing.exists());
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn ambient_worker_group_non_graph_keeps_missing_file_precedence() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ambient_worker_group_non_graph_keeps_missing_file_precedence"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", Some("4")),
        ],
    ) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let missing = root.path().join("missing-scheduled.jsonl");
    let document = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":"single_turn","path":missing},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let Err(error) = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    ) else {
        panic!("missing scheduled input must fail offline acquisition");
    };
    let aiperf_workloads::hosted::EmbedError::Dataset(source) = error else {
        panic!("non-Graph error precedence changed: {error:?}");
    };
    let expected = format!(
        "offline mode: dataset file {} is not present",
        missing.display()
    );
    assert_eq!(source.to_string(), expected);
    assert_eq!(
        format!("{source:?}"),
        format!("PreparationMessage({expected:?})")
    );
}

#[test]
fn ambient_worker_group_conflict_refuses_a_scheduled_workload() {
    // The hosted composition is always one worker group. The scheduled source
    // would otherwise derive a shard from the ambient identity and silently
    // simulate part of the corpus, so a conflicting environment is refused as
    // a typed unsupported case after acquisition succeeds.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ambient_worker_group_conflict_refuses_a_scheduled_workload"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", Some("2")),
        ],
    ) {
        return;
    }
    let document = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "records":[{"text":"hello","output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let Err(error) = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&document),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    ) else {
        panic!("a conflicting ambient partition must refuse a scheduled workload");
    };
    assert!(
        matches!(&error, aiperf_workloads::hosted::EmbedError::Unsupported { why, .. }
            if why.contains("AIPERF_WORKER_GROUP_COUNT=2")
                && why.contains("prepared worker_group_count=1")),
        "expected the typed worker-group refusal, not another preparation error: {error:?}"
    );
}

fn single_group_public_probe() {
    let body = json!({"session_id":"root", "turns":[{
        "messages":[{"role":"user","content":"hello"}],"max_tokens":2
    }]})
    .to_string();
    let rows = run("dag_jsonl", "single-group.jsonl", &body, json!({}));
    assert_shape(&rows, Some(1), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339]));
    // A trace minted in profiling carries
    // its phase so warm-up and profiling traces cannot collide, and so a
    // time-bounded warm-up cannot shift a later identity. The phase is part of the
    // published session, deliberately — it is what makes the record say which
    // phase a request belonged to.
    assert_eq!(rows[0]["session"], "phase-0::root::instance-0");
}

#[test]
fn ambient_worker_group_absent_keeps_full_public_finish() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ambient_worker_group_absent_keeps_full_public_finish"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", None),
        ],
    ) {
        return;
    }
    single_group_public_probe();
}

#[test]
fn ambient_worker_group_equal_keeps_full_public_finish() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ambient_worker_group_equal_keeps_full_public_finish"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", Some("0")),
            ("AIPERF_WORKER_GROUP_COUNT", Some("1")),
        ],
    ) {
        return;
    }
    single_group_public_probe();
}

#[test]
fn conditional_graph_authored_branch_emits_raw_submission() {
    let body = json!({"graph":{"state":{"choice":{"type":"text"}}, "nodes":{
        "route":{"node_type":"llm","prompt":[{"role":"user","content":"hello"}],"output":"choice","max_tokens":2},
        "unselected":{"node_type":"llm","prompt":[{"role":"user","content":"must not run"}],"output":"choice"}
    }, "edges":[{"source":"START","target":"route"},
        {"source":"route","branches":{"yes":"END","no":"unselected"}},
        {"source":"unselected","target":"END"}]},
        "traces":[{"id":"chosen","selected_branches":{"route":"yes"}}]}).to_string();
    let rows = run("conditional_graph", "conditional.json", &body, json!({}));
    assert_shape(&rows, Some(1), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339])); // cl100k_base("hello")
}

#[test]
fn dynamo_trace_hash_prompt_emits_raw_submission() {
    let body = json!({"schema":"dynamo.request.trace.v1","event_type":"request_end",
        "event_time_unix_ms":1,"agent_context":{"session_id":"root"},"request":{
        "request_id":"request-1","model":"mock-model","input_tokens":16,"output_tokens":2,
        "replay":{"trace_block_size":16,"input_length":16,"input_sequence_hashes":[7]}}})
    .to_string();
    let rows = run("dynamo_trace", "dynamo.jsonl", &body, json!({}));
    assert_shape(&rows, Some(16), 2);
}

#[test]
fn aiperf_trace_recorded_output_emits_raw_submission() {
    let body = json!({"schema":"aiperf.trace.v1","block_size":16,"session_id":7,
        "segments":[{"role":"user","hash_ids":[7],"tokens":16},
            {"role":"assistant","hash_ids":[8],"tokens":2}],
        "inference_calls":[{"ts":0,"model":"mock-model","segment_refs":[0],
            "response_ref":1,"usage":{"output_tokens":2}}]})
    .to_string();
    let rows = run("aiperf_trace", "aiperf.jsonl", &body, json!({}));
    assert_shape(&rows, Some(16), 2);
}

#[test]
fn tracelab_recorded_geometry_emits_raw_submission() {
    let body = json!({"session_id":"claude:root","round_index":0,"model":"mock-model",
        "input_tokens_total":64,"prefix_tokens":0,"newly_append_tokens":64,"output_tokens":2,
        "timing_events":[{"event_type":"user_message","timestamp":"2026-08-25T00:00:00Z"},
            {"event_type":"text","timestamp":"2026-08-25T00:00:00.010Z"}]})
    .to_string();
    let rows = run(
        "tracelab",
        "tracelab.jsonl",
        &body,
        json!({"block_size":64}),
    );
    assert_shape(&rows, Some(64), 2);
}

#[test]
fn otel_genai_recorded_prompt_emits_raw_submission() {
    let body = json!({"resourceSpans":[{"scopeSpans":[{"spans":[{
    "traceId":"root","spanId":"llm","name":"chat","kind":3,
    "startTimeUnixNano":"200","endTimeUnixNano":"300","attributes":[
        {"key":"openinference.span.kind","value":{"stringValue":"LLM"}},
        {"key":"gen_ai.request.model","value":{"stringValue":"mock-model"}},
        {"key":"gen_ai.usage.output_tokens","value":{"intValue":"2"}},
        {"key":"input.value","value":{"stringValue":"hello"}}
    ]}]}]}]})
    .to_string();
    let rows = run("otel_genai", "otel.json", &body, json!({}));
    assert_shape(&rows, Some(1), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339]));
}

#[test]
fn agent_recording_recorded_prompt_emits_raw_submission() {
    let body = json!({"format":"mini-swe-agent-recording-1.0",
    "metadata":{"instance_id":"root"},"events":[{"id":1,"type":"model_call",
    "timestamp":1.0,"duration_ns":10,
    "provider_request":{"messages":[{"role":"user","content":"hello"}]},
    "response_message":{"role":"assistant","content":"recorded answer",
        "extra":{"response":{"usage":{"prompt_tokens":1,"completion_tokens":2}}}}
    }]})
    .to_string();
    let rows = run("agent_recording", "recording.json", &body, json!({}));
    assert_shape(&rows, Some(1), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339]));
}

#[test]
fn generated_agent_static_emits_raw_submission() {
    let profile = r#"schema_version = 5
seed = 7
[load]
num_sessions = 1
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 1 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 2 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
[behavior]
tool_probability = 0.0
parallel_tool_probability = 0.0
subagent_probability = 0.0
swarm_probability = 0.0
completion_probability = 1.0
"#;
    let rows = run("generated_agent", "profile.toml", profile, json!({}));
    // Text mode renders the planned message contents with newline separators;
    // its token count is not the sum of the five 8-token source segments.
    assert_shape(&rows, Some(41), 2);
    let repeated = run("generated_agent", "profile.toml", profile, json!({}));
    assert_eq!(
        rows, repeated,
        "raw boundary actions retain UUIDs and exact token ids"
    );
}

#[test]
fn agent_recording_second_request_keeps_the_recorded_history() {
    use aiperf_core::model::exchange::TextTokenizer;
    let messages = [
        json!([{"role":"user","content":"hello"}]),
        json!([{"role":"user","content":"hello"},
            {"role":"assistant","content":"recorded answer"},
            {"role":"user","content":"again"}]),
    ];
    let events: Vec<Value> = messages
        .into_iter()
        .enumerate()
        .map(|(index, messages)| {
            json!({
                "id":index + 1, "type":"model_call", "timestamp":1.0, "duration_ns":10,
                "provider_request":{"messages":messages},
                "response_message":{"role":"assistant","content":"recorded answer",
                    "extra":{"response":{"usage":{"prompt_tokens":1,"completion_tokens":2}}}}
            })
        })
        .collect();
    let body = json!({"format":"mini-swe-agent-recording-1.0",
        "metadata":{"instance_id":"recorded-history"}, "events":events})
    .to_string();
    let rows = run_requests("agent_recording", "recording.json", &body, json!({}), 2);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["prompt_ids"], json!([15339]));
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    // Live client accounting joins the body's extracted texts with one space.
    let expected = tokenizer.encode("hello recorded answer again").unwrap();
    assert_eq!(rows[1]["prompt_ids"], json!(expected));
    assert!(
        !rows[1]["prompt_ids"]
            .as_array()
            .unwrap()
            .contains(&json!(0xfedc_ba98_u32)),
        "recorded full history must not be replaced by simulated reply text or ids"
    );
}

fn refusal(format: &str, body: Value) -> aiperf_workloads::hosted::EmbedError {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("input.json");
    std::fs::write(&path, body.to_string()).unwrap();
    let doc = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":format,"path":path,"sampling":"sequential"},
        "artifacts":{"dir":dir.path().join("forbidden")},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let error = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .err()
    .expect("refuse during public prepare");
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "no artifacts on refusal"
    );
    println!("{format} RAW_REFUSAL {error:?}");
    error
}

#[test]
fn conditional_graph_without_authored_outcome_refuses_live_branch_at_prepare() {
    let error = refusal(
        "conditional_graph",
        json!({"graph":{
        "state":{"choice":{"type":"text"}},
        "nodes":{"route":{"node_type":"llm", "prompt":[{"role":"user","content":"hello"}],"output":"choice"}},
        "edges":[{"source":"START","target":"route"},
            {"source":"route","branches":{"yes":"END","no":"END"}}]},
        "traces":[{"id":"needs-live-decision"}]}),
    );
    assert!(matches!(
        &error,
        aiperf_workloads::hosted::EmbedError::Authoring(_)
    ));
    assert!(format!("{error:?}").contains("live output"), "{error:?}");
}

#[test]
fn agent_recording_tool_schema_reaches_the_hosted_graph_prompt() {
    let tools = json!([{"type":"function","function":{"name":"unused",
        "parameters":{"type":"object","properties":{}}}}]);
    let body = json!({"format":"mini-swe-agent-recording-1.0",
    "metadata":{"instance_id":"tool-schema"}, "events":[{
        "id":1,"type":"model_call","timestamp":1.0,"duration_ns":10,
        "provider_request":{"messages":[{"role":"user","content":"hello"}],
            "tools":tools},
        "response_message":{"role":"assistant","content":"recorded answer"}
    }]})
    .to_string();
    let rows = run("agent_recording", "recording.json", &body, json!({}));
    // Live client accounting reads the Chat body's message text, then its
    // tool texts, joined with one space and encoded once: the host's input
    // length includes the tool schema.
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    let tool_texts =
        aiperf_core::endpoints::extract_payload_texts(&json!({ "tools": tools })).tool_texts;
    assert!(!tool_texts.is_empty());
    let text = std::iter::once("hello".to_owned())
        .chain(tool_texts)
        .collect::<Vec<_>>()
        .join(" ");
    let expected = aiperf_core::model::exchange::TextTokenizer::encode(&tokenizer, &text).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["identity"], "Authored");
    assert_eq!(rows[0]["prompt_ids"], json!(expected));
}

/// A request-only replay call pins its identity
/// (`request-replay:{trace}:{call}`): the live graph worker formats the body
/// under that identity, not the instance its trace runs as, so a template
/// reading it renders the pinned identity in the hosted prompt too.
#[test]
fn hermes_request_replay_body_carries_the_pinned_call_identity() {
    let body = json!({
        "config": "c", "model": "m", "hardware": "h", "engine": "e",
        "harness": "x", "task_id": "pinned", "trial": 1, "tools": [],
        "turns": [{
            "prompt_tokens": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
            "input_messages": [{"role": "user", "content": "hello"}],
            "output_message": {"role": "assistant", "content": "answer"},
            "prefill_s": 0.125, "decode_s": 0.25
        }],
        "totals": {"prompt_tokens_peak": 3, "uncached_prompt_tokens": 3,
            "completion_tokens": 4, "prefill_s": 0.125, "decode_s": 0.25, "total_s": 0.375}
    })
    .to_string();
    let template = r#"{"prompt": "id={{ request_info.conversation_id }} correlation={{ request_info.x_correlation_id }}"}"#;
    let rows = run_requests_with(
        "agent_recording",
        "trace.json",
        &body,
        json!({"graph": {"source_format": "hermes"}}),
        1,
        |doc| {
            doc["benchmark"]["endpoint"] = json!({"type": "template", "url": "http://127.0.0.1:9", "template": {"body": template}});
        },
    );
    assert_eq!(rows.len(), 1);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    let ids: Vec<u32> = serde_json::from_value(rows[0]["prompt_ids"].clone()).unwrap();
    let text = aiperf_core::model::exchange::TextTokenizer::decode(&tokenizer, &ids).unwrap();
    // The pinned form, `request-replay:{trace}:{call}`, in both fields, and
    // never the instance the trace runs as.
    let identity = text
        .strip_prefix("id=")
        .and_then(|rest| rest.split_once(" correlation="))
        .map(|(id, correlation)| {
            assert_eq!(id, correlation, "{text:?}");
            id.to_owned()
        })
        .unwrap_or_else(|| panic!("{text:?}"));
    assert_eq!(identity, "request-replay:x:pinned:trial-1:0", "{text:?}");
    assert_ne!(Some(identity.as_str()), rows[0]["session"].as_str());
}

/// A node's `metadata.model` sits between a typed per-call override and the
/// run default, as the live worker selects it (`graph_execution.rs`): the
/// hosted body formats under it and the submission names it.
#[test]
fn conditional_graph_metadata_model_reaches_the_body_and_submission() {
    let body = json!({"graph":{"state":{"choice":{"type":"text"}}, "nodes":{
        "route":{"node_type":"llm","prompt":[{"role":"user","content":"hello"}],
            "output":"choice","max_tokens":2,"metadata":{"model":"m"}}
    }, "edges":[{"source":"START","target":"route"},{"source":"route","target":"END"}]},
        "traces":[{"id":"chosen"}]})
    .to_string();
    let template = r#"{"prompt": "model={{ model }}"}"#;
    let rows = run_requests_with(
        "conditional_graph",
        "conditional.json",
        &body,
        json!({}),
        1,
        |doc| {
            doc["benchmark"]["endpoint"] = json!({"type": "template", "url": "http://127.0.0.1:9", "template": {"body": template}});
        },
    );
    assert_eq!(rows.len(), 1);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    let expected =
        aiperf_core::model::exchange::TextTokenizer::encode(&tokenizer, "model=m").unwrap();
    assert_eq!(rows[0]["prompt_ids"], json!(expected), "{rows:?}");
    assert_eq!(rows[0]["model"], "m", "{rows:?}");
}

/// A request-only replay under a concurrency ramp marks its ramp and boundary
/// calls excluded (`request_replay_exclusion`): the live worker formats them
/// under the warmup credit phase and keeps them out of profiling results, so
/// the hosted body and results do the same.
#[test]
fn hermes_ramp_exclusion_formats_as_warmup_and_stays_out_of_results() {
    let turn = |content: &str| {
        json!({
            "prompt_tokens": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
            "input_messages": [{"role": "user", "content": content}],
            "output_message": {"role": "assistant", "content": "answer"},
            "prefill_s": 0.125, "decode_s": 0.25
        })
    };
    let body = json!({
        "config": "c", "model": "m", "hardware": "h", "engine": "e",
        "harness": "x", "task_id": "ramp", "trial": 1, "tools": [],
        "turns": [turn("one"), turn("two"), turn("three")],
        "totals": {"prompt_tokens_peak": 3, "uncached_prompt_tokens": 9,
            "completion_tokens": 12, "prefill_s": 0.375, "decode_s": 0.75, "total_s": 1.125}
    })
    .to_string();
    let template = r#"{"prompt": "phase={{ request_info.credit_phase }}"}"#;
    let rows = run_requests_with(
        "agent_recording",
        "trace.json",
        &body,
        json!({"graph": {"source_format": "hermes"}}),
        3,
        |doc| {
            doc["benchmark"]["endpoint"] = json!({"type": "template", "url": "http://127.0.0.1:9", "template": {"body": template}});
            doc["benchmark"]["phases"]["concurrency_ramp"] =
                json!({"duration": 0.5, "strategy": "linear"});
        },
    );
    assert_eq!(rows.len(), 3, "{rows:?}");
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    let decoded: Vec<(String, bool)> = rows
        .iter()
        .map(|row| {
            let ids: Vec<u32> = serde_json::from_value(row["prompt_ids"].clone()).unwrap();
            (
                aiperf_core::model::exchange::TextTokenizer::decode(&tokenizer, &ids).unwrap(),
                row["in_results"].as_bool().unwrap(),
            )
        })
        .collect();
    // Concurrency 1: call 0 is the ramp, call 1 the boundary, call 2 measured.
    let warmup = decoded
        .iter()
        .filter(|(text, in_results)| text.to_lowercase().contains("warmup") && !in_results)
        .count();
    let profiling = decoded
        .iter()
        .filter(|(text, in_results)| text.to_lowercase().contains("profiling") && *in_results)
        .count();
    assert_eq!((warmup, profiling), (2, 1), "{decoded:?}");
}
