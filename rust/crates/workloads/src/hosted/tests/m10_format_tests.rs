// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw hosted-format fixtures through public preparation and the canonical lowered plan.

use super::scripted_engine::zero_delay_host;
use crate::hosted::plan::HostedDataset;
use crate::hosted::*;
use aiperf_core::model::graph::model::ExecutableGraphNode;
use serde_json::{Value, json};
use std::path::Path;

fn document(format: &str, path: &Path) -> String {
    json!({"schemaVersion":"2.0", "benchmark": {
        "model":"served", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file", "format":format, "path":path, "sampling":"sequential"},
        "phases":{"type":"concurrency", "concurrency":1, "requests":2}
    }})
    .to_string()
}

fn prepare_fixture(format: &str, name: &str) -> PreparedWorkload {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/hosted/fixtures/m10")
        .join(name);
    let text = document(format, &path);
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &Default::default(),
    )
    .unwrap_or_else(|error| panic!("{format} must compose through public prepare: {error:#?}"))
}

fn lowered_nodes(work: &PreparedWorkload) -> (Vec<Value>, Vec<Value>) {
    // Inspect the canonical lowerer used by prepare, not a projection of the
    // source JSON. Its graph is the executable ordering authority.
    let corpus =
        crate::hosted::corpus::lower(&work.resolved_run().run, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &corpus.plan.dataset else {
        panic!("dependency-bearing formats require a graph plan");
    };
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    for program in &input.input.programs {
        for (id, node) in program.profiling.graph.nodes.iter() {
            let ExecutableGraphNode::Llm(node) = node else {
                panic!("request-only fixture")
            };
            nodes.push(json!({"id":id, "session":node.metadata["session_id"],
                "input":node.metadata["input_tokens"], "output":node.max_tokens}));
        }
        for edge in &program.profiling.graph.edges {
            if edge.source != "START" {
                edges.push(json!({"from":edge.source, "to":edge.target,
                    "delay_us":edge.delay_after_predecessor_us}));
            }
        }
    }
    (nodes, edges)
}

fn completed(request: &SubmitRequest, arrival: i64, at: i64) -> [Observation; 2] {
    [
        Observation::Token {
            id: request.id,
            at: SimInstant::from_nanos(at),
            token_id: 91,
        },
        Observation::Terminal {
            id: request.id,
            at: SimInstant::from_nanos(at),
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: SimInstant::from_nanos(arrival),
                input_tokens: request.prompt.ids.len() as u32,
            },
            usage: Usage::default(),
            cause: None,
        },
    ]
}

fn drive_fixture(format: &str, name: &str, second_input: usize) {
    let work = prepare_fixture(format, name);
    let mut host = work
        .participant(HostDisclosure {
            label: "M10 scripted engine".into(),
            facts: Default::default(),
        })
        .unwrap();
    let first = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 1);
    let parent = &first.submits[0];
    assert_eq!(parent.prompt.ids.len(), 4);
    assert_eq!(parent.max_output_tokens, 1);
    assert_eq!(
        parent.prompt.provenance.identity,
        PromptIdentity::LengthOnly
    );
    let after_parent = host
        .step(StepInput {
            now: SimInstant::from_nanos(10),
            observations: &completed(parent, 0, 10),
            halt: None,
        })
        .unwrap();
    let after_parent = zero_delay_host(after_parent, &mut host);
    assert!(
        after_parent.submits.is_empty(),
        "completion alone must not erase tool wait"
    );
    assert_eq!(
        after_parent.next_wakeup,
        Some(SimInstant::from_nanos(3_000_010))
    );
    let early = host
        .step(StepInput {
            now: SimInstant::from_nanos(3_000_009),
            observations: &[],
            halt: None,
        })
        .unwrap();
    let early = zero_delay_host(early, &mut host);
    assert!(early.submits.is_empty());
    let ready = host
        .step(StepInput {
            now: SimInstant::from_nanos(3_000_010),
            observations: &[],
            halt: None,
        })
        .unwrap();
    let ready = zero_delay_host(ready, &mut host);
    assert_eq!(ready.submits.len(), 1);
    let child = &ready.submits[0];
    assert_eq!(child.prompt.ids.len(), second_input);
    assert_eq!(child.max_output_tokens, 1);
    assert_eq!(child.prompt.provenance.identity, PromptIdentity::LengthOnly);
    if format == "applied_compute_agentic" {
        assert_eq!(
            &child.prompt.ids[..4],
            &*parent.prompt.ids,
            "cumulative hash expansion must preserve the original partial-block prefix"
        );
    }
    host.step(StepInput {
        now: SimInstant::from_nanos(3_000_020),
        observations: &completed(child, 3_000_010, 3_000_020),
        halt: None,
    })
    .unwrap();
    assert!(host.is_finished());
    let mut ledger = LedgerDigestBuilder::new();
    ledger
        .record(
            parent.id,
            TerminalStatus::Completed,
            SimInstant::from_nanos(10),
            1,
        )
        .unwrap();
    ledger
        .record(
            child.id,
            TerminalStatus::Completed,
            SimInstant::from_nanos(3_000_020),
            1,
        )
        .unwrap();
    let report = host
        .finish(
            ledger.finish(),
            EngineEvidence {
                format: "m10-scripted".into(),
                body: json!({}),
            },
        )
        .unwrap_or_else(|error| panic!("{:?}", error.cause));
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    let raw = report.to_json();
    assert_eq!(raw["stamp"]["prompt_identity"]["authored_tokens"], 0);
    assert_eq!(
        raw["stamp"]["prompt_identity"]["length_only_tokens"],
        4 + second_input
    );
    println!("M10_DRIVE {format} {raw}");
}

#[test]
fn agentic_mooncake_public_drive_waits_after_completion() {
    drive_fixture("agentic_mooncake", "agentic-mooncake.jsonl", 4);
}

#[test]
fn applied_compute_public_drive_preserves_cumulative_prefix_and_wait() {
    drive_fixture("applied_compute_agentic", "applied-compute.jsonl", 7);
}

#[test]
fn ordinary_text_graph_submission_keeps_existing_tokenizer_bytes() {
    use aiperf_core::model::exchange::TextTokenizer;
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"served", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":"dag_jsonl","sampling":"sequential","records":[
            {"session_id":"s","turns":[{"messages":[{"role":"user","content":"alpha β unchanged"}],"max_tokens":1}]}
        ]}, "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }}).to_string();
    let work = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: Default::default(),
        },
        &Default::default(),
    )
    .unwrap();
    let expected = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    )
    .encode("alpha β unchanged")
    .unwrap();
    assert_eq!(
        work.summary().prompt_identity.authored_tokens,
        expected.len() as u64
    );
    assert_eq!(work.summary().prompt_identity.length_only_tokens, 0);
    let mut host = work
        .participant(HostDisclosure {
            label: "M10 text regression".into(),
            facts: Default::default(),
        })
        .unwrap();
    let first = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 1);
    assert_eq!(&*first.submits[0].prompt.ids, expected);
    assert_eq!(
        first.submits[0].prompt.provenance.identity,
        PromptIdentity::Authored
    );
}

#[test]
fn token_native_graph_refuses_chat_template() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/hosted/fixtures/m10/agentic-mooncake.jsonl");
    let mut doc: Value = serde_json::from_str(&document("agentic_mooncake", &path)).unwrap();
    doc["benchmark"]["tokenizer"]["applyChatTemplate"] = json!(true);
    let text = doc.to_string();
    let result = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &Default::default(),
    );
    let error = match result {
        Err(error) => error,
        Ok(_) => panic!("token-native template must refuse"),
    };
    assert!(
        error
            .to_string()
            .contains("chat template cannot render token-native graph prompts"),
        "{error:?}"
    );
}

fn prepare_inline_mooncake(rows: Value, requests: usize) -> Result<PreparedWorkload, EmbedError> {
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"served", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"agentic_mooncake","sampling":"sequential","records":rows},
        "phases":{"type":"concurrency","concurrency":1,"requests":requests}
    }}).to_string();
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: Default::default(),
        },
        &Default::default(),
    )
}

fn mooncake_row(id: &str, parents: &[&str]) -> Value {
    json!({"request_id":id,"session_id":id,"input_length":4,"output_length":1,"hash_ids":[42],"timestamp":0,"wait_for":parents,"tool_wait_ms":3})
}

#[test]
fn wait_for_join_waits_for_every_completion_plus_its_delay() {
    let work = prepare_inline_mooncake(
        json!([
            mooncake_row("a", &[]),
            mooncake_row("b", &[]),
            mooncake_row("join", &["a", "b"])
        ]),
        3,
    )
    .unwrap();
    let mut host = work
        .participant(HostDisclosure {
            label: "M10 join".into(),
            facts: Default::default(),
        })
        .unwrap();
    let first = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 2);
    let a = &first.submits[0];
    let b = &first.submits[1];
    let after_a = host
        .step(StepInput {
            now: SimInstant::from_nanos(10_000),
            observations: &completed(a, 0, 10_000),
            halt: None,
        })
        .unwrap();
    let after_a = zero_delay_host(after_a, &mut host);
    assert!(after_a.submits.is_empty());
    let after_b = host
        .step(StepInput {
            now: SimInstant::from_nanos(20_000),
            observations: &completed(b, 0, 20_000),
            halt: None,
        })
        .unwrap();
    let after_b = zero_delay_host(after_b, &mut host);
    assert!(after_b.submits.is_empty());
    let early = host
        .step(StepInput {
            now: SimInstant::from_nanos(3_019_000),
            observations: &[],
            halt: None,
        })
        .unwrap();
    let early = zero_delay_host(early, &mut host);
    assert!(early.submits.is_empty());
    let ready = host
        .step(StepInput {
            now: SimInstant::from_nanos(3_020_000),
            observations: &[],
            halt: None,
        })
        .unwrap();
    let ready = zero_delay_host(ready, &mut host);
    assert_eq!(ready.submits.len(), 1);
}

#[test]
fn public_prepare_rejects_unknown_duplicate_self_and_cyclic_dependencies() {
    for rows in [
        json!([mooncake_row("a", &["missing"])]),
        json!([mooncake_row("a", &[]), mooncake_row("a", &[])]),
        json!([mooncake_row("a", &["a"])]),
        json!([mooncake_row("a", &["b"]), mooncake_row("b", &["a"])]),
        json!([mooncake_row("a", &[]), mooncake_row("b", &["a", "a"])]),
        json!([mooncake_row("START", &[])]),
        json!([mooncake_row("END", &[])]),
    ] {
        assert!(prepare_inline_mooncake(rows, 2).is_err());
    }
}

#[test]
fn agentic_mooncake_fixture_survives_public_prepare_and_lowering() {
    let work = prepare_fixture("agentic_mooncake", "agentic-mooncake.jsonl");
    assert_eq!(work.summary().requests, Some(2));
    assert_eq!(work.summary().prompt_tokens, 8);
    assert_eq!(work.summary().requested_output_tokens, 2);
    assert_eq!(work.summary().prompt_identity.authored_tokens, 0);
    assert_eq!(
        work.summary().prompt_identity.length_only_tokens,
        work.summary().prompt_tokens
    );
    let (nodes, edges) = lowered_nodes(&work);
    assert_eq!(
        json!(nodes),
        json!([
            {"id":"child", "session":"child-session", "input":4, "output":1},
            {"id":"parent", "session":"parent-session", "input":4, "output":1}
        ])
    );
    assert_eq!(
        json!(edges),
        json!([{"from":"parent", "to":"child", "delay_us":3000.0}])
    );
}

#[test]
fn generated_agent_token_ids_reach_host_unchanged_with_length_only_provenance() {
    // Use a real local tokenizer and its four metadata files, without depending
    // on a prefetch step, the machine's model cache, or network access.
    let tokenizer = tempfile::tempdir().unwrap();
    let mut vocab = (0..1100)
        .map(|id| (format!("t{id}"), json!(id)))
        .collect::<serde_json::Map<_, _>>();
    vocab.insert("<unk>".into(), json!(1100));
    std::fs::write(
        tokenizer.path().join("tokenizer.json"),
        json!({
            "version":"1.0", "truncation":null, "padding":null,
            "added_tokens":[{"id":1100,"content":"<unk>","single_word":false,
                "lstrip":false,"rstrip":false,"normalized":false,"special":true}],
            "normalizer":null, "pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null, "decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"<unk>"}
        })
        .to_string(),
    )
    .unwrap();
    for name in [
        "generation_config.json",
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ] {
        std::fs::write(tokenizer.path().join(name), "{}").unwrap();
    }
    let environment = HostEnvironment {
        offline: true,
        ..Default::default()
    };
    let profile =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/hosted/fixtures/m10/token-profile.toml");
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"served", "endpoint":{"type":"sglang_generate", "url":"http://127.0.0.1:9", "streaming":true},
        "tokenizer":{"name":tokenizer.path()},
        "dataset":{"type":"file","format":"generated_agent","sampling":"sequential","path":profile},
        "phases":{"type":"source_paced","concurrency":1,"sessions":1}
    }})
    .to_string();
    let work = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: Default::default(),
        },
        &environment,
    )
    .unwrap();
    assert_eq!(work.summary().prompt_identity.authored_tokens, 0);
    assert!(work.summary().prompt_identity.length_only_tokens > 0);
    let corpus = crate::hosted::corpus::lower(&work.resolved_run().run, &environment).unwrap();
    let HostedDataset::Graph(input) = &corpus.plan.dataset else {
        panic!("graph")
    };
    let node = input.input.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .next()
        .unwrap()
        .as_llm()
        .unwrap();
    let key = aiperf_core::model::graph::model::TOKEN_IDS_HANDLE_METADATA_KEY;
    let handle = aiperf_core::model::exchange::endpoint::Handle::from_raw(
        node.metadata[key].as_u64().unwrap(),
    );
    let expected = input
        .input
        .segments
        .required_token_ids(handle)
        .unwrap()
        .to_vec();
    let mut host = work
        .participant(HostDisclosure {
            label: "M10 generated tokens".into(),
            facts: Default::default(),
        })
        .unwrap();
    let first = host
        .start(
            SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 1);
    assert_eq!(&*first.submits[0].prompt.ids, expected);
    assert_eq!(
        first.submits[0].prompt.provenance.identity,
        PromptIdentity::LengthOnly
    );
}

#[test]
fn token_native_graph_refuses_system_prompt_transform_with_typed_reason() {
    let work = prepare_fixture("agentic_mooncake", "agentic-mooncake.jsonl");
    let mut corpus =
        crate::hosted::corpus::lower(&work.resolved_run().run, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &mut corpus.plan.dataset else {
        panic!("graph")
    };
    input.system_prompt = Some("would change authored geometry".into());
    let error = crate::hosted::corpus::tokenize(
        &corpus,
        &work.resolved_run().run,
        &mut work.summary().clone(),
    )
    .err()
    .expect("must refuse prefix mutation");
    assert!(
        matches!(error, EmbedError::Unsupported { what, .. } if what.contains("system prompt"))
    );
}

#[test]
fn hosted_graph_accounting_refuses_a_missing_token_provenance_marker() {
    let work = prepare_fixture("agentic_mooncake", "agentic-mooncake.jsonl");
    let mut corpus =
        crate::hosted::corpus::lower(&work.resolved_run().run, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &mut corpus.plan.dataset else {
        panic!("graph")
    };
    let bundle = std::sync::Arc::get_mut(&mut input.input).unwrap();
    let graph = &mut bundle.programs[0].profiling.graph;
    for node in std::sync::Arc::make_mut(&mut graph.nodes).values_mut() {
        if let ExecutableGraphNode::Llm(node) = node {
            node.metadata
                .remove(aiperf_core::model::graph::model::TOKEN_IDS_PROVENANCE_METADATA_KEY);
        }
    }
    let error = crate::hosted::corpus::tokenize(
        &corpus,
        &work.resolved_run().run,
        &mut work.summary().clone(),
    )
    .err()
    .expect("marker is mandatory at hosted accounting");
    assert!(
        format!("{error:?}").contains("token_ids_provenance"),
        "{error:?}"
    );
}

#[test]
fn authored_agentic_system_prefix_is_refused_by_its_control_name() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/hosted/fixtures/m10/agentic-mooncake.jsonl");
    let mut doc: Value = serde_json::from_str(&document("agentic_mooncake", &path)).unwrap();
    doc["benchmark"]["dataset"]["systemPrompt"] = json!("would change exact geometry");
    let text = doc.to_string();
    let error = match prepare(
        AuthoredRun {
            config: ConfigSource::Text(&text),
            overrides: Default::default(),
        },
        &Default::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("unsupported prefix must refuse"),
    };
    assert!(matches!(error, EmbedError::Unsupported { why, .. } if why.contains("system_prompt")));
}

#[test]
fn virtual_root_arrivals_are_zero_or_explicitly_refused_without_rebasing() {
    assert!(prepare_inline_mooncake(json!([mooncake_row("root", &[])]), 1).is_ok());
    for offset in [100.0, 1_700_000_000_000.0] {
        let mut root = mooncake_row("root", &[]);
        root["timestamp"] = json!(offset);
        let error = match prepare_inline_mooncake(json!([root]), 1) {
            Err(error) => error,
            Ok(_) => panic!("nonzero virtual arrival must not be shifted to zero"),
        };
        match error {
            EmbedError::Unsupported { what, why } => {
                assert!(what.contains("agentic dataset"));
                assert!(why.contains("virtual run origin 0"));
            }
            other => panic!("expected typed unsupported root arrival, got {other:?}"),
        }
    }
    let mut dependent = mooncake_row("child", &["root"]);
    dependent["timestamp"] = json!(100.0);
    assert!(
        prepare_inline_mooncake(json!([mooncake_row("root", &[]), dependent]), 2).is_ok(),
        "dependent timestamps never replace completion gating"
    );
}

#[test]
fn component_limits_keep_dependencies_whole_and_hash_prefixes_stable() {
    let work = prepare_inline_mooncake(
        json!([
            mooncake_row("a", &[]),
            mooncake_row("b", &["a"]),
            mooncake_row("z", &[])
        ]),
        3,
    )
    .unwrap();
    let run = &work.resolved_run().run;
    let corpus = crate::hosted::corpus::lower(run, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &corpus.plan.dataset else {
        panic!("graph")
    };
    assert_eq!(input.input.programs.len(), 2);
    let ids = |program: usize| {
        let node = input.input.programs[program]
            .profiling
            .graph
            .nodes
            .values()
            .next()
            .unwrap()
            .as_llm()
            .unwrap();
        let handle = aiperf_core::model::exchange::endpoint::Handle::from_raw(
            node.metadata[aiperf_core::model::graph::model::TOKEN_IDS_HANDLE_METADATA_KEY]
                .as_u64()
                .unwrap(),
        );
        input
            .input
            .segments
            .required_token_ids(handle)
            .unwrap()
            .to_vec()
    };
    assert_eq!(
        ids(0),
        ids(1),
        "equal hash IDs under one source/seed retain equal token prefixes"
    );
    let mut capped = run.clone();
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut capped.cfg.datasets.as_mut().unwrap()[0]
    else {
        panic!("file")
    };
    file.entries = Some(1);
    let corpus = crate::hosted::corpus::lower(&capped, &Default::default()).unwrap();
    let HostedDataset::Graph(input) = &corpus.plan.dataset else {
        panic!("graph")
    };
    assert_eq!(input.input.programs.len(), 1);
    assert_eq!(input.input.programs[0].profiling.graph.nodes.len(), 2);
    assert!(
        input.input.programs[0]
            .profiling
            .graph
            .edges
            .iter()
            .any(|edge| edge.source == "a" && edge.target == "b")
    );
}

#[test]
fn applied_compute_fixture_survives_public_prepare_and_lowering() {
    let work = prepare_fixture("applied_compute_agentic", "applied-compute.jsonl");
    assert_eq!(work.summary().requests, Some(2));
    assert_eq!(work.summary().prompt_tokens, 11);
    assert_eq!(work.summary().requested_output_tokens, 2);
    assert_eq!(work.summary().prompt_identity.authored_tokens, 0);
    assert_eq!(
        work.summary().prompt_identity.length_only_tokens,
        work.summary().prompt_tokens
    );
    let (nodes, edges) = lowered_nodes(&work);
    assert_eq!(
        json!(nodes),
        json!([
            {"id":"applied_compute_agentic_session_1:turn:0", "session":"applied_compute_agentic_session_1", "input":4, "output":1},
            {"id":"applied_compute_agentic_session_1:turn:1", "session":"applied_compute_agentic_session_1", "input":7, "output":1}
        ])
    );
    assert_eq!(
        json!(edges),
        json!([{
            "from":"applied_compute_agentic_session_1:turn:0",
            "to":"applied_compute_agentic_session_1:turn:1", "delay_us":3000.0
        }])
    );
}
