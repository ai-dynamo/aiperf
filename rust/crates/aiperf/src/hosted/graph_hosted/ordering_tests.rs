// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered public seam actions, not sorted per-request artifact rows.
//! Fixtures are scripted seam expectations, not captured baselines.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use aiperf_core::model::exchange::TextTokenizer;
use serde_json::{Value, json};

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

fn graph(root: &std::path::Path, first_token_edge: bool, cancel: bool) -> HostedWorkload {
    let edge = if first_token_edge {
        json!({"source":"a","target":"b","delay_after_predecessor_first_token_us":0.0})
    } else {
        json!({"source":"START","target":"b"})
    };
    let source = json!({"graph":{
        "state":{"a":{"type":"messages"},"b":{"type":"messages"}},
        "nodes":{
            "a":{"node_type":"llm","prompt":[{"role":"user","content":"alpha"}],"output":"a","streaming":true,"max_tokens":1},
            "b":{"node_type":"llm","prompt":[{"role":"user","content":"beta"}],"output":"b","streaming":true,"max_tokens":1}
        },
        "edges":[{"source":"START","target":"a"},edge,{"source":"a","target":"END"},{"source":"b","target":"END"}]
    },"traces":[{"id":"ordered-trace"}]}).to_string();
    let path = root.join("graph.json");
    std::fs::write(&path, source).unwrap();
    let mut phase = json!({"type":"concurrency","concurrency":1,"sessions":1});
    if cancel {
        phase["cancellation"] = json!({"rate":100.0,"delay":0.000000005});
    }
    let doc = json!({"schemaVersion":"2.0","randomSeed":17,"benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},"server_metrics":{"enabled":false},
        "artifacts":{"dir":root.join("must-not-be-published")},
        "dataset":{"type":"file","path":path,"format":"conditional_graph","sampling":"sequential"},
        "phases":phase
    }})
    .to_string();
    let prepared = prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: Default::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap();
    assert_eq!(prepared.summary().family, WorkloadFamily::Graph);
    prepared
        .participant(HostDisclosure {
            label: "ordered fake engine".into(),
            facts: Default::default(),
        })
        .unwrap()
}

fn node(request: &SubmitRequest) -> &'static str {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    for (name, text) in [("a", "alpha"), ("b", "beta")] {
        if request.prompt.ids.as_ref() == tokenizer.encode(text).unwrap() {
            return name;
        }
    }
    panic!("unknown authored prompt: {:?}", request.prompt.ids);
}
fn terminal(request: &SubmitRequest, arrival: i64, at: i64, status: TerminalStatus) -> Observation {
    Observation::Terminal {
        id: request.id,
        at: instant(at),
        status,
        echo: TerminalEcho {
            arrival: instant(arrival),
            input_tokens: request.prompt.ids.len() as u32,
        },
        usage: Usage::default(),
        cause: None,
    }
}
fn finish(host: HostedWorkload, ledger: LedgerDigestBuilder) -> WorkloadReport {
    assert!(
        host.is_finished(),
        "the graph must await and then drain its engine terminals"
    );
    host.finish(
        ledger.finish(),
        EngineEvidence {
            format: "ordered-script".into(),
            body: json!({}),
        },
    )
    .unwrap_or_else(|failure| panic!("{:?}", failure.cause))
}

#[test]
fn token_unblocks_a_graph_successor_in_the_same_instants_next_batch() {
    let root = tempfile::tempdir().unwrap();
    let mut host = graph(root.path(), true, false);
    let first = host
        .start(
            instant(700),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 1);
    let a = &first.submits[0];
    assert_eq!(node(a), "a");
    let token = Observation::Token {
        id: a.id,
        at: instant(705),
        token_id: 91,
    };
    let next = host
        .step(StepInput {
            now: instant(705),
            observations: &[token],
            halt: None,
        })
        .unwrap();
    let next = zero_delay_host(next, &mut host);
    assert!(next.cancels.is_empty());
    assert_eq!(
        next.submits.len(),
        1,
        "first-token gating must not await the predecessor terminal at 710ns"
    );
    let b = &next.submits[0];
    assert_eq!(node(b), "b");
    assert!(next.next_wakeup.is_none_or(|at| at > instant(705)));
    let facts = [
        Observation::Token {
            id: b.id,
            at: instant(706),
            token_id: 92,
        },
        terminal(b, 705, 706, TerminalStatus::Completed),
    ];
    let after_b = host
        .step(StepInput {
            now: instant(706),
            observations: &facts,
            halt: None,
        })
        .unwrap();
    let after_b = zero_delay_host(after_b, &mut host);
    assert!(after_b.submits.is_empty());
    assert!(
        !host.is_finished(),
        "the predecessor still owes its engine terminal"
    );
    host.step(StepInput {
        now: instant(710),
        observations: &[terminal(a, 700, 710, TerminalStatus::Completed)],
        halt: None,
    })
    .unwrap();
    let mut ledger = LedgerDigestBuilder::new();
    ledger
        .record(b.id, TerminalStatus::Completed, instant(706), 1)
        .unwrap();
    ledger
        .record(a.id, TerminalStatus::Completed, instant(710), 1)
        .unwrap();
    let report = finish(host, ledger);
    assert_eq!(report.ledger().by_status, [2, 0, 0, 0]);
    println!(
        "TOKEN_REACTIVE {}",
        json!({"first_submit_ns":700,"token_ns":705,"successor_submit_ns":705,"predecessor_terminal_ns":710})
    );
}

#[test]
fn tied_cancellation_actions_preserve_emission_order_and_await_terminals() {
    let root = tempfile::tempdir().unwrap();
    let mut host = graph(root.path(), false, true);
    let first = host
        .start(
            instant(700),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 2);
    assert_eq!(
        first.submits.iter().map(node).collect::<Vec<_>>(),
        ["a", "b"]
    );
    let mut events: Vec<Value> = first
        .submits
        .iter()
        .map(|r| json!({"kind":"submit","node":node(r),"at_ns":700}))
        .collect();
    assert_eq!(first.next_wakeup, Some(instant(705)));
    // The fake engine has physical completions due at this same instant.
    // The host polls workload actions first, before applying those effects.
    let actions = host
        .step(StepInput {
            now: instant(705),
            observations: &[],
            halt: None,
        })
        .unwrap();
    let actions = zero_delay_host(actions, &mut host);
    assert_eq!(
        actions.cancels,
        first.submits.iter().map(|r| r.id).collect::<Vec<_>>()
    );
    assert!(actions.submits.is_empty());
    assert!(
        !host.is_finished(),
        "Cancel is an intent, not a synchronous terminal result"
    );
    for id in actions.cancels {
        let request = first.submits.iter().find(|r| r.id == id).unwrap();
        events.push(json!({"kind":"cancel","node":node(request),"at_ns":705}));
    }
    // Deliberately deliver terminals in reverse order. Neither this capture
    // nor its expectation sorts by id, arrival, or node name.
    let facts: Vec<_> = first
        .submits
        .iter()
        .rev()
        .map(|r| {
            events.push(json!({"kind":"terminal","node":node(r),"at_ns":705}));
            terminal(r, 700, 705, TerminalStatus::Canceled)
        })
        .collect();
    host.step(StepInput {
        now: instant(705),
        observations: &facts,
        halt: None,
    })
    .unwrap();
    let mut ledger = LedgerDigestBuilder::new();
    for request in &first.submits {
        ledger
            .record(request.id, TerminalStatus::Canceled, instant(705), 0)
            .unwrap();
    }
    let report = finish(host, ledger);
    assert_eq!(report.ledger().by_status, [0, 0, 2, 0]);
    let capture = json!({"schema":"graph-seam-events-v1","expectation":"scripted seam expectation","events":events});
    let expected: Value = serde_json::from_str(include_str!("fixtures/tied_cancel.json")).unwrap();
    assert_eq!(capture, expected);
    println!("ORDER_CAPTURE {}", serde_json::to_string(&capture).unwrap());
}
