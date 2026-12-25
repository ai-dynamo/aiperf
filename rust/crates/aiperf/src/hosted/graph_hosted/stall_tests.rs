// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A deadlocked branch must fail the hosted run by name under AISim time.
//!
//! The hosted follower has no wall clock to wait on: before the stall detector, a
//! barrier cycle beside a completing branch left the participant with nothing to
//! submit, no wakeup and no way to finish. Engine requests in flight count as
//! pending work until their terminal observation arrives, so the stall is only
//! declared after the runnable branch's terminals have been delivered.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use aiperf_core::model::exchange::TextTokenizer;
use serde_json::json;

fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

/// `ok` and `a` complete; `c` parks on `b`'s completion (its dispatch source `a`
/// dispatched) and `b` parks on `c`'s output channel.
fn barrier_cycle_host(root: &std::path::Path) -> HostedWorkload {
    let source = json!({"graph":{
        "state":{"ook":{"type":"messages"},"oa":{"type":"messages"},
                 "ob":{"type":"messages"},"oc":{"type":"messages"}},
        "nodes":{
            "ok":{"node_type":"llm","prompt":[{"role":"user","content":"alpha"}],"output":"ook","streaming":true,"max_tokens":1},
            "a":{"node_type":"llm","prompt":[{"role":"user","content":"beta"}],"output":"oa","streaming":true,"max_tokens":1},
            "b":{"node_type":"llm","prompt":[{"role":"user","content":"gamma"}],"output":"ob","streaming":true,"max_tokens":1,
                 "inputs":[{"channel":"oc","count":1}]},
            "c":{"node_type":"llm","prompt":[{"role":"user","content":"delta"}],"output":"oc","streaming":true,"max_tokens":1}
        },
        "edges":[
            {"source":"START","target":"ok"},
            {"source":"START","target":"a"},
            {"source":"START","target":"b"},
            {"source":"a","target":"c","delay_after_predecessor_start_us":5.0},
            {"source":"b","target":"c"},
            {"source":"c","target":"END"}
        ]
    },"traces":[{"id":"hosted-stall"}]})
    .to_string();
    let path = root.join("graph.json");
    std::fs::write(&path, source).unwrap();
    let doc = json!({"schemaVersion":"2.0","randomSeed":17,"benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},"server_metrics":{"enabled":false},
        "artifacts":{"dir":root.join("must-not-be-published")},
        "dataset":{"type":"file","path":path,"format":"conditional_graph","sampling":"sequential"},
        "phases":{"type":"concurrency","concurrency":1,"sessions":1}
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
            label: "hosted stall stand-in".into(),
            facts: Default::default(),
        })
        .unwrap()
}

fn node(request: &SubmitRequest) -> &'static str {
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::new(
        aiperf_core::tokenizers::TiktokenEncoding::Cl100kBase,
    );
    for (name, text) in [
        ("ok", "alpha"),
        ("a", "beta"),
        ("b", "gamma"),
        ("c", "delta"),
    ] {
        if request.prompt.ids.as_ref() == tokenizer.encode(text).unwrap() {
            return name;
        }
    }
    panic!("unknown authored prompt: {:?}", request.prompt.ids);
}

fn completed(request: &SubmitRequest, arrival: i64, at: i64) -> [Observation; 2] {
    [
        Observation::Token {
            id: request.id,
            at: instant(at),
            token_id: 91,
        },
        Observation::Terminal {
            id: request.id,
            at: instant(at),
            status: TerminalStatus::Completed,
            echo: TerminalEcho {
                arrival: instant(arrival),
                input_tokens: request.prompt.ids.len() as u32,
            },
            usage: Usage::default(),
            cause: None,
        },
    ]
}

#[test]
fn a_hosted_barrier_cycle_fails_by_name_once_the_runnable_branch_drains() {
    let root = tempfile::tempdir().unwrap();
    let mut host = barrier_cycle_host(root.path());
    let first = host
        .start(
            instant(700),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    let mut submitted: Vec<&str> = first.submits.iter().map(node).collect();
    submitted.sort_unstable();
    assert_eq!(
        submitted,
        ["a", "ok"],
        "only the runnable branch reaches the engine"
    );

    // The requests are in flight: the engine still owes their terminals, so the
    // parked nodes are not yet a stall and the run is not finished.
    assert!(!host.is_finished());
    let facts: Vec<Observation> = first
        .submits
        .iter()
        .flat_map(|request| completed(request, 700, 710))
        .collect();
    let error = match host.step(StepInput {
        now: instant(710),
        observations: &facts,
        halt: None,
    }) {
        Err(error) => error,
        Ok(_) => panic!("once the engine drains the runnable branch the hosted run must fail"),
    };
    let EmbedError::Execution(source) = &error else {
        panic!("expected an execution failure, got {error:?}");
    };
    let message = source.to_string();
    println!("HOSTED_STALL_ERROR {message}");
    assert!(message.contains("stalled"), "{message}");
    assert!(
        message.contains("node \"b\" waiting on channel \"oc\" (written by \"c\")"),
        "{message}"
    );
    assert!(
        message.contains("node \"c\" waiting on completion of \"b\""),
        "{message}"
    );
    assert!(
        !host.is_finished(),
        "a stalled run is never a healthy finish"
    );

    // The failure is published, not a hang and not a partial success.
    let Err(failed) = host.finish(
        LedgerDigestBuilder::new().finish(),
        EngineEvidence {
            format: "hosted-stall".into(),
            body: json!({}),
        },
    ) else {
        panic!("a stalled hosted run must not report Ok");
    };
    let published = root.path().join("published");
    failed.report.write_artifacts(&published).unwrap();
    assert!(!published.join("report.json").exists());
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(published.join("failed-report.json")).unwrap())
            .unwrap();
    assert_eq!(raw["verdict"], "failed");
    assert!(raw["reason"].as_str().unwrap().contains("stalled"), "{raw}");
}
