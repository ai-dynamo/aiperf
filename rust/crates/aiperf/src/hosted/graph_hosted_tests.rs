// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph workload composition on the passive follower clock.

use crate::hosted::scheduled_tests::zero_delay_host;
use crate::hosted::*;
use serde_json::json;

fn prepare_dag() -> PreparedWorkload {
    let doc = json!({"schemaVersion":"2.0", "benchmark": {
        "model":"mock-model", "endpoint":{"type":"chat", "url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"cl100k_base"},
        "dataset":{"type":"file","format":"dag_jsonl","sampling":"sequential", "records":[
            {"session_id":"root", "turns":[{"messages":[{"role":"user","content":"hello"}],"max_tokens":1}]}
        ]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }}).to_string();
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(&doc),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
    .unwrap()
}

#[test]
fn dag_prepares_as_graph_and_submits_bound_request_on_start() {
    let work = prepare_dag();
    assert_eq!(work.summary().family, WorkloadFamily::Graph);
    let mut host = work
        .participant(HostDisclosure {
            label: "graph fake".into(),
            facts: Default::default(),
        })
        .unwrap();
    let now = SimInstant::from_nanos(700);
    let first = host
        .start(
            now,
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    let first = zero_delay_host(first, &mut host);
    assert_eq!(first.submits.len(), 1);
    assert_eq!(first.submits[0].ready_at, now);
    // The disabled-delay host explicitly handed engine custody over at readiness.
    assert!(first.next_wakeup.is_none_or(|at| at > now));
    assert_eq!(first.submits[0].max_output_tokens, 1);
    assert!(!first.submits[0].prompt.ids.is_empty());
}
