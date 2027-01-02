// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

// End-to-end coverage of the authored `conditional_graph` format through the
// real `aiperf` binary: model-independent branch resolution, taken-subgraph
// pruning, and recorded replay nodes folded into channel state. Three pinned
// traces exercise the three branch combinations of a shopping-assistant diamond.

use std::collections::HashMap;

use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/conditional_shopping.yaml"
);

/// The distinct uppercase keyword each LLM node stamps into its system prompt.
const NODE_KEYWORDS: &[(&str, &str)] = &[
    ("route", "ROUTE"),
    ("plan", "PLAN"),
    ("brandmap", "BRANDMAP"),
    ("summarize", "SUMMARIZE"),
    ("safety", "SAFETY"),
    ("redirect", "REDIRECT"),
];

/// Join every message's text content in a record's dispatched payload.
fn payload_text(record: &Value) -> String {
    record["payload"]["messages"]
        .as_array()
        .map(|messages| {
            messages
                .iter()
                .map(|message| match message.get("content") {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Array(parts)) => parts
                        .iter()
                        .filter_map(|part| {
                            part.get("text")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                                .or_else(|| part.as_str().map(str::to_string))
                        })
                        .collect::<Vec<_>>()
                        .join(" "),
                    _ => String::new(),
                })
                .collect::<Vec<_>>()
                .join(" || ")
        })
        .unwrap_or_default()
}

/// Which authored node dispatched this record, by its system-prompt keyword.
fn classify_node(record: &Value) -> String {
    let text = payload_text(record);
    let matched: Vec<&str> = NODE_KEYWORDS
        .iter()
        .filter(|(_, keyword)| text.contains(keyword))
        .map(|(node, _)| *node)
        .collect();
    assert_eq!(
        matched.len(),
        1,
        "record must map to exactly one node; matched {matched:?} in payload {text:?}"
    );
    matched[0].to_string()
}

fn timestamp_ns(record: &Value, field: &str) -> i64 {
    record["metadata"][field]
        .as_i64()
        .unwrap_or_else(|| panic!("record missing integer metadata.{field}: {record:?}"))
}

#[tokio::test]
async fn conditional_graph_resolves_branches_and_folds_replay_end_to_end() {
    assert!(
        std::path::Path::new(FIXTURE).exists(),
        "fixture missing: {FIXTURE}"
    );

    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type conditional_graph --num-conversations 3 --concurrency 1 \
             --workers-max 2 --export-level raw --ui simple",
            harness.mock.url
        ),
        300,
    );
    assert!(result.success(), "run failed: {}", result.stderr);

    let raw = result.artifacts.raw_records();

    // Count dispatches per node across all three traces.
    let mut counts: HashMap<String, usize> = HashMap::new();
    for record in &raw {
        *counts.entry(classify_node(record)).or_default() += 1;
    }

    // shopping fires {route, plan, brandmap, summarize, safety}; non_shopping
    // fires {route, safety}; unsafe fires {route, plan, brandmap, summarize,
    // redirect, safety}. Summed: route x3, safety x3, plan x2, brandmap x2,
    // summarize x2, redirect x1 = 13 dispatches.
    let expected: HashMap<String, usize> = [
        ("route", 3),
        ("safety", 3),
        ("plan", 2),
        ("brandmap", 2),
        ("summarize", 2),
        ("redirect", 1),
    ]
    .into_iter()
    .map(|(node, count)| (node.to_string(), count))
    .collect();
    assert_eq!(counts, expected, "per-node dispatch counts");

    assert_eq!(raw.len(), 13, "total dispatched requests");

    // Concurrency one keeps the two shopping traces sequential. Within each,
    // replay folding must retain tool_exec's 80 ms and preprocess's 5 ms as
    // completion-anchored gaps between the surrounding dispatched requests.
    let mut by_node: HashMap<String, Vec<&Value>> = HashMap::new();
    for record in &raw {
        by_node
            .entry(classify_node(record))
            .or_default()
            .push(record);
    }
    for records in by_node.values_mut() {
        records.sort_by_key(|record| timestamp_ns(record, "request_start_monotonic_ns"));
    }
    assert_eq!(by_node["plan"].len(), 2, "timed tool predecessors");
    assert_eq!(by_node["brandmap"].len(), 2, "timed tool successors");
    assert_eq!(by_node["summarize"].len(), 2, "timed preprocess successors");
    let tool_gaps = by_node["plan"]
        .iter()
        .zip(&by_node["brandmap"])
        .map(|(plan, brandmap)| {
            timestamp_ns(brandmap, "request_start_monotonic_ns")
                - timestamp_ns(plan, "request_end_monotonic_ns")
        })
        .collect::<Vec<_>>();
    let preprocess_gaps = by_node["brandmap"]
        .iter()
        .zip(&by_node["summarize"])
        .map(|(brandmap, summarize)| {
            timestamp_ns(summarize, "request_start_monotonic_ns")
                - timestamp_ns(brandmap, "request_end_monotonic_ns")
        })
        .collect::<Vec<_>>();
    for &folded_gap_ns in &tool_gaps {
        assert!(
            (80_000_000..1_000_000_000).contains(&folded_gap_ns),
            "tool_exec's folded delay was {folded_gap_ns} ns, expected [80 ms, 1 s)"
        );
    }
    for &folded_gap_ns in &preprocess_gaps {
        assert!(
            (5_000_000..1_000_000_000).contains(&folded_gap_ns),
            "preprocess's folded delay was {folded_gap_ns} ns, expected [5 ms, 1 s)"
        );
    }
    for (&tool_gap_ns, &preprocess_gap_ns) in tool_gaps.iter().zip(&preprocess_gaps) {
        let authored_delta_ns = tool_gap_ns - preprocess_gap_ns;
        assert!(
            (50_000_000..200_000_000).contains(&authored_delta_ns),
            "folded 80 ms and 5 ms delays differed by {authored_delta_ns} ns; an absent fold would remove the authored 75 ms separation"
        );
    }

    // The replay nodes never dispatch: no record carries a tool_exec/preprocess
    // marker, and every record is a well-formed chat request with a model.
    for record in &raw {
        assert_record_succeeded(record);
        assert!(
            record["payload"]["messages"].is_array(),
            "every dispatched record must carry a chat message array"
        );
    }
}

fn trace_owned_projection(raw: &[Value]) -> Vec<(String, String, String)> {
    let mut conversations: HashMap<&str, Vec<&Value>> = HashMap::new();
    for record in raw {
        let conversation = record["metadata"]["conversation_id"].as_str().unwrap();
        conversations.entry(conversation).or_default().push(record);
    }
    assert_eq!(
        conversations.len(),
        3,
        "three distinct authored conversations"
    );
    let mut labels = std::collections::BTreeSet::new();
    let mut projection = Vec::new();
    for records in conversations.values() {
        let routes: Vec<_> = records
            .iter()
            .filter(|record| classify_node(record) == "route")
            .collect();
        assert_eq!(routes.len(), 1, "one route request per conversation");
        let route = payload_text(routes[0]);
        let (label, mut expected) = if route.contains("find me cheaper alternatives") {
            (
                "shopping",
                vec!["route", "plan", "brandmap", "summarize", "safety"],
            )
        } else if route.contains("what is the weather") {
            ("non-shopping", vec!["route", "safety"])
        } else if route.contains("do something unsafe") {
            (
                "unsafe",
                vec![
                    "route",
                    "plan",
                    "brandmap",
                    "summarize",
                    "redirect",
                    "safety",
                ],
            )
        } else {
            panic!("unknown authored route prompt: {route}");
        };
        assert!(labels.insert(label), "duplicate authored trace");
        let mut actual: Vec<_> = records.iter().map(|record| classify_node(record)).collect();
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected, "taken nodes for {label}");
        for record in records {
            projection.push((
                label.to_owned(),
                classify_node(record),
                payload_text(record),
            ));
        }
    }
    projection.sort();
    projection
}

/// Forced same-host HTTP exercises the actual controller-to-worker source
/// transfer, not a shared-path shortcut or a multi-host deployment claim.
#[tokio::test]
async fn conditional_graph_http_shipping_preserves_taken_branches() {
    let expected: HashMap<String, usize> = [
        ("route", 3),
        ("safety", 3),
        ("plan", 2),
        ("brandmap", 2),
        ("summarize", 2),
        ("redirect", 1),
    ]
    .into_iter()
    .map(|(node, count)| (node.to_owned(), count))
    .collect();
    let mut baseline_projection = None;
    for groups in [1, 3] {
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            request_capture_capacity: 128,
            ..Default::default()
        })
        .await;
        let result = harness.run_env(
            &format!(
                "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
                 --custom-dataset-type conditional_graph --num-conversations 3 --concurrency 3 \
                 --worker-groups {groups} --workers-max {} --random-seed 7 --export-level raw --ui simple",
                harness.mock.url,
                2 * groups
            ),
            &[
                ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
                ("AIPERF_LOG", "warn,aiperf=info,aiperf_distributed_artifact=debug"),
            ],
        );
        assert!(result.success(), "groups={groups}: {}", result.output());
        let log = std::fs::read_to_string(
            result
                .artifacts
                .find_file("**/aiperf.log")
                .expect("current run log"),
        )
        .expect("read current run log");
        let transfers: Vec<_> = log
            .lines()
            .filter(|line| line.contains("served dataset source over TLS/authenticated transfer"))
            .collect();
        assert_eq!(transfers.len(), if groups == 1 { 0 } else { groups });
        for transfer in transfers {
            assert!(
                transfer.contains("content_encoding=\"zstd\"")
                    || transfer.contains("content_encoding=zstd"),
                "{transfer}"
            );
        }
        let raw = result.artifacts.raw_records();
        let records = result.artifacts.jsonl();
        assert_eq!(raw.len(), 13);
        assert_eq!(records.len(), 13);
        let captures = harness.mock.state.request_captures();
        let posts: Vec<_> = captures
            .iter()
            .filter(|capture| capture.method == "POST")
            .collect();
        assert_eq!(posts.len(), 13, "actual provider population");
        let mut ids = std::collections::BTreeSet::new();
        for record in &records {
            assert_record_succeeded(record);
            assert_eq!(record["metadata"]["was_cancelled"], false);
            let id = record["metadata"]["x_request_id"].as_str().unwrap();
            assert!(ids.insert(id.to_owned()), "duplicate request UUID");
            let received: Vec<_> = posts
                .iter()
                .filter(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
                .collect();
            assert_eq!(received.len(), 1, "unique provider/record UUID join");
            assert_eq!(received[0].route, "/v1/chat/completions");
        }
        let mut counts = HashMap::new();
        let mut raw_ids = std::collections::BTreeSet::new();
        for record in &raw {
            assert_record_succeeded(record);
            let id = record["metadata"]["x_request_id"].as_str().unwrap();
            assert!(raw_ids.insert(id.to_owned()), "duplicate raw request UUID");
            *counts.entry(classify_node(record)).or_default() += 1;
        }
        assert_eq!(raw_ids, ids, "raw/processed/provider UUID population");
        assert_eq!(counts, expected);
        let projection = trace_owned_projection(&raw);
        if let Some(baseline) = &baseline_projection {
            assert_eq!(
                &projection, baseline,
                "shipped source preserves authored prompts and taken branches"
            );
        } else {
            baseline_projection = Some(projection);
        }
    }
}

#[test]
#[should_panic(expected = "taken nodes for")]
fn trace_owned_projection_rejects_a_redirect_moved_to_the_safe_trace() {
    let mut raw = Vec::new();
    for (conversation, prompt, nodes) in [
        (
            "shopping",
            "find me cheaper alternatives",
            vec!["route", "plan", "brandmap", "summarize", "safety"],
        ),
        (
            "non-shopping",
            "what is the weather",
            vec!["route", "safety"],
        ),
        (
            "unsafe",
            "do something unsafe",
            vec![
                "route",
                "plan",
                "brandmap",
                "summarize",
                "redirect",
                "safety",
            ],
        ),
    ] {
        for node in nodes {
            let keyword = NODE_KEYWORDS
                .iter()
                .find(|(name, _)| *name == node)
                .unwrap()
                .1;
            raw.push(serde_json::json!({
                "metadata": {
                    "conversation_id": if node == "redirect" { "shopping" } else { conversation },
                    "x_correlation_id": format!("{conversation}:{node}")
                },
                "payload": {"messages": [
                    {"role": "system", "content": keyword},
                    {"role": "user", "content": prompt}
                ]}
            }));
        }
    }
    trace_owned_projection(&raw);
}

/// Successful raw records omit the top-level `error` field entirely
/// (`skip_serializing_if`; the results records module). Assert
/// absent-or-null at the top level, which rejects any real error object.
fn assert_record_succeeded(record: &Value) {
    assert!(
        record.get("error").is_none_or(Value::is_null),
        "record must carry no top-level error (absent on success): {record:?}"
    );
}

/// Negative control: the same assertion must REJECT a record carrying a real
/// error object, so the success path above is not a vacuous null-only pass.
#[test]
#[should_panic(expected = "record must carry no top-level error")]
fn assert_record_succeeded_rejects_error_records() {
    assert_record_succeeded(&serde_json::json!({
        "metadata": {},
        "error": {"message": "injected failure"},
    }));
}
