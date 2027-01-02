// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sibling FORK branches each chain the parent's Responses continuation:
//! the oracle copies the parent's `previous_response_id` into
//! every child (`session_manager.seed_from_parent`). This witness forks two
//! children off a one-turn parent and requires BOTH to chain the parent's
//! response id (and neither to replay the parent's user text).

use crate::common;
use common::*;

/// One-turn parent `p` forks two sibling branches `c1` and `c2`. Chaining is
/// the endpoint-level opt-in (`--extra-inputs store:true`, the validated
/// configuration) AND the per-turn body flag these DAG
/// turns still carry.
const DAG: &str = concat!(
    r#"{"session_id":"p","turns":[{"messages":[{"role":"user","content":"p0"}],"max_tokens":4,"extra":{"store":true},"forks":[{"child":"c1","background":true},{"child":"c2","background":true}]}]}"#,
    "\n",
    r#"{"session_id":"c1","turns":[{"messages":[{"role":"user","content":"c1"}],"max_tokens":4,"extra":{"store":true}}]}"#,
    "\n",
    r#"{"session_id":"c2","turns":[{"messages":[{"role":"user","content":"c2"}],"max_tokens":4,"extra":{"store":true}}]}"#,
    "\n",
);

#[tokio::test]
async fn fork_siblings_each_chain_the_parent_response() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let input = h.artifact_path().join("fork_siblings.dag.jsonl");
    std::fs::write(&input, DAG).expect("write dag fixture");
    // mock-model, not the reasoning-shaped default: graph nodes default to
    // streaming, and the mock's SSE responses stream emits no output_text
    // deltas for reasoning models (its reasoning never reaches the wire), so
    // the run would fail closed on an empty content stream — orthogonal to
    // this witness (that mock limitation is pre-existing).
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url {} --endpoint-type responses \
         --input-file {} --custom-dataset-type dag_jsonl \
         --num-conversations 1 --random-seed 7 --workers-max 1 \
         --no-server-metrics --no-gpu-telemetry --export-level raw --ui none \
         --extra-inputs store:true --use-server-token-count",
        h.mock.url,
        input.display()
    ));
    assert!(
        result.success(),
        "fork-sibling run failed: {}",
        result.stderr
    );

    // One DAG pass (parent + two children = 3 requests, comfortably inside
    // the capture capacity). Capture order is causal: the parent completes
    // before its children dispatch, so the parent body opens the pass.
    let bodies: Vec<serde_json::Value> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/responses" && capture.method == "POST")
        .map(|capture| serde_json::from_slice(&capture.body).expect("json body"))
        .collect();
    let mut passes: Vec<Vec<&serde_json::Value>> = Vec::new();
    for body in &bodies {
        if body.to_string().contains("\"p0\"") {
            passes.push(vec![body]);
        } else if let Some(pass) = passes.last_mut() {
            pass.push(body);
        }
    }
    assert_eq!(passes.len(), 1, "one DAG pass: {bodies:?}");
    for pass in &passes {
        assert_eq!(pass.len(), 3, "parent plus two children per pass: {pass:?}");
        let parent = pass[0];
        assert!(
            parent.get("previous_response_id").is_none(),
            "the root turn has no predecessor: {parent}"
        );
        let chained: Vec<&str> = pass[1..]
            .iter()
            .map(|body| {
                let previous = body["previous_response_id"]
                    .as_str()
                    .unwrap_or_else(|| panic!("every FORK sibling chains the parent's id: {body}"));
                assert!(
                    previous.starts_with("resp-"),
                    "the chained id came from a served response: {body}"
                );
                // A child that lost the continuation replays the full parent
                // history — its input would still contain the parent's text.
                assert!(
                    !body.to_string().contains("\"p0\""),
                    "continuation replaces the parent history: {body}"
                );
                previous
            })
            .collect();
        assert_eq!(
            chained[0], chained[1],
            "both siblings chain the SAME parent response id: {chained:?}"
        );
    }
}
