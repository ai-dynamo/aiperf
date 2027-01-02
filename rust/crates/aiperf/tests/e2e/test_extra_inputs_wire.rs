// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

//! Wire-level coverage for `--extra-inputs` request-body parity with the
//! Python oracle (`config/loader/parsing.py`, `endpoints/openai_chat.py`).
//! Each test reads the exact JSON bytes the mock server received.

use crate::common;
use common::*;

use serde_json::{Value, json};

fn mock_config() -> MockServerConfig {
    let mut cfg = MockServerConfig::default();
    cfg.fast = true;
    cfg.no_tokenizer = true;
    cfg.request_capture_capacity = 256;
    cfg
}

fn chat_bodies(harness: &AIPerfHarness) -> Vec<Value> {
    harness
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).expect("chat body is JSON"))
        .collect()
}

/// The JSON form keeps string values as strings (no `coerce_value`); the
/// `k:v` shorthand coerces.
#[tokio::test]
async fn json_extra_inputs_keep_string_values_on_the_wire() {
    let h = AIPerfHarness::new_with(mock_config()).await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --tokenizer builtin --url {} --endpoint-type chat \
         --request-count 3 --concurrency 1 --workers-max 1 --ui none \
         --extra-inputs '{{\"k\":\"1\",\"flag\":\"true\",\"nothing\":\"none\"}}' \
         --extra-inputs short:1",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    let bodies: Vec<Value> = chat_bodies(&h)
        .into_iter()
        .filter(|body| body.get("k").is_some())
        .collect();
    assert_eq!(
        bodies.len(),
        3,
        "every profiling request carries the extras"
    );
    for body in bodies {
        assert_eq!(body["k"], json!("1"));
        assert_eq!(body["flag"], json!("true"));
        assert_eq!(body["nothing"], json!("none"));
        assert_eq!(body["short"], json!(1), "k:v shorthand still coerces");
    }
}

/// An authored endpoint-extra `messages` replaces the generated array
/// (Python `payload.update(extra)`).
#[tokio::test]
async fn authored_messages_extra_replaces_the_generated_array_on_the_wire() {
    let h = AIPerfHarness::new_with(mock_config()).await;
    let authored = json!([{"role": "user", "content": "authored-by-extra"}]);
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --tokenizer builtin --url {} --endpoint-type chat \
         --request-count 3 --concurrency 1 --workers-max 1 --ui none \
         --extra-inputs '{{\"messages\":[{{\"role\":\"user\",\"content\":\"authored-by-extra\"}}]}}'",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    let bodies: Vec<Value> = chat_bodies(&h)
        .into_iter()
        .filter(|body| body["messages"] == authored)
        .collect();
    assert_eq!(
        bodies.len(),
        3,
        "every profiling request carries the override"
    );
}

/// An authored continuation id selects the chain only while no live head
/// exists. Once a live, stored context has a head, the head wins
/// (seed-and-progress; escalated). Either way the continued request
/// carries only the newest row: its image survives, earlier media does not.
#[tokio::test]
async fn authored_responses_id_sends_only_the_newest_image_turn() {
    for assistant_responses in ["live", "recorded"] {
        for store in [false, true] {
            let h = AIPerfHarness::new_with(mock_config()).await;
            let newest = json!({"role":"user","content":[
                {"type":"input_text","text":"NEW"},
                {"type":"input_image","image_url":"https://example.com/new.png"}
            ]});
            let input = write_jsonl(
                h.artifact_path(),
                &format!("responses-authored-id-images-{assistant_responses}.jsonl"),
                &[
                    json!({"session_id":"images","assistant_responses":assistant_responses,"output_length":1,
                        "messages":[{"role":"system","content":"DATASET POLICY"},
                            {"role":"user","content":[{"type":"input_text","text":"OLD"},
                                {"type":"input_image","image_url":"https://example.com/old.png"}]}]}),
                    json!({"session_id":"images","assistant_responses":assistant_responses,"output_length":1,
                        "messages":[newest.clone()]}),
                ],
            );
            let result = h.run(&format!(
                "--model {DEFAULT_MODEL} --tokenizer builtin --url {} \
                 --endpoint-type responses --streaming false --input-file {} \
                 --custom-dataset-type mooncake_trace --request-count 2 --concurrency 1 \
                 --workers-max 1 --use-server-token-count --system-prompt PREFIX \
                 --extra-inputs previous_response_id:resp-authored --extra-inputs store:{store} --ui none",
                h.mock.url,
                input.display(),
            ));
            assert!(
                result.success(),
                "mode={assistant_responses} store={store}: {}",
                result.output()
            );
            let child_output = result.output();
            let bodies: Vec<Value> = h
                .mock
                .state
                .request_captures()
                .into_iter()
                .filter(|capture| capture.route == "/v1/responses")
                .map(|capture| serde_json::from_slice(&capture.body).unwrap())
                .collect();
            assert_eq!(bodies.len(), 2);
            let previous = bodies[1]["previous_response_id"]
                .as_str()
                .unwrap_or_default();
            // Only a live context with stored responses installs a head.
            if assistant_responses == "live" && store {
                assert!(
                    !previous.is_empty() && previous != "resp-authored",
                    "the live head must win: bodies={bodies:?} child={child_output}"
                );
            } else {
                assert_eq!(
                    previous, "resp-authored",
                    "mode={assistant_responses} store={store} bodies={bodies:?}"
                );
                assert_eq!(
                    bodies[1]["instructions"], "PREFIX",
                    "mode={assistant_responses} store={store} bodies={bodies:?} child={child_output}"
                );
            }
            assert_eq!(bodies[1]["input"], json!([newest]));
        }
    }
}

/// C2 continuation: authored `input` is applied after synthesis and must not
/// inherit the discarded array's boundary. Array and scalar replacements are
/// both preserved byte-for-byte on the continuation request.
#[tokio::test]
async fn authored_input_replacement_is_verbatim_on_continuation() {
    for (case, authored) in [
        (
            "array",
            json!([{"role":"user","content":"A"},{"role":"user","content":"B"}]),
        ),
        ("scalar", json!("authored-scalar")),
    ] {
        let h = AIPerfHarness::new_with(mock_config()).await;
        let input = write_jsonl(
            h.artifact_path(),
            "responses-authored-input.jsonl",
            &[json!({"session_id":"responses-authored-input","turns":[
                {"text":"first"},
                {"text":"second"}
            ]})],
        );
        let extra = json!({"input": authored}).to_string();
        let result = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} --tokenizer builtin --url {} \
                 --endpoint-type responses --streaming false --input-file {} \
                 --custom-dataset-type multi_turn --num-conversations 1 --concurrency 1 \
                 --workers-max 1 --output-tokens-mean 1 --use-server-token-count \
                 --extra-inputs store:true --extra-inputs '{extra}' --ui none",
                h.mock.url,
                input.display()
            ),
            case,
        );
        assert!(result.success(), "{case}: {}", result.output());
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/responses")
            .collect();
        assert_eq!(captures.len(), 2, "{case}: {captures:?}");
        let first: Value = serde_json::from_slice(&captures[0].body).unwrap();
        assert!(first.get("previous_response_id").is_none(), "{first}");
        let continued: Value = serde_json::from_slice(&captures[1].body).unwrap();
        assert_eq!(continued["input"], authored, "{case}: {continued}");
        assert!(
            continued["previous_response_id"]
                .as_str()
                .is_some_and(|id| !id.is_empty()),
            "{case}: {continued}"
        );
    }
}
