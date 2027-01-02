// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-level coverage for the native `sharegpt` public dataset
//! (oracle ai-dynamo/aiperf @ 62510dc2b).
//!
//! The fixture is an explicit local ShareGPT source, so no network is touched.
//! Mutable catalog URLs have no verified cache identity and must not be made
//! offline by planting an unversioned download cache entry.
//! The mock server captures raw request bodies, so ShareGPT pairing rules,
//! sequence-length filtering, `max_tokens` from the completion length, and
//! sequential wrap-around are asserted on the wire in dataset order.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::path::Path;

/// Offline tokenizer (a repo id would call the Hub even under HF_HUB_OFFLINE).
const TOKENIZER: &str = "cl100k_base";

/// ShareGPT-shaped fixture exercising the agreed pairing/filtering surface:
/// member-adjacent human->gpt pairing (including an interposed system
/// message), the no-roles minimal pair, and the skip/reject cases (short
/// prompt, long prompt, over-total pair, empty completion, fewer than two
/// messages, leading non-role message). The oracle and native both filter
/// to human/gpt members before pairing.
///
/// E10 and E11 pin the verbatim-text rule (`sharegpt.py:190-213`): the oracle
/// keeps each authored `value` byte-for-byte, so an `<image>` marker and the
/// surrounding padding reach the wire unchanged, and a whitespace-only string
/// is truthy and therefore admitted as a pair.
fn fixture_entries() -> Value {
    let long_prompt = "word ".repeat(1100); // >1024 tokens under cl100k_base
    json!([
        // E0: two clean pairs (multi-turn conversation)
        {"conversations": [
            {"from": "human", "value": "What is the capital of France?"},
            {"from": "gpt", "value": "The capital of France is Paris."},
            {"from": "human", "value": "And what is its largest museum?"},
            {"from": "gpt", "value": "The Louvre is the largest museum in Paris."},
        ]},
        // E1: single pair
        {"conversations": [
            {"from": "human", "value": "Name a primary color of light."},
            {"from": "gpt", "value": "Red is a primary color of light."},
        ]},
        // E2: fewer than two messages -> skipped
        {"conversations": [{"from": "human", "value": "Lonely message"}]},
        // E3: no role fields -> first two values form one pair
        {"conversations": [
            {"value": "What is the boiling point of water at sea level?"},
            {"value": "One hundred degrees Celsius."},
            {"value": "This third value must be ignored by the minimal pairing rule."},
        ]},
        // E4: too-short prompt (<4 tokens) -> entry rejected
        {"conversations": [
            {"from": "human", "value": "Hi"},
            {"from": "gpt", "value": "Hello there, how can I help you today?"},
        ]},
        // E5: too-long prompt (>1024 tokens) -> entry rejected
        {"conversations": [
            {"from": "human", "value": long_prompt},
            {"from": "gpt", "value": "That was a very long prompt indeed."},
        ]},
        // E6: non-adjacent roles -> only the adjacent human->gpt pair counts
        {"conversations": [
            {"from": "system", "value": "You are helpful."},
            {"from": "human", "value": "First human question goes here."},
            {"from": "human", "value": "Second human question follows immediately."},
            {"from": "gpt", "value": "Answering the second question only."},
        ]},
        // E7: empty completion value -> pair dropped, entry skipped
        {"conversations": [
            {"from": "human", "value": "What is the speed of light?"},
            {"from": "gpt", "value": ""},
        ]},
        // E8: prompt+completion > 2048 total -> entry rejected
        {"conversations": [
            {"from": "human", "value": "word ".repeat(1000)},
            {"from": "gpt", "value": "token ".repeat(1100)},
        ]},
        // E9: a system message is not a member and must not break the pair.
        {"conversations": [
            {"from": "human", "value": "Which primary color crosses a system message?"},
            {"from": "system", "value": "This instruction must never reach the wire."},
            {"from": "gpt", "value": "Red is a primary color of light."},
        ]},
        // E10: the `<image>` marker and the surrounding padding are authored
        // text and must reach the wire byte-for-byte; only `hf_conversation`
        // strips or trims. The completion repeats E1's bytes, so its
        // cl100k_base budget is the same eight tokens.
        {"conversations": [
            {"from": "human", "value": "  <image>\n  Padded marker prompt.  "},
            {"from": "gpt", "value": "Red is a primary color of light."},
        ]},
        // E11: a whitespace-only prompt is truthy, so the pair is admitted;
        // its one token does not satisfy the default `min_sequence_tokens`, so
        // the whole row is rejected and its first, otherwise usable pair is
        // dropped with it.
        {"conversations": [
            {"from": "human", "value": "This usable pair must not survive the row."},
            {"from": "gpt", "value": "Red is a primary color of light."},
            {"from": "human", "value": "   "},
            {"from": "gpt", "value": "Red is a primary color of light."},
        ]},
    ])
}

fn write_fixture(dir: &Path) -> std::path::PathBuf {
    write_text(
        dir,
        "sharegpt.json",
        &serde_json::to_string(&fixture_entries()).unwrap(),
    )
}

/// Raw chat-completion bodies, in arrival order.
fn chat_bodies(h: &AIPerfHarness) -> Vec<Value> {
    h.mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .collect()
}

/// The surviving turns in dataset order (sequential sampling): the wire must
/// present exactly these prompts, then wrap.
///
/// The last entry is E10's authored text unchanged — marker, newline and both
/// pads. E11 contributes nothing: its whitespace-only prompt is admitted and
/// then fails the default `min_sequence_tokens`, which rejects the whole row.
const EXPECTED_PROMPTS: &[&str] = &[
    "What is the capital of France?",
    "And what is its largest museum?",
    "Name a primary color of light.",
    "What is the boiling point of water at sea level?",
    "Second human question follows immediately.",
    "Which primary color crosses a system message?",
    "  <image>\n  Padded marker prompt.  ",
];

/// The authored prompt of E11's first, otherwise usable pair. It must never
/// reach the wire: the row's second pair is admitted and rejects the row.
const DROPPED_WITH_THE_REJECTED_ROW: &str = "This usable pair must not survive the row.";

/// Wire parity with the oracle: pairing, filtering, per-request single-prompt
/// bodies, `max_tokens` from the completion length, and sequential order.
#[tokio::test]
async fn test_sharegpt_wire_parity() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_fixture(h.artifact_path());
    let r = h.run_env(
        &format!(
            "--input-file {} --custom-dataset-type sharegpt --model {DEFAULT_MODEL} --tokenizer {TOKENIZER} \
             --url {} --endpoint-type chat --request-count 8 --concurrency 1",
            input.display(), h.mock.url
        ),
        &[("HF_HUB_OFFLINE", "1")],
    );
    assert!(
        r.success(),
        "run failed: stderr={} stdout={}",
        r.stderr,
        r.stdout
    );
    assert_eq!(r.artifacts.request_count(), 8.0);

    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 8, "one request per issued turn");
    // Sequential sampling: the seven surviving turns in dataset order, then
    // wrap from the start. The original five-turn surface is identical at
    // oracle pin 62510dc2b; E9 additionally pins member filtering on the raw wire. Its completion repeats E1's
    // exact bytes, so its cl100k_base budget is the same eight tokens. E10
    // reuses those bytes, and contributes a seventh turn.
    // A conversation's second turn carries the prior user/assistant exchange.
    const EXPECTED_OSL: &[u64] = &[7, 10, 8, 5, 7, 8, 8, 7];
    const EXPECTED_MSG_ROLES: &[&[&str]] = &[
        &["user"],
        &["user", "assistant", "user"],
        &["user"],
        &["user"],
        &["user"],
        &["user"],
        &["user"],
        &["user"],
    ];
    for (index, body) in bodies.iter().enumerate() {
        let expected = EXPECTED_PROMPTS[index % EXPECTED_PROMPTS.len()];
        let messages = body["messages"].as_array().expect("messages array");
        let roles: Vec<&str> = messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(
            roles, EXPECTED_MSG_ROLES[index],
            "request {index} message roles"
        );
        let last = messages.last().expect("non-empty messages");
        assert_eq!(
            last["content"].as_str().unwrap(),
            expected,
            "request {index} prompt"
        );
        assert_eq!(body["model"], json!(DEFAULT_MODEL), "request {index} model");
        let max_tokens = body
            .get("max_completion_tokens")
            .or_else(|| body.get("max_tokens"))
            .and_then(Value::as_u64)
            .expect("max_tokens present");
        assert_eq!(
            max_tokens, EXPECTED_OSL[index],
            "request {index} max_tokens == completion length"
        );
    }

    // E11's whitespace-only pair is admitted, fails `min_sequence_tokens`, and
    // takes the whole row with it. Emitting the row's first pair instead would
    // mean the whitespace value was still being trimmed away before pairing.
    for (index, body) in bodies.iter().enumerate() {
        let messages = body["messages"].as_array().expect("messages array");
        let contents: Vec<&str> = messages
            .iter()
            .filter_map(|message| message["content"].as_str())
            .collect();
        assert!(
            !contents.contains(&DROPPED_WITH_THE_REJECTED_ROW),
            "request {index} must not emit the rejected row's usable pair"
        );
    }
}

/// `--model-selection-strategy random` draws one model per composed turn from
/// Python's `dataset.loader.sharegpt` stream (`sharegpt.py:71`, `:215-220`),
/// not the composer stream.
///
/// Expected models come from Python's own derivation: `child_seed =
/// int.from_bytes(sha256(b"42:dataset.loader.sharegpt")[:8], "big")`, then
/// `random.Random(child_seed).choice(["alpha", "beta", "gamma"])` once per
/// accepted turn in dataset order (E0 has two turns, E1, E3, E6, E9 and E10
/// one each). The eighth request wraps to the first turn and repeats its model.
#[tokio::test]
async fn test_sharegpt_random_model_sequence_matches_python_stream() {
    const EXPECTED_MODELS: &[&str] = &[
        "gamma", "alpha", "gamma", "beta", "gamma", "gamma", "gamma", "gamma",
    ];
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_fixture(h.artifact_path());
    let r = h.run_env(
        &format!(
            "--input-file {} --custom-dataset-type sharegpt --model-names alpha,beta,gamma \
             --model-selection-strategy random --random-seed 42 \
             --tokenizer {TOKENIZER} --url {} --endpoint-type chat \
             --request-count 8 --concurrency 1",
            input.display(),
            h.mock.url
        ),
        &[("HF_HUB_OFFLINE", "1")],
    );
    assert!(
        r.success(),
        "run failed: stderr={} stdout={}",
        r.stderr,
        r.stdout
    );
    let models: Vec<String> = chat_bodies(&h)
        .iter()
        .map(|body| body["model"].as_str().expect("model").to_owned())
        .collect();
    assert_eq!(models, EXPECTED_MODELS);
}
