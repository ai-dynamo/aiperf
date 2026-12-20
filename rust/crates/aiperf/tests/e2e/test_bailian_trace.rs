// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bailian trace follow-up turns replay as self-contained requests.
//!
//! A Bailian row records `input_length` as the FULL request size the engine
//! saw at that turn, history included, and its `hash_ids` name the 16-token
//! prompt blocks that realize that history — so a follow-up row already
//! describes its whole request. Replaying that row with the session's
//! accumulated history (prior prompts plus live responses) in front of it
//! double-counts the history: the oracle measured median replayed-ISL /
//! trace-`input_length` ratios of 1.00 / 1.94 / 2.66 at turn indexes 0/1/2 on
//! traceA (ai-dynamo/aiperf#1392). `bailian_trace` therefore resolves to
//! `message_array_with_responses`: each turn dispatches exactly its own row's
//! prompt, and identical `hash_ids` still reproduce the parent's block tokens,
//! preserving the prefix-cache structure the trace recorded.
//!
//! The multi-turn test drives one 3-turn session whose follow-up rows extend
//! the parent's hash blocks exactly as the published traces do (every full
//! parent block except the parent's last, partial one, then new blocks) and
//! pins, from the raw per-record payload plus the processed metric stream:
//!   * each turn's wire `messages` array is exactly that turn's own prompt —
//!     one user message, no accumulated history;
//!   * each record's `input_sequence_length` equals its row's `input_length`
//!     (hash-id rows record the authored count on every mode);
//!   * each request's output cap equals its row's `output_length`;
//!   * each follow-up's prompt replays the parent's shared block texts — the
//!     wire-visible prefix structure (blocks are framed by the builtin
//!     tokenizer's ordinary newline separation token, which the joined corpus
//!     text does not contain).
//!
//! The single-turn control pins the negative boundary: a lone root row is
//! byte-identical under either context mode, so its body stays one message at
//! the row's `input_length`.

use crate::common;
use common::*;

use serde_json::{Value, json};

/// The builtin tokenizer's ordinary block-separation marker as it renders in
/// prompt text. The prompt generator starts every hash block with this token,
/// so splitting a synthesized prompt on it yields the per-block texts; the
/// line-stripped, space-joined corpus contains no newline of its own.
const BLOCK_MARKER: &str = "\n";

/// One 3-turn session in the published traces' dominant shape (100% of
/// traceA follow-ups): every follow-up here is longer than its parent by more
/// than the parent's `output_length` (the remainder is the new user text),
/// and every follow-up's `hash_ids` start
/// with all of the parent's blocks except the parent's last partial one.
/// Block framing is the format's 16 tokens per block: each `input_length` is
/// `len(hash_ids) - 1` full blocks plus a 12-token final partial block.
fn three_turn_session() -> Vec<Value> {
    vec![
        json!({"chat_id": 1001, "parent_chat_id": -1, "timestamp": 0.0, "input_length": 60, "output_length": 8, "turn": 1, "hash_ids": [10, 11, 12, 13]}),
        json!({"chat_id": 1002, "parent_chat_id": 1001, "timestamp": 1.0, "input_length": 76, "output_length": 8, "turn": 2, "hash_ids": [10, 11, 12, 20, 21]}),
        json!({"chat_id": 1003, "parent_chat_id": 1002, "timestamp": 2.0, "input_length": 92, "output_length": 8, "turn": 3, "hash_ids": [10, 11, 12, 20, 30, 31]}),
    ]
}

/// The row `input_length` each turn index declares, in dispatch order.
const INPUT_LENGTHS: [i64; 3] = [60, 76, 92];

/// The row `output_length` every turn declares.
const OUTPUT_LENGTH: i64 = 8;

/// The block count each turn's prompt carries: `len(hash_ids)`.
const BLOCK_COUNTS: [usize; 3] = [4, 5, 6];

/// The full blocks a follow-up shares with the root turn: all of the root's
/// except its last, partial block.
const SHARED_BLOCKS: usize = 3;

/// Profiling-phase processed records sorted by turn index.
fn profiling_records_by_turn(r: &RunResult) -> Vec<Value> {
    let mut records: Vec<Value> = r
        .artifacts
        .jsonl()
        .into_iter()
        .filter(|rec| rec["metadata"]["benchmark_phase"] == "profiling")
        .collect();
    records.sort_by_key(|rec| {
        rec["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("processed record carries no turn index: {rec}"))
    });
    records
}

/// Raw per-request records sorted by turn index.
fn raw_records_by_turn(r: &RunResult) -> Vec<Value> {
    let mut records = r.artifacts.raw_records();
    records.sort_by_key(|rec| {
        rec["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("raw record carries no turn index: {rec}"))
    });
    records
}

/// The sole dispatched user prompt's per-block texts.
fn prompt_blocks(messages: &[Value]) -> Vec<&str> {
    let content = messages[0]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("prompt content is synthesized text: {messages:?}"));
    // A leading empty slice from the text before the first marker is dropped.
    content.split(BLOCK_MARKER).skip(1).collect()
}

/// Assert one record's wire body is exactly the row's own prompt: a single
/// user message, at the row's `input_length`, capped at the row's
/// `output_length`, carrying the row's block count. The assertion message
/// names the observed shape so a regression report doubles as the measurement.
fn assert_self_contained_turn(raw: &Value, processed: &Value, turn: usize) -> Vec<String> {
    let messages = raw["payload"]["messages"]
        .as_array()
        .unwrap_or_else(|| panic!("raw record carries no dispatched messages array: {raw}"));
    let isl = processed["metrics"]["input_sequence_length"]["value"]
        .as_f64()
        .expect("input_sequence_length") as i64;
    let cap = raw["payload"]["max_completion_tokens"]
        .as_i64()
        .or_else(|| raw["payload"]["max_tokens"].as_i64())
        .expect("output cap in dispatched payload");
    assert_eq!(
        (messages.len(), isl, cap),
        (1, INPUT_LENGTHS[turn], OUTPUT_LENGTH),
        "turn {turn} must dispatch exactly its own row: one user message at the \
         row's input_length with the row's output cap; observed \
         {} messages, ISL {isl}, cap {cap} — body: {}",
        messages.len(),
        raw["payload"]
    );
    assert_eq!(
        messages[0]["role"], "user",
        "turn {turn}'s sole message is the row's user prompt: {messages:?}"
    );
    let blocks: Vec<String> = prompt_blocks(messages)
        .iter()
        .map(|b| (*b).to_owned())
        .collect();
    assert_eq!(
        blocks.len(),
        BLOCK_COUNTS[turn],
        "turn {turn}'s prompt carries its row's {} hash blocks: {blocks:?}",
        BLOCK_COUNTS[turn]
    );
    blocks
}

#[tokio::test]
async fn bailian_follow_up_turns_dispatch_self_contained_bodies() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "bailian_followups.jsonl",
        &three_turn_session(),
    );
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --fixed-schedule --request-count 3 --workers-max 1 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "bailian replay run failed: {}", r.stderr);

    let raw = raw_records_by_turn(&r);
    assert_eq!(
        raw.len(),
        3,
        "expected one dispatched request per trace row, got {}",
        raw.len()
    );
    for record in &raw {
        assert_eq!(
            record["metadata"]["conversation_id"], "1001",
            "all three rows belong to the session rooted at chat_id 1001: {record}"
        );
    }
    let processed = profiling_records_by_turn(&r);
    assert_eq!(
        processed.len(),
        3,
        "expected one processed profiling record per trace row, got {}",
        processed.len()
    );
    let mut turn_blocks = Vec::new();
    for (turn, (raw, processed)) in raw.iter().zip(processed.iter()).enumerate() {
        assert_eq!(
            processed["error"],
            Value::Null,
            "record carried an error: {processed}"
        );
        turn_blocks.push(assert_self_contained_turn(raw, processed, turn));
    }
    // The wire-visible prefix structure: each follow-up's prompt replays the
    // root's shared full blocks byte-for-byte before its new blocks.
    for follow_up in 1..3 {
        assert_eq!(
            turn_blocks[follow_up][..SHARED_BLOCKS],
            turn_blocks[0][..SHARED_BLOCKS],
            "turn {follow_up}'s prompt must replay the root's {SHARED_BLOCKS} shared \
             full blocks (identical hash_ids materialize identical block tokens)"
        );
    }
}

/// Negative boundary: a single-turn Bailian session's body is the row's own
/// prompt under every context mode (turn 0 never carries history), so this
/// control is green with or without the resolution change.
#[tokio::test]
async fn bailian_single_turn_row_dispatches_its_own_prompt() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "bailian_single.jsonl",
        &[three_turn_session()[0].clone()],
    );
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --fixed-schedule --request-count 1 --workers-max 1 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "bailian single-turn run failed: {}", r.stderr);

    let raw = raw_records_by_turn(&r);
    assert_eq!(
        raw.len(),
        1,
        "expected exactly one request, got {}",
        raw.len()
    );
    let processed = profiling_records_by_turn(&r);
    assert_eq!(
        processed.len(),
        1,
        "expected exactly one processed record, got {}",
        processed.len()
    );
    assert_eq!(
        processed[0]["error"],
        Value::Null,
        "record carried an error"
    );
    assert_self_contained_turn(&raw[0], &processed[0], 0);
}

/// The strict-spelling session rewritten into the oracle's pydantic-2 lax
/// forms: string integers, decimal strings, integral floats, and
/// string `hash_ids` items. Effective values are unchanged, but the lexical
/// file bytes differ, which changes the oracle's per-file prompt RNG scope.
fn lax_scalar_twin(row: &Value) -> Value {
    let chat_id = row["chat_id"].as_i64().expect("chat_id");
    let parent = row["parent_chat_id"].as_i64().expect("parent_chat_id");
    let timestamp = row["timestamp"].as_f64().expect("timestamp");
    let input_length = row["input_length"].as_i64().expect("input_length");
    let output_length = row["output_length"].as_i64().expect("output_length");
    let turn = row["turn"].as_i64().expect("turn");
    let hash_ids: Vec<String> = row["hash_ids"]
        .as_array()
        .expect("hash_ids")
        .iter()
        .map(|id| id.as_i64().expect("hash id").to_string())
        .collect();
    json!({
        "chat_id": chat_id.to_string(),
        "parent_chat_id": parent.to_string(),
        "timestamp": format!("{timestamp:.1}"),
        "input_length": format!("{input_length}.0"),
        "output_length": output_length as f64,
        "turn": turn.to_string(),
        "hash_ids": hash_ids,
    })
}

#[tokio::test]
async fn bailian_filtered_root_keeps_siblings_in_one_replay_session() {
    let h = AIPerfHarness::new().await;
    let mut rows = three_turn_session();
    rows[2]["parent_chat_id"] = json!(1001);
    let input = write_jsonl(h.artifact_path(), "filtered_root.jsonl", &rows);
    let result = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type bailian_trace \
         --fixed-schedule --fixed-schedule-start-offset 500 --request-count 2 \
         --workers-max 1 --random-seed 42 --tokenizer builtin --export-level raw --ui simple",
        h.mock.url,
        input.display()
    ));
    assert!(result.success(), "{}", result.stderr);
    let records = raw_records_by_turn(&result);
    assert_eq!(records.len(), 2);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["metadata"]["conversation_id"], "1001");
        assert_eq!(record["metadata"]["turn_index"], index);
    }
}

/// Drive the 3-turn session from one trace file and return the raw records
/// in turn order.
async fn run_bailian_session(file_name: &str, rows: &[Value]) -> Vec<Value> {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(h.artifact_path(), file_name, rows);
    let r = h.run_env_without(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {} --custom-dataset-type bailian_trace \
             --fixed-schedule --request-count 3 --workers-max 1 \
             --random-seed 42 --tokenizer builtin --export-level raw --ui simple",
            h.mock.url,
            input.display()
        ),
        &[],
        &["AIPERF_RNG_BACKEND"],
    );
    assert!(r.success(), "bailian {file_name} run failed: {}", r.stderr);
    raw_records_by_turn(&r)
}

/// Literal prompts bypass file-scoped synthesis, so strict and lax scalar
/// spellings must dispatch identical complete bodies, including message text.
#[tokio::test]
async fn bailian_lax_scalar_forms_dispatch_identical_literal_bodies() {
    let strict_rows: Vec<Value> = three_turn_session()
        .into_iter()
        .enumerate()
        .map(|(turn, mut row)| {
            row["text_input"] = json!(format!("literal scalar-coercion control turn {turn}"));
            row
        })
        .collect();
    let lax_rows: Vec<Value> = strict_rows
        .iter()
        .map(|row| {
            let mut lax = lax_scalar_twin(row);
            lax["text_input"] = row["text_input"].clone();
            lax
        })
        .collect();
    let strict = run_bailian_session("bailian_literal_strict.jsonl", &strict_rows).await;
    let lax = run_bailian_session("bailian_literal_lax.jsonl", &lax_rows).await;
    assert_eq!(
        (strict.len(), lax.len()),
        (3, 3),
        "both spellings dispatch one request per trace row"
    );
    for (turn, (strict_raw, lax_raw)) in strict.iter().zip(lax.iter()).enumerate() {
        assert_eq!(
            strict_raw["payload"]["messages"],
            json!([{"role": "user", "content": strict_rows[turn]["text_input"]}]),
            "turn {turn}: literals bypass synthesis; native Bailian MessageArrayWithResponses \
             dispatches each row without accumulated history; pinned oracle 62510dc2b still \
             accumulates history"
        );
        assert_eq!(
            lax_raw["payload"], strict_raw["payload"],
            "turn {turn}: lax scalar coercion must preserve the complete strict wire body"
        );
        let strict_id = strict_raw["metadata"]["conversation_id"]
            .as_str()
            .expect("strict record must carry a non-null session identity");
        let lax_id = lax_raw["metadata"]["conversation_id"]
            .as_str()
            .expect("lax record must carry a non-null session identity");
        assert_eq!(strict_id, "1001");
        assert_eq!(
            lax_id, strict_id,
            "turn {turn}: string chat_ids coerce to the same session identity"
        );
    }
}

/// Lax scalar coercion preserves the wire envelope and session
/// identity. The Python-compatible hash RNG scopes prompts to the raw file
/// SHA-256, so lexically different files must not be required to synthesize
/// identical text. Byte-identical replay of each
/// scope remains required, independent of its filename.
#[tokio::test]
async fn bailian_lax_scalar_forms_preserve_values_with_file_scoped_prompts() {
    let strict_rows = three_turn_session();
    let lax_rows: Vec<Value> = strict_rows.iter().map(lax_scalar_twin).collect();
    let strict = run_bailian_session("bailian_strict.jsonl", &strict_rows).await;
    let lax = run_bailian_session("bailian_lax.jsonl", &lax_rows).await;
    let strict_replay = run_bailian_session("strict_other_name.jsonl", &strict_rows).await;
    let lax_replay = run_bailian_session("lax_other_name.jsonl", &lax_rows).await;
    assert_eq!(
        (
            strict.len(),
            lax.len(),
            strict_replay.len(),
            lax_replay.len()
        ),
        (3, 3, 3, 3),
        "both spellings and replays dispatch one request per trace row"
    );
    assert_ne!(
        strict[0]["payload"], lax[0]["payload"],
        "different file bytes select different prompt RNG scopes"
    );
    for (turn, (strict_raw, lax_raw)) in strict.iter().zip(lax.iter()).enumerate() {
        assert_eq!(
            strict_raw["payload"], strict_replay[turn]["payload"],
            "strict scope replay at turn {turn}"
        );
        assert_eq!(
            lax_raw["payload"], lax_replay[turn]["payload"],
            "lax scope replay at turn {turn}"
        );
        let mut strict_envelope = strict_raw["payload"].clone();
        let mut lax_envelope = lax_raw["payload"].clone();
        for envelope in [&mut strict_envelope, &mut lax_envelope] {
            let messages = envelope["messages"].as_array_mut().unwrap();
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0]["role"], "user");
            assert!(!messages[0]["content"].as_str().unwrap().is_empty());
            messages[0]["content"] = Value::Null;
        }
        assert_eq!(
            lax_envelope, strict_envelope,
            "turn {turn}: scalar coercion preserves the wire envelope"
        );
        let strict_id = strict_raw["metadata"]["conversation_id"]
            .as_str()
            .expect("strict record must carry a non-null session identity");
        let lax_id = lax_raw["metadata"]["conversation_id"]
            .as_str()
            .expect("lax record must carry a non-null session identity");
        assert_eq!(strict_id, "1001");
        assert_eq!(
            lax_id, strict_id,
            "turn {turn}: string chat_ids coerce to the same session identity"
        );
    }
}
