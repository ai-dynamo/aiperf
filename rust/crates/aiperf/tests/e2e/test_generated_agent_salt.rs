// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--agent-salt fixed:<u64>` on a token-exact `generated_agent` run, end to
//! end through `aiperf profile`.
//!
//! The salt is XORed into every block label past the shared prefix, so the
//! default `run` salt (derived from the run's fresh execution nonce) gives two
//! runs of the same profile different token content past that prefix. A fixed
//! salt replays a recorded one: two runs send byte-identical
//! `nvext.token_data`, and the plan-context artifact records the salt as
//! authored and its effective value. A default-salt run of the same profile is
//! the control that shows the comparison is not vacuous.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::common::*;

/// Two trees of three turns, so every tree carries blocks past the shared
/// prefix.
const PROFILE: &str = r#"schema_version = 5
seed = 7
[load]
num_sessions = 2
concurrent_sessions = 1
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 8
system_prefix_tokens = { kind = "fixed", value = 16 }
tool_catalog_tokens = { kind = "fixed", value = 16 }
repository_tokens = { kind = "fixed", value = 16 }
session_tokens = { kind = "fixed", value = 16 }
user_tokens = { kind = "fixed", value = 16 }
tool_result_tokens = { kind = "fixed", value = 16 }
context_window_tokens = 8192
"#;

const FIXED_SALT: u64 = 12345;

/// A WordLevel tokenizer directory with the metadata files the token alphabet
/// needs: `t0..t1099` plus the special `<s>` (ID 1100). The same fixture the
/// adapter's token-mode unit tests load.
fn write_tokenizer_dir(dir: &Path) {
    let vocab = (0..1100)
        .map(|id| format!("\"t{id}\":{id}"))
        .chain(std::iter::once("\"<unk>\":1101".to_owned()))
        .collect::<Vec<_>>()
        .join(",");
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,
"added_tokens":[{{"id":1100,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}],
"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,
"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"<unk>"}}}}"#
        ),
    )
    .unwrap();
    std::fs::write(dir.join("generation_config.json"), "{bos_token_id: 1100}").unwrap();
    std::fs::write(dir.join("config.json"), "{\"eos_token_id\": 5}").unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), "{\"pad_token\": \"t7\"}").unwrap();
    std::fs::write(dir.join("special_tokens_map.json"), "{}").unwrap();
}

struct Fixture {
    _directory: tempfile::TempDir,
    profile: PathBuf,
    tokenizer: PathBuf,
}

fn fixture() -> Fixture {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("agent.toml");
    std::fs::write(&profile, PROFILE).unwrap();
    let tokenizer = directory.path().join("tokenizer");
    std::fs::create_dir(&tokenizer).unwrap();
    write_tokenizer_dir(&tokenizer);
    Fixture {
        _directory: directory,
        profile,
        tokenizer,
    }
}

/// One token-exact run on a fresh mock and artifact directory. The harness
/// owns the artifact directory, so it is returned to keep the artifacts alive.
async fn run(fixture: &Fixture, extra: &str) -> (AIPerfHarness, RunResult) {
    let h = AIPerfHarness::new().await;
    let result = h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type nvext_token_data --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer {} \
         --export-level raw --ui simple {extra}",
        h.mock.url,
        fixture.profile.display(),
        fixture.tokenizer.display(),
    ));
    assert!(result.success(), "{}", result.output());
    (h, result)
}

/// Every sent request's `nvext.token_data`, keyed by its plan position: the
/// session correlation past the run-specific identity and the turn index
/// within it, so two runs compare node by node.
fn token_data(run: &RunResult) -> BTreeMap<(String, u64), serde_json::Value> {
    let mut nodes = BTreeMap::new();
    for record in run.artifacts.raw_records() {
        let correlation = record["metadata"]["x_correlation_id"]
            .as_str()
            .unwrap_or_else(|| panic!("a graph record carries its correlation: {record}"));
        let (_, session) = correlation
            .split_once("generated-agent-tree-")
            .unwrap_or_else(|| {
                panic!("a generated_agent correlation names its tree: {correlation}")
            });
        let turn = record["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("a graph record carries its turn index: {record}"));
        let ids = record["payload"]["nvext"]["token_data"].clone();
        assert!(
            ids.as_array().is_some_and(|ids| !ids.is_empty()),
            "a token-exact request sends its prompt as token IDs: {record}"
        );
        assert!(
            nodes.insert((session.to_owned(), turn), ids).is_none(),
            "every planned node is sent once: {correlation} turn {turn}"
        );
    }
    assert!(!nodes.is_empty(), "the run sent planned requests");
    nodes
}

#[tokio::test]
async fn a_fixed_salt_replays_identical_token_content_across_runs() {
    let fixture = fixture();
    let salt = format!("--agent-salt fixed:{FIXED_SALT}");
    let (_first_harness, first) = run(&fixture, &salt).await;
    let (_second_harness, second) = run(&fixture, &salt).await;

    for result in [&first, &second] {
        let context = result
            .artifacts
            .read_json_file("**/generated_agent_plan_context.json");
        assert_eq!(context["salt"], format!("fixed:{FIXED_SALT}"), "{context}");
        assert_eq!(context["effective_salt"], FIXED_SALT, "{context}");
        assert_eq!(context["endpoint_type"], "nvext_token_data", "{context}");
    }
    let first_nonce = first
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json")["execution_nonce"]
        .clone();
    let second_nonce = second
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json")["execution_nonce"]
        .clone();
    assert_ne!(
        first_nonce, second_nonce,
        "each run mints its own execution nonce; only the salt is replayed"
    );

    let replayed = token_data(&first);
    assert_eq!(
        replayed,
        token_data(&second),
        "a fixed salt sends identical token content on every run"
    );

    // Control: the default `run` salt derives from the fresh nonce, so the
    // same profile sends different token content past the shared prefix.
    let (_default_harness, default) = run(&fixture, "").await;
    let context = default
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json");
    assert_eq!(context["salt"], "run", "{context}");
    assert_ne!(context["effective_salt"], FIXED_SALT, "{context}");
    let unsalted = token_data(&default);
    assert_eq!(
        unsalted.keys().collect::<Vec<_>>(),
        replayed.keys().collect::<Vec<_>>(),
        "both salts plan the same nodes"
    );
    assert_ne!(
        unsalted, replayed,
        "the salt changes token content, so the replay comparison is not vacuous"
    );
}

/// `--agent-salt none` sends the unsalted block labels, so it replays across
/// runs without recording a salt: two runs, each with its own fresh nonce,
/// send identical `nvext.token_data`, and the plan context records the policy
/// with no effective salt. A `fixed:` run with a non-zero salt is the control:
/// XOR with zero is the identity, so any non-zero salt moves the labels past
/// the shared prefix and the comparison is not vacuous.
#[tokio::test]
async fn no_salt_sends_the_unsalted_token_content_on_every_run() {
    let fixture = fixture();
    let (_first_harness, first) = run(&fixture, "--agent-salt none").await;
    let (_second_harness, second) = run(&fixture, "--agent-salt none").await;

    let mut nonces = Vec::new();
    for result in [&first, &second] {
        let context = result
            .artifacts
            .read_json_file("**/generated_agent_plan_context.json");
        assert_eq!(context["salt"], "none", "{context}");
        assert!(context["effective_salt"].is_null(), "{context}");
        nonces.push(context["execution_nonce"].clone());
    }
    assert_ne!(
        nonces[0], nonces[1],
        "each run mints its own nonce, and `none` derives nothing from it"
    );

    let unsalted = token_data(&first);
    assert_eq!(
        unsalted,
        token_data(&second),
        "an unsalted run sends the same token content whatever its nonce"
    );

    const { assert!(FIXED_SALT != 0, "a zero salt is the unsalted labels") };
    let (_fixed_harness, fixed) = run(&fixture, &format!("--agent-salt fixed:{FIXED_SALT}")).await;
    let salted = token_data(&fixed);
    assert_eq!(
        salted.keys().collect::<Vec<_>>(),
        unsalted.keys().collect::<Vec<_>>(),
        "both salts plan the same nodes"
    );
    assert_ne!(
        salted, unsalted,
        "a non-zero salt moves the labels past the shared prefix"
    );
}

/// One text-mode run — the default chat endpoint with the builtin tokenizer —
/// on a fresh mock and artifact directory. No `--random-seed`: generated_agent
/// refuses one, since the profile's `seed` is the root of the whole plan.
async fn run_text(fixture: &Fixture, extra: &str) -> (AIPerfHarness, RunResult) {
    let h = AIPerfHarness::new().await;
    let result = h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --export-level raw --ui simple {extra}",
        h.mock.url,
        fixture.profile.display(),
    ));
    assert!(result.success(), "{}", result.output());
    (h, result)
}

/// Every sent request's chat `messages`, keyed by plan position like
/// [`token_data`].
fn prompt_messages(run: &RunResult) -> BTreeMap<(String, u64), serde_json::Value> {
    let mut nodes = BTreeMap::new();
    for record in run.artifacts.raw_records() {
        let correlation = record["metadata"]["x_correlation_id"]
            .as_str()
            .unwrap_or_else(|| panic!("a graph record carries its correlation: {record}"));
        let (_, session) = correlation
            .split_once("generated-agent-tree-")
            .unwrap_or_else(|| {
                panic!("a generated_agent correlation names its tree: {correlation}")
            });
        let turn = record["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("a graph record carries its turn index: {record}"));
        let messages = record["payload"]["messages"].clone();
        assert!(
            messages
                .as_array()
                .is_some_and(|messages| !messages.is_empty()),
            "a chat request sends its prompt as messages: {record}"
        );
        assert!(
            record["payload"]["nvext"]["token_data"].is_null(),
            "a text-mode request sends no token IDs: {record}"
        );
        assert!(
            nodes.insert((session.to_owned(), turn), messages).is_none(),
            "every planned node is sent once: {correlation} turn {turn}"
        );
    }
    assert!(!nodes.is_empty(), "the run sent planned requests");
    nodes
}

/// Text mode salts the block hashes the prompt text is synthesized from, so a
/// fixed salt replays byte-identical prompt messages across runs, while the
/// default `run` salt, derived from each run's fresh nonce, does not.
#[tokio::test]
async fn a_fixed_salt_replays_identical_prompt_text_in_text_mode() {
    let fixture = fixture();
    let salt = format!("--agent-salt fixed:{FIXED_SALT}");
    let (_first_harness, first) = run_text(&fixture, &salt).await;
    let (_second_harness, second) = run_text(&fixture, &salt).await;
    for result in [&first, &second] {
        let context = result
            .artifacts
            .read_json_file("**/generated_agent_plan_context.json");
        assert_eq!(context["salt"], format!("fixed:{FIXED_SALT}"), "{context}");
        assert_eq!(context["effective_salt"], FIXED_SALT, "{context}");
        assert_eq!(context["endpoint_type"], "chat", "{context}");
    }
    let replayed = prompt_messages(&first);
    assert_eq!(
        replayed,
        prompt_messages(&second),
        "a fixed salt sends byte-identical prompt messages on every run"
    );

    // Control: two default-salt runs draw different salts from their nonces
    // and so send different prompt text past the shared prefix.
    let (_run_a_harness, run_a) = run_text(&fixture, "").await;
    let (_run_b_harness, run_b) = run_text(&fixture, "").await;
    let salts: Vec<_> = [&run_a, &run_b]
        .iter()
        .map(|result| {
            let context = result
                .artifacts
                .read_json_file("**/generated_agent_plan_context.json");
            assert_eq!(context["salt"], "run", "{context}");
            context["effective_salt"].clone()
        })
        .collect();
    assert_ne!(salts[0], salts[1], "each run derives its own salt");
    let a = prompt_messages(&run_a);
    let b = prompt_messages(&run_b);
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        b.keys().collect::<Vec<_>>(),
        "both runs plan the same nodes"
    );
    assert_ne!(
        a, b,
        "a per-run salt changes the prompt text, so the replay comparison is not vacuous"
    );
}
