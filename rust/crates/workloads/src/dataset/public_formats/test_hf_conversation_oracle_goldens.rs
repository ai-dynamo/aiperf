// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-golden consumer for the HF conversation loader.
//!
//! `../tests/fixtures/hf_conversation_oracle_62510dc2b.json` is captured by
//! the golden generator, which drives
//! the pinned oracle's real `HFConversationDatasetLoader` over literal row
//! fixtures with a whitespace tokenizer. Each case replays the same rows
//! through the native `HfConversationComposer` and compares the projected
//! outcome (per-turn texts, max_tokens, image count, conversation count).
//! Cases whose native outcome intentionally differs carry an entry in
//! [`NATIVE_DISPOSITIONS`] with the record cited; every other case must match
//! the oracle exactly.
//!
//! The native regression tests below the captured-case replay use hand-derived
//! expectations, not captured `Case` records. They do not extend the fixture's
//! inventory or establish new executed oracle parity.

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::dataset::loader::LoadConfig;
use crate::dataset::loaders::compose::ComposeConfig;
use crate::dataset::loaders::{DatasetFormatRegistration, LoaderRegistry};
use crate::dataset::model::Turn;
use crate::dataset::{Dataset, DatasetSource};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerResult;
use aiperf_core::rng::{FixedDistribution, RngRoot, SamplingDistribution};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::dataset::public_formats::huggingface::{
    HfConversationComposer, HfConversationDatasetLoader,
};

const GOLDEN: &str = include_str!(
    "../../../tests/dataset_public_formats/fixtures/hf_conversation_oracle_62510dc2b.json"
);

/// Per-case native dispositions for documented divergences: the expected
/// native outcome as JSON (`[]` = no conversations), with the record cited in
/// the comment. A listed case must NOT match the oracle outcome.
const NATIVE_DISPOSITIONS: &[(&str, &str)] = &[
    // The oracle's `(msg.get("role") or msg.get("from"))` falls through on an
    // EMPTY role string; the native `role.or(from)` does not (Some("") wins),
    // so the human marker is missed and the first-message fallback selects
    // the preceding assistant decoy.
    (
        "single_empty_role_decoy_precedes",
        r#"[{"turns":[{"texts":[["decoy"]],"max_tokens":null,"image_count":0}]}]"#,
    ),
    // The oracle filters participating ShareGPT roles and drops OpenAI
    // `system` messages before walking adjacency. The native pair walk
    // skips those non-participating messages too, so the stranger/system
    // cases compare directly against the oracle conversations.
    // Without a tokenizer, the oracle skips validation and admits a pair
    // with `max_tokens: None`; native CLI composition always tokenizes
    // multi-turn pairs, so the two-token prompt fails the default budget.
    // This discrepancy is unreachable through native CLI configuration.
    ("multi_no_tokenizer_skips_validation", "[]"),
];

/// Fixed case inventory the fixture must carry exactly, in order; the
/// disposition-coverage check compares against this list — never against
/// names read back from the fixture.
const EXPECTED_CASES: &[&str] = &[
    "single_first_user_role",
    "single_first_human_from",
    "single_no_role_fallback_first",
    "single_empty_role_falls_through_to_from",
    "single_list_of_lists_wrapped",
    "single_image_token_stripped",
    "single_image_only_content_row_skipped",
    "single_nonstring_content_row_skipped",
    "single_empty_messages_row_skipped",
    "single_missing_column_row_skipped",
    "single_system_then_user",
    "single_assistant_first_picks_user",
    "single_empty_role_decoy_precedes",
    "single_image_attached_first_turn",
    "multi_image_first_turn_only",
    "multi_openai_two_pairs",
    "multi_sharegpt_two_pairs",
    "multi_sharegpt_stranger_between_pairs",
    "multi_openai_system_between_pairs",
    "multi_odd_trailing_dropped",
    "multi_empty_text_pair_row_skipped",
    "multi_no_pairs_row_skipped",
    "multi_tok_short_prompt_row_skipped",
    "multi_tok_valid_pair_max_tokens",
    "multi_tok_no_osl_short_completion_row_skipped",
    "multi_tok_osl_set_short_completion_admitted",
    "multi_no_tokenizer_skips_validation",
];

#[derive(Debug, Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    rows: Vec<Value>,
    config: CaseConfig,
    conversations: Vec<GoldenConversation>,
}

#[derive(Debug, Deserialize)]
struct CaseConfig {
    conversation_column: String,
    message_content_key: String,
    image_column: Option<String>,
    multi_turn: bool,
    with_osl: bool,
}

#[derive(Debug, Deserialize, PartialEq, serde::Serialize)]
struct GoldenConversation {
    turns: Vec<GoldenTurn>,
}

#[derive(Debug, Deserialize, PartialEq, serde::Serialize)]
struct GoldenTurn {
    texts: Vec<Vec<String>>,
    max_tokens: Option<u32>,
    image_count: usize,
}

/// The oracle's whitespace-stub tokenizer: one token per word.
struct WhitespaceTokenizer;

#[expect(
    clippy::unimplemented,
    reason = "test-only tokenizer double; decode is never called"
)]
impl TextTokenizer for WhitespaceTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok(text.split_whitespace().map(|_| 0).collect())
    }

    fn encode_batch(&self, texts: &[&str]) -> TokenizerResult<Vec<Vec<u32>>> {
        texts.iter().map(|text| self.encode(text)).collect()
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        unimplemented!("decode is not used by the golden consumer")
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "whitespace-stub"
    }
}

fn turn_projection(dataset: &Dataset, turn: &Turn) -> GoldenTurn {
    let mut texts: Vec<Vec<String>> = Vec::new();
    let mut image_count = 0usize;
    for group in &turn.content {
        let mut group_texts = Vec::new();
        for handle in &group.handles {
            let node = dataset
                .segments()
                .node(*handle)
                .expect("turn handle resolves in the segment store");
            match group.kind {
                aiperf_core::segment_store::MediaKind::Text => group_texts.push(
                    String::from_utf8(
                        dataset
                            .segments()
                            .bytes(node.bytes.expect("text segment carries bytes"))
                            .expect("segment bytes resolve")
                            .to_vec(),
                    )
                    .expect("text segment is utf-8"),
                ),
                aiperf_core::segment_store::MediaKind::Image => image_count += 1,
                _ => {}
            }
        }
        if group.kind == aiperf_core::segment_store::MediaKind::Text {
            texts.push(group_texts);
        }
    }
    GoldenTurn {
        texts,
        max_tokens: turn.max_tokens,
        image_count,
    }
}

async fn run_case(case: &Case) -> Vec<GoldenConversation> {
    run_rows(&case.rows, &case.config).await
}

async fn run_rows(rows: &[Value], config: &CaseConfig) -> Vec<GoldenConversation> {
    let mut options = Map::new();
    options.insert(
        "conversation_column".into(),
        Value::String(config.conversation_column.clone()),
    );
    if config.message_content_key != "content" {
        options.insert(
            "message_content_key".into(),
            Value::String(config.message_content_key.clone()),
        );
    }
    if config.multi_turn {
        options.insert("multi_turn".into(), Value::Bool(true));
    }
    if let Some(column) = &config.image_column {
        options.insert("image_column".into(), Value::String(column.clone()));
    }
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(5)));
    compose.format_options = options;
    if config.with_osl {
        // An authored output-length distribution skips the min-output check,
        // mirroring the oracle's output_tokens_mean-is-set gate.
        compose.output_length_distribution = Some(SamplingDistribution::Fixed(
            FixedDistribution::new(64.0).expect("fixed distribution"),
        ));
    }
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(HfConversationDatasetLoader),
            Arc::new(HfConversationComposer),
        ))
        .expect("register hf_conversation");
    let dataset = registry
        .build_dataset(
            Some("hf_conversation"),
            &LoadConfig::new(DatasetSource::Inline(Value::Array(rows.to_vec()))),
            &compose,
            &WhitespaceTokenizer,
        )
        .await
        .expect("dataset builds");
    dataset
        .conversations()
        .iter()
        .map(|conversation| GoldenConversation {
            turns: conversation
                .turns
                .iter()
                .map(|turn| turn_projection(&dataset, turn))
                .collect(),
        })
        .collect()
}

fn disposition(case_name: &str) -> Option<&'static str> {
    NATIVE_DISPOSITIONS
        .iter()
        .find(|(name, _)| *name == case_name)
        .map(|(_, expected)| *expected)
}

/// Native regression beyond the captured golden inventory: exercise loading,
/// composition, completion budgets and materialized segment text for the
/// oracle's empty-ShareGPT fallback (`hf_conversation.py`, pinned ai-dynamo/aiperf @ 62510dc2b).
#[tokio::test]
async fn hf_conversation_mixed_roles_materialize_the_fallback_pair() {
    for content_key in ["content", "value"] {
        let row = serde_json::json!({"messages": [
            {"from": "human", (content_key): "orphaned human prompt here"},
            {"role": "user", (content_key): "the fallback prompt survives"},
            {"role": "system", (content_key): "do not pair this"},
            {"role": "assistant", (content_key): "the fallback answer survives"}
        ]});
        let case = Case {
            name: format!("mixed_roles_{content_key}"),
            rows: vec![row],
            config: CaseConfig {
                conversation_column: "messages".into(),
                message_content_key: content_key.into(),
                image_column: None,
                multi_turn: true,
                with_osl: false,
            },
            conversations: vec![],
        };
        assert_eq!(
            run_case(&case).await,
            vec![GoldenConversation {
                turns: vec![GoldenTurn {
                    texts: vec![vec!["the fallback prompt survives".into()]],
                    max_tokens: Some(4),
                    image_count: 0,
                }],
            }],
            "configured content key {content_key}"
        );
    }
}

#[tokio::test]
async fn hf_conversation_matches_oracle_goldens() {
    let golden: Golden = serde_json::from_str(GOLDEN).expect("golden parses");
    let actual: Vec<&str> = golden.cases.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(actual, EXPECTED_CASES, "case inventory drifted");

    let mut dispositioned = Vec::new();
    for case in &golden.cases {
        let context = || format!("case `{}`", case.name);
        let native = run_case(case).await;
        match disposition(&case.name) {
            Some(expected_json) => {
                dispositioned.push(case.name.as_str());
                let expected: Value =
                    serde_json::from_str(expected_json).expect("disposition JSON parses");
                assert_eq!(
                    serde_json::to_value(&native).expect("native outcome serializes"),
                    expected,
                    "{}: dispositioned native outcome",
                    context()
                );
                assert_ne!(
                    native,
                    case.conversations,
                    "{}: a dispositioned case must not accidentally match the oracle",
                    context()
                );
            }
            None => assert_eq!(
                native,
                case.conversations,
                "{}: outcome mismatch",
                context()
            ),
        }
    }
    let expected: BTreeSet<&str> = NATIVE_DISPOSITIONS
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| EXPECTED_CASES.contains(name))
        .collect();
    let exercised: BTreeSet<&str> = dispositioned.iter().copied().collect();
    assert_eq!(
        dispositioned.len(),
        exercised.len(),
        "a disposition was exercised more than once"
    );
    assert_eq!(
        exercised, expected,
        "every disposition must be exercised exactly once"
    );
}

/// Hand-derived native regression, not an oracle capture. The pinned Python
/// filters non-ShareGPT messages before pairing; the original prompt, rather
/// than the intervening OpenAI user text, must reach the segment store.
#[tokio::test]
async fn multi_turn_filtered_sharegpt_pair_keeps_its_prompt_and_budget() {
    for content_key in ["content", "value"] {
        let rows = vec![json!({"messages": [
            {"from": "human", "role": "user", (content_key): "turn one asks here"},
            {"role": "user", (content_key): "turn two asks here"},
            {"from": "gpt", "role": "assistant", (content_key): "answer one here now"}
        ]})];
        let config = CaseConfig {
            conversation_column: "messages".into(),
            message_content_key: content_key.into(),
            image_column: None,
            multi_turn: true,
            with_osl: false,
        };
        assert_eq!(
            run_rows(&rows, &config).await,
            vec![GoldenConversation {
                turns: vec![GoldenTurn {
                    texts: vec![vec!["turn one asks here".into()]],
                    max_tokens: Some(4),
                    image_count: 0,
                }],
            }],
            "configured content key {content_key}"
        );
    }
}

/// Hand-derived regression, not an oracle capture. The behavior reference is
/// ai-dynamo/aiperf @ 62510dc2b (HF conversation-loader behavior).
/// An unpaired `from=[gpt,human]` sequence falls back to the OpenAI pair, and
/// the completion budget counts that pair's four-word reply. This case is
/// not part of the captured fixture and makes no capture claim.
#[tokio::test]
async fn multi_turn_falls_back_to_openai_roles_when_sharegpt_pairing_is_empty() {
    for content_key in ["content", "value"] {
        let rows = vec![json!({"messages": [
            {"from": "gpt", "role": "user", (content_key): "user turn one here"},
            {"from": "human", "role": "assistant", (content_key): "answer one here now"}
        ]})];
        let config = CaseConfig {
            conversation_column: "messages".into(),
            message_content_key: content_key.into(),
            image_column: None,
            multi_turn: true,
            with_osl: true,
        };
        assert_eq!(
            run_rows(&rows, &config).await,
            vec![GoldenConversation {
                turns: vec![GoldenTurn {
                    texts: vec![vec!["user turn one here".into()]],
                    max_tokens: Some(4),
                    image_count: 0,
                }],
            }],
            "hand-derived fallback projection for content key {content_key}"
        );
    }
}
