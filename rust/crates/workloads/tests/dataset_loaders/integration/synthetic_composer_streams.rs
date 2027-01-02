// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-captured synthetic-composer stream-routing goldens.
//!
//! `fixtures/synthetic_composer_streams_oracle_62510dc2b.json` is captured by
//! a generator script that drives the pinned oracle's real
//! `SyntheticDatasetComposer` (ai-dynamo/aiperf @
//! 62510dc2b; every consumed oracle module is byte-identical at the synthetic
//! goldens pin f35146396f34) with the process RNG manager seeded per case
//! exactly as production bootstrap does. The corpus pins the stream routing
//! the fixed/normal synthetic goldens cannot see:
//!
//! - `coding_prefix_pool`: the coding corpus builds its pool off the run seed
//!   and samples windows, ISL draws, and prefix selections on the
//!   `dataset.coding_content.*` streams.
//! - `sequence_distribution_pairs`: multi-pair sampling on
//!   `models.sequence.distribution`.
//! - `random_range_live_sonnet` / `random_range_preseed_fallback`:
//!   `random_range_ratio` preseeds only the RANDOM corpus; every other draw —
//!   and every turn past the preseed cache — live-draws on the derived
//!   `models.range_ratio.distribution` PCG64 stream.

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::rng::{
    RngRoot, SamplingDistribution, SequenceLengthDistribution, SequenceLengthPair,
};
use aiperf_core::segment_store::segment::{ContentMetadata, MediaKind};
use aiperf_core::tokenizers::TiktokenEncoding;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::model::Turn;
use aiperf_workloads::dataset::synthesis::CorpusPromptGeneratorFactory;
use aiperf_workloads::dataset::synthesis::generator::{
    SyntheticDatasetConfig, SyntheticPrefixConfig, SyntheticPromptConfig,
};
use aiperf_workloads::dataset::synthesis::random_range::{
    RandomRangeDraws, RandomRangePlan, RandomRangeRatio,
};
use aiperf_workloads::dataset::{Dataset, DatasetSource, LoadConfig};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

const GOLDENS: &str = include_str!("../fixtures/synthetic_composer_streams_oracle_62510dc2b.json");

// Capture provenance, independent of the live grader protocol identity. The
// generator's provenance gate enforces it oracle-side, and this assert keeps
// a hand-edited or mis-regenerated corpus from slipping through Rust-side.
const FIXTURE_CAPTURE_REVISION: &str = "62510dc2b2d86a2d7a07be1a4eacdefb03369f89";

#[derive(Deserialize)]
struct Goldens {
    version: u32,
    oracle: OracleRef,
    tokenizer: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct OracleRef {
    repository: String,
    revision: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    seed: u64,
    config: CaseConfig,
    expect: Expect,
}

#[derive(Deserialize)]
struct CaseConfig {
    entries: usize,
    turns: Dist,
    prompts: Prompts,
    corpus: Option<String>,
    prefix: Option<Prefix>,
    sequence_distribution: Option<String>,
    random_range_ratio: Option<f64>,
}

#[derive(Deserialize)]
struct Dist {
    kind: String,
    mean: f64,
    stddev: f64,
}

#[derive(Deserialize)]
struct Prompts {
    isl: Dist,
    osl: Option<Dist>,
}

#[derive(Deserialize)]
struct Prefix {
    pool_size: usize,
    length: usize,
}

#[derive(Deserialize)]
struct Expect {
    conversations: Vec<ConversationG>,
}

#[derive(Deserialize)]
struct ConversationG {
    session_id: String,
    turns: Vec<TurnG>,
}

#[derive(Deserialize)]
struct TurnG {
    max_tokens: Option<u32>,
    input_tokens: u64,
    texts: Vec<String>,
}

fn dist(value: &Dist) -> SamplingDistribution {
    match value.kind.as_str() {
        "fixed" => SamplingDistribution::fixed(value.mean),
        "normal" => SamplingDistribution::normal(value.mean, value.stddev),
        other => panic!("unknown distribution kind {other:?}"),
    }
    .expect("corpus distributions are valid")
}

fn resolve_text(
    dataset: &Dataset,
    handle: aiperf_core::model::exchange::endpoint::Handle,
) -> String {
    match dataset
        .segments()
        .required_node(handle)
        .expect("handle resolves")
        .metadata
    {
        ContentMetadata::Text { .. } => String::from_utf8(
            dataset
                .segments()
                .bytes(dataset.segments().view(handle).unwrap())
                .unwrap()
                .to_vec(),
        )
        .expect("text is UTF-8"),
        other => panic!("expected a text payload, got {other:?}"),
    }
}

fn turn_texts(dataset: &Dataset, turn: &Turn) -> Vec<String> {
    turn.content
        .iter()
        .filter(|group| group.kind == MediaKind::Text)
        .flat_map(|group| {
            group
                .handles
                .iter()
                .map(|handle| resolve_text(dataset, *handle))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Parse the oracle's `"64,8:30;128,16:35"` sequence-distribution syntax.
fn sequence_length_distribution(spec: &str) -> SequenceLengthDistribution {
    let pairs = spec
        .split(';')
        .map(|entry| {
            let (lengths, probability) = entry
                .rsplit_once(':')
                .expect("sequence distribution entry carries a probability");
            let (isl, osl) = lengths
                .split_once(',')
                .expect("sequence distribution entry carries an ISL/OSL pair");
            SequenceLengthPair::new(
                isl.parse().expect("integer ISL"),
                osl.parse().expect("integer OSL"),
                probability.parse().expect("numeric probability"),
            )
            .expect("valid pair")
        })
        .collect();
    SequenceLengthDistribution::new(pairs).expect("valid distribution")
}

async fn compose_case(case: &Case, tokenizer: &TiktokenTokenizer) -> Dataset {
    let registry = LoaderRegistry::with_core_formats().expect("core formats register");
    let load = LoadConfig::new(DatasetSource::Inline(json!({"__aiperf_synthetic": true})));
    let mut compose = ComposeConfig::new("test-model", RngRoot::new(Some(case.seed)));
    compose.synthetic_config = Some(SyntheticDatasetConfig {
        entries: case.config.entries,
        turns: dist(&case.config.turns),
        turn_delay_ms: SamplingDistribution::fixed(0.0).unwrap(),
        turn_delay_ratio: 1.0,
        prompts: Some(SyntheticPromptConfig {
            input_tokens: dist(&case.config.prompts.isl),
            ..SyntheticPromptConfig::default()
        }),
        prefixes: case.config.prefix.as_ref().map_or_else(
            SyntheticPrefixConfig::default,
            |prefix| SyntheticPrefixConfig {
                pool_size: Some(prefix.pool_size),
                prefix_tokens: Some(prefix.length),
                ..SyntheticPrefixConfig::default()
            },
        ),
        images: None,
        audio: None,
        video: None,
        rankings: None,
    });
    compose.output_length_distribution = case
        .config
        .prompts
        .osl
        .as_ref()
        .map(dist)
        .filter(|value| value.expected_value() > 0.0);
    match case.config.corpus.as_deref() {
        Some("coding") => {
            compose.prompt_generator = Arc::new(CorpusPromptGeneratorFactory::coding());
        }
        Some("random") => {
            let ratio = RandomRangeRatio::same(
                case.config
                    .random_range_ratio
                    .expect("random corpus cases set random_range_ratio"),
            )
            .expect("valid ratio");
            let plan = RandomRangePlan::new(
                aiperf_core::config::model::random_range::RandomCorpusStyle::Vllm,
                case.config.prompts.isl.mean as i64,
                case.config
                    .prompts
                    .osl
                    .as_ref()
                    .expect("random corpus cases set osl")
                    .mean as i64,
                ratio,
                tokenizer.num_special_tokens_to_add() as i64,
            )
            .expect("valid range plan");
            let seeded = plan
                .preseed(
                    case.config.entries,
                    case.seed,
                    tokenizer.vocab_size().expect("tokenizer vocabulary"),
                    None,
                )
                .expect("preseed");
            compose.prompt_generator = Arc::new(
                CorpusPromptGeneratorFactory::random_reference_plan(seeded.clone()),
            );
            compose.random_range_plan = Some(RandomRangeDraws::Preseeded(seeded));
        }
        _ => {}
    }
    // Non-RANDOM corpora take the live-draw path: no preseed, every turn on
    // the derived `models.range_ratio.distribution` stream.
    if let Some(ratio) = case.config.random_range_ratio
        && case.config.corpus.as_deref() != Some("random")
    {
        let plan = RandomRangePlan::new(
            aiperf_core::config::model::random_range::RandomCorpusStyle::Vllm,
            case.config.prompts.isl.mean as i64,
            case.config
                .prompts
                .osl
                .as_ref()
                .expect("range-ratio cases set osl")
                .mean as i64,
            RandomRangeRatio::same(ratio).expect("valid ratio"),
            tokenizer.num_special_tokens_to_add() as i64,
        )
        .expect("valid range plan");
        compose.random_range_plan = Some(RandomRangeDraws::Live(plan));
    }
    if let Some(spec) = &case.config.sequence_distribution {
        compose.sequence_length_distribution = Some(sequence_length_distribution(spec));
    }
    registry
        .build_dataset(Some("synthetic"), &load, &compose, tokenizer)
        .await
        .unwrap_or_else(|error| panic!("{}: build_dataset: {error}", case.name))
}

#[tokio::test]
async fn synthetic_composer_streams_replay() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(module_path!(), "::synthetic_composer_streams_replay"),
        &[("AIPERF_RNG_BACKEND", None)],
    ) {
        return;
    }

    // The OnceLock backend read happens on first generator construction;
    // setting it here, before anything else runs in this binary, is safe.
    // Cleared, not set: the goldens prove the shipped default backend.
    unsafe { std::env::remove_var("AIPERF_RNG_BACKEND") };

    let goldens: Goldens = serde_json::from_str(GOLDENS).expect("corpus parses");
    assert_eq!(goldens.version, 1);
    assert_eq!(goldens.oracle.repository, "ai-dynamo/aiperf");
    assert_eq!(goldens.oracle.revision, FIXTURE_CAPTURE_REVISION);
    assert_eq!(goldens.tokenizer, "cl100k_base");

    let tokenizer = TiktokenTokenizer::new(TiktokenEncoding::Cl100kBase);
    for case in &goldens.cases {
        let dataset = compose_case(case, &tokenizer).await;
        let expected = &case.expect.conversations;
        let actual = dataset.conversations();
        assert_eq!(
            actual.len(),
            expected.len(),
            "{}: conversation count",
            case.name
        );
        for (conv, want) in actual.iter().zip(expected) {
            let ctx = format!("{}/{}", case.name, want.session_id);
            assert_eq!(
                conv.session_id.as_str(),
                want.session_id,
                "{ctx}: session id"
            );
            assert_eq!(conv.turns.len(), want.turns.len(), "{ctx}: turn count");
            for (index, (turn, want_turn)) in conv.turns.iter().zip(&want.turns).enumerate() {
                let turn_ctx = format!("{ctx}/turn{index}");
                assert_eq!(
                    turn.max_tokens, want_turn.max_tokens,
                    "{turn_ctx}: max_tokens"
                );
                assert_eq!(
                    turn.input_tokens,
                    Some(want_turn.input_tokens),
                    "{turn_ctx}: input_tokens"
                );
                assert_eq!(
                    turn_texts(&dataset, turn),
                    want_turn.texts,
                    "{turn_ctx}: texts"
                );
            }
        }
    }
}
