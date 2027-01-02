// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-faithful cold-resolution receipt for the public 100K low-entropy tier.
//!
//! Unlike the synthetic LiveCodeBench prefetch control, this harness reads the
//! actual pinned SPEED-Bench rows and resolves them through the production HTTP
//! fetcher. It proves that all 28 authored TextSort placeholders are replaced by
//! the v1.1 instruction path, with no bearer token or ambient credentials.

//! Run with `cargo bench -p aiperf-workloads
//! --bench dataset_public_formats_speed_bench_live_low_tier`. Prefix `HF_HUB_OFFLINE=1
//! TRANSFORMERS_OFFLINE=1` for the explicit inherited-offline trigger control.
//!

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use aiperf_core::config::model::speed_bench::{SPEED_BENCH_DATASET, SPEED_BENCH_REVISION};
use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::fetch::{DatasetFetcher, HttpDatasetFetcher};
use aiperf_workloads::dataset::huggingface::load_public_rows;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig, RawRow, TypedRowPayload};
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::public_formats::BuiltinPublicDatasetFormats;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PLACEHOLDER: &str =
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH";
const TEXTSORT_SOURCE: &str = "AdaLEval/textsort";
const TEXTSORT_V11_INSTRUCTION: &str = "write the all the parts in the correct order";
const PUBLIC_HF_ENDPOINT: &str = "https://huggingface.co";
const GYM_VENDOR_SHA256: &str = "640de89c585d6e7a7ad8a5e09ef3621c3471e459e992848d1387f43d7e47ec8a";
const GYM_EXPECTATIONS_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/benches/dataset_public_formats/fixtures/speed_bench/throughput_100k_low_textsort_gym.json"
);

fn main() {
    let cache_directory = tempfile::tempdir().expect("create the cold SPEED-Bench cache directory");
    let hf_home = cache_directory.path().join("hf-home");
    let hf_hub_cache = hf_home.join("hub");
    assert!(!hf_home.exists(), "the placeholder cache must start cold");
    // SAFETY: this bench is single-threaded and fixes every cache, endpoint,
    // and credential input before constructing the fetcher or load config.
    unsafe {
        std::env::set_var("AIPERF_DATASET_CACHE_DIR", cache_directory.path());
        std::env::set_var("HF_HOME", &hf_home);
        std::env::set_var("HF_HUB_CACHE", &hf_hub_cache);
        std::env::set_var("HF_ENDPOINT", PUBLIC_HF_ENDPOINT);
        std::env::remove_var("HF_TOKEN");
        std::env::remove_var("HF_HUB_TOKEN");
        std::env::remove_var("HUGGING_FACE_HUB_TOKEN");
        std::env::remove_var("HF_TOKEN_PATH");
        std::env::remove_var("HF_HUB_OFFLINE");
        std::env::remove_var("TRANSFORMERS_OFFLINE");
    }
    assert!(std::env::var_os("HF_TOKEN_PATH").is_none());
    assert!(std::env::var_os("HF_HUB_OFFLINE").is_none());
    assert!(std::env::var_os("TRANSFORMERS_OFFLINE").is_none());
    let fetcher = Arc::new(
        HttpDatasetFetcher::new(cache_directory.path().join("http")).with_trust_env(false),
    );
    let fetcher_for_config: Arc<dyn DatasetFetcher> = fetcher.clone();
    let mut load_config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: SPEED_BENCH_DATASET.to_string(),
        config: "throughput_100k".to_string(),
        split: "test".to_string(),
        max_rows: None,
        revision: Some(SPEED_BENCH_REVISION.to_string()),
    });
    let constructor_hf_token_resolved = load_config.bearer_token.is_some();
    assert!(
        !constructor_hf_token_resolved,
        "the isolated environment must resolve no HF credential"
    );
    load_config.fetcher = fetcher_for_config;
    load_config.bearer_token = None;
    load_config
        .options
        .insert("category".into(), json!("low_entropy"));

    let (expectations, expected_aggregate) = gym_expectations();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build the current-thread runtime");
    let authored = runtime
        .block_on(load_public_rows(&load_config))
        .expect("load the actual pinned SPEED-Bench placeholder rows");
    let (textsort_ids, populated_rows, gated_rows) = authored_tally(&authored);

    let cache_path = cache_directory
        .path()
        .join("speed-bench/v1.1/throughput_100k__low_entropy.jsonl");
    assert!(
        !cache_path.exists(),
        "the resolved tier cache must start cold"
    );
    let mut registry = LoaderRegistry::new();
    BuiltinPublicDatasetFormats::apply(&mut registry).expect("register the public dataset formats");
    let registration = registry
        .get("speed_bench")
        .expect("speed_bench is registered");
    let rows = runtime
        .block_on(registration.loader.load(&load_config))
        .expect("resolve the actual public 100K low-entropy tier");
    assert_eq!(rows.len(), 128, "resolved low-tier row count");
    assert!(
        cache_path.is_file(),
        "the cold resolve must publish its tier cache"
    );

    let (textsort_rows, textsort_sha256) =
        validate_resolved_rows(&rows, &textsort_ids, &expectations, &expected_aggregate);
    println!(
        "{}",
        json!({
            "config": "throughput_100k",
            "category": "low_entropy",
            "revision": SPEED_BENCH_REVISION,
            "resolved_rows": rows.len(),
            "authored_textsort_placeholders": textsort_ids.len(),
            "resolved_textsort_rows": textsort_rows,
            "populated_rows": populated_rows,
            "gated_authored_rows": gated_rows,
            "bearer_token_configured": load_config.bearer_token.is_some(),
            "constructor_hf_token_resolved": constructor_hf_token_resolved,
            "ambient_credentials_enabled": false,
            "hf_token_path_present": std::env::var_os("HF_TOKEN_PATH").is_some(),
            "hf_hub_offline_present": std::env::var_os("HF_HUB_OFFLINE").is_some(),
            "transformers_offline_present": std::env::var_os("TRANSFORMERS_OFFLINE").is_some(),
            "hf_endpoint": PUBLIC_HF_ENDPOINT,
            "placeholder_cache_cold_before_load": true,
            "resolved_cache_cold_before_load": true,
            "resolved_cache_present_after_load": cache_path.is_file(),
            "textsort_sha256": textsort_sha256,
        })
    );
}

/// Load the independently derived Gym v1.1 per-row and aggregate expectations.
fn gym_expectations() -> (BTreeMap<String, (String, usize)>, String) {
    let encoded = std::fs::read_to_string(GYM_EXPECTATIONS_PATH)
        .expect("read independently derived Gym expectations");
    let manifest: Value = serde_json::from_str(&encoded).expect("parse Gym expectations");
    assert_eq!(
        manifest.get("vendor_sha256").and_then(Value::as_str),
        Some(GYM_VENDOR_SHA256),
        "the expectations must come from the pinned Gym resolver"
    );
    assert_eq!(
        manifest.get("revision").and_then(Value::as_str),
        Some(SPEED_BENCH_REVISION),
        "the expectations must use the pinned public rows"
    );
    let rows = manifest
        .get("rows")
        .and_then(Value::as_array)
        .expect("Gym expectation rows");
    let mut expectations = BTreeMap::new();
    for row in rows {
        let question_id = row
            .get("question_id")
            .and_then(Value::as_str)
            .expect("expected question_id")
            .to_string();
        let sha256 = row
            .get("sha256")
            .and_then(Value::as_str)
            .expect("expected SHA-256")
            .to_string();
        let token_count = row
            .get("token_count")
            .and_then(Value::as_u64)
            .expect("expected token count") as usize;
        assert!((99_999..=100_000).contains(&token_count));
        assert!(
            expectations
                .insert(question_id, (sha256, token_count))
                .is_none()
        );
    }
    assert_eq!(expectations.len(), 28, "Gym TextSort expectation count");
    let aggregate = manifest
        .get("aggregate_sha256")
        .and_then(Value::as_str)
        .expect("expected aggregate SHA-256")
        .to_string();
    (expectations, aggregate)
}

/// Tally the actual authored low-tier rows and retain the TextSort identities.
fn authored_tally(rows: &[RawRow]) -> (BTreeSet<String>, usize, usize) {
    let mut low_rows = 0;
    let mut textsort_ids = BTreeSet::new();
    let mut populated_rows = 0;
    let mut gated_rows = 0;
    for row in rows {
        let value = &row.value;
        if value.get("category").and_then(Value::as_str) != Some("low_entropy") {
            continue;
        }
        low_rows += 1;
        let source = value.get("source").and_then(Value::as_str).unwrap_or("");
        if source.contains("cais/hle") {
            gated_rows += 1;
        }
        if source.contains(TEXTSORT_SOURCE) {
            let turns = value
                .get("turns")
                .and_then(Value::as_array)
                .expect("TextSort turns array");
            assert!(
                turns
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|turn| { turn.contains(PLACEHOLDER) }),
                "every authored TextSort row must begin as a placeholder"
            );
            textsort_ids.insert(
                value
                    .get("question_id")
                    .and_then(Value::as_str)
                    .expect("TextSort question_id")
                    .to_string(),
            );
        } else {
            let turns = value
                .get("turns")
                .and_then(Value::as_array)
                .expect("populated row turns array");
            assert!(
                turns
                    .iter()
                    .filter_map(Value::as_str)
                    .all(|turn| !turn.contains(PLACEHOLDER)),
                "the 100 non-TextSort rows must already be populated"
            );
            populated_rows += 1;
        }
    }
    assert_eq!(low_rows, 128, "authored low-tier row count");
    assert_eq!(textsort_ids.len(), 28, "authored TextSort placeholders");
    assert_eq!(populated_rows, 100, "already-populated low-tier rows");
    assert_eq!(gated_rows, 0, "the public low tier must not reference HLE");
    (textsort_ids, populated_rows, gated_rows)
}

/// Inspect every resolved TextSort prompt and hash typed content, not Value::Null.
fn validate_resolved_rows(
    rows: &[RawRow],
    textsort_ids: &BTreeSet<String>,
    expectations: &BTreeMap<String, (String, usize)>,
    expected_aggregate: &str,
) -> (usize, String) {
    let tokenizer = TiktokenTokenizer::builtin();
    let mut textsort_rows = 0;
    let mut hasher = Sha256::new();
    for row in rows {
        let Some(TypedRowPayload::SpeedBench(typed)) = &row.typed else {
            panic!("every resolved SPEED-Bench row must use the typed channel");
        };
        let question_id = std::str::from_utf8(&typed.question_id).expect("UTF-8 question_id");
        assert_eq!(
            std::str::from_utf8(&typed.category).expect("UTF-8 category"),
            "low_entropy"
        );
        for message in &typed.messages {
            let content = std::str::from_utf8(&message.content).expect("UTF-8 message content");
            assert!(
                !content.contains(PLACEHOLDER),
                "resolved row {question_id} retained its placeholder"
            );
        }
        if textsort_ids.contains(question_id) {
            textsort_rows += 1;
            assert_eq!(typed.messages.len(), 1, "TextSort emits one message");
            let content =
                std::str::from_utf8(&typed.messages[0].content).expect("UTF-8 TextSort content");
            assert!(
                content.contains(TEXTSORT_V11_INSTRUCTION),
                "TextSort row {question_id} lacks the v1.1 replacement instruction"
            );
            let actual_sha256 = format!("{:x}", Sha256::digest(content.as_bytes()));
            let actual_tokens = tokenizer
                .encode(content)
                .expect("encode TextSort output")
                .len();
            let (expected_sha256, expected_tokens) = expectations
                .get(question_id)
                .expect("resolved TextSort row must have a Gym expectation");
            assert_eq!(
                &actual_sha256, expected_sha256,
                "TextSort content {question_id}"
            );
            assert_eq!(
                actual_tokens, *expected_tokens,
                "TextSort tokens {question_id}"
            );
            assert!((99_999..=100_000).contains(&actual_tokens));
            hasher.update((question_id.len() as u64).to_le_bytes());
            hasher.update(question_id.as_bytes());
            hasher.update((content.len() as u64).to_le_bytes());
            hasher.update(content.as_bytes());
        }
    }
    assert_eq!(textsort_rows, 28, "resolved TextSort row count");
    let aggregate = format!("{:x}", hasher.finalize());
    assert_eq!(
        &aggregate, expected_aggregate,
        "aggregate Gym TextSort digest"
    );
    (textsort_rows, aggregate)
}
