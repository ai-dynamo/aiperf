// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The component census of the shipped `aiperf` distribution.
//!
//! Every category the application registry publishes — endpoints, transports,
//! workloads, exporters, dataset formats, samplers — is read from the registry
//! production composes ([`NativeAIPerfRegistryFactory`], the factory
//! `plugins.rs` and the `--execute-v2` child build) and compared as an exact
//! set against a literal inventory authored in this file. The expected side is
//! never derived from a linked declaration slice or a second build of the
//! factory: a provider missing from both the registry and such a derived
//! source would otherwise pass silently. An id that appears without being
//! declared, a declared id that stops being registered, or a category that
//! registers nothing fails this file rather than surfacing as a run-time
//! "unknown component" much later.
//!
//! Feature coverage: this test binary links the `aiperf` crate with the
//! features of the invoking build. The `default` and `full` feature sets
//! compose the same census — `full` differs only by `streaming-s3`, which adds
//! a streaming source, not an id in any category censused here — so one test
//! covers both. Ids that a narrower or test-only build does change are gated
//! below on the same Cargo feature that gates their registration, so a lean
//! (`--no-default-features`) or `--all-features` run is still an exact census.

use std::sync::Arc;

use aiperf::host::accuracy_native::NativeAIPerfRegistryFactory;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use aiperf_engine::runtime::extensions::{AIPerfRegistry, AIPerfRegistryFactory};
use aiperf_workloads::dataset::{Dataset, ResidentDatasetView, model::ConversationContextMode};

fn empty_resident_view() -> ResidentDatasetView {
    ResidentDatasetView::full(Arc::new(
        Dataset::new(
            Vec::new(),
            Arc::new(LayeredSegmentStore::default()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::DeltasWithoutResponses,
        )
        .expect("an empty dataset is valid"),
    ))
}

/// Endpoint dialects. Feature-invariant apart from the test-only retention
/// fixture endpoint.
const ENDPOINT_CENSUS: &[&str] = &[
    "audio_transcription",
    "chat",
    "chat_embeddings",
    "cohere_rankings",
    "completions",
    "embeddings",
    "hf_tei_rankings",
    "huggingface_generate",
    "image_edit",
    "image_generation",
    "image_retrieval",
    "kserve_chat",
    "kserve_completions",
    "kserve_embeddings",
    "kserve_v1_predict",
    "kserve_v2_embeddings",
    "kserve_v2_images",
    "kserve_v2_infer",
    "kserve_v2_rankings",
    "kserve_v2_vlm",
    "messages",
    "nim_embeddings",
    "nim_rankings",
    "nvext_token_data",
    "ollama_chat",
    "ollama_embed",
    "ollama_embeddings",
    "ollama_generate",
    "raw",
    "realtime",
    "responses",
    "riva_analyze_entities",
    "riva_analyze_intent",
    "riva_asr",
    "riva_natural_query",
    "riva_punctuate_text",
    "riva_text_classify",
    "riva_token_classify",
    "riva_transform_text",
    "riva_tts",
    "sglang_generate",
    "solido_rag",
    "template",
    "video_generation",
    "vllm_generate",
];

fn expected_endpoints() -> Vec<&'static str> {
    let mut expected = ENDPOINT_CENSUS.to_vec();
    #[cfg(feature = "declaration-retention-fixture")]
    expected.push("retention_fixture");
    // The binary's dev-dependency enables core's `grpc-sglang`, so the two
    // SGLang runtime endpoints are registered in every test build of this
    // crate, including `--no-default-features`; they are expected
    // unconditionally here. `vllm_grpc_generate` needs `grpc-vllm`, which only
    // the binary's `grpc` feature selects.
    expected.extend([
        "sglang_runtime_v1_generate",
        "sglang_runtime_v1_text_generate",
    ]);
    #[cfg(feature = "grpc")]
    expected.push("vllm_grpc_generate");
    expected
}

/// Transports registered in every build. `sagemaker` is the always-registered
/// HTTP overlay transport.
const TRANSPORT_CENSUS: &[&str] = &["dry_run", "http", "sagemaker"];

fn expected_transports() -> Vec<&'static str> {
    #[cfg_attr(
        not(any(feature = "grpc", feature = "websocket")),
        expect(unused_mut, reason = "only grpc/websocket builds append a transport")
    )]
    let mut expected = TRANSPORT_CENSUS.to_vec();
    #[cfg(feature = "grpc")]
    expected.push("grpc");
    #[cfg(feature = "websocket")]
    expected.push("websocket");
    expected
}

/// Workloads: the engine's startup bundle (`scheduled`, `graph`) plus the
/// run-authority workloads the production factory layers on (`agent`,
/// `static_accuracy`). The builtin factory alone omits the latter two.
const WORKLOAD_CENSUS: &[&str] = &["agent", "graph", "scheduled", "static_accuracy"];

fn expected_workloads() -> Vec<&'static str> {
    #[cfg_attr(
        not(feature = "streaming"),
        expect(unused_mut, reason = "only the streaming build appends a workload")
    )]
    let mut expected = WORKLOAD_CENSUS.to_vec();
    #[cfg(feature = "streaming")]
    expected.push("shadow_replay");
    expected
}

/// Exporters. The `mlflow`/`wandb` uploaders are forwarded unconditionally by
/// this crate's `aiperf-engine` dependency.
const EXPORTER_CENSUS: &[&str] = &[
    "accuracy_csv",
    "accuracy_jsonl",
    "console_txt",
    "genai_perf_v1",
    "mlflow",
    "server_metrics",
    "server_metrics_parquet",
    "timeslice",
    "wandb",
];

/// Dataset formats resolvable by explicit name.
const DATASET_FORMAT_CENSUS: &[&str] = &[
    "accuracy",
    "bailian_trace",
    "baseten_trace",
    "burst_gpt_trace",
    "exgentic",
    "exgentic_v2",
    "h_cua_perf",
    "hf",
    "hf_asr",
    "hf_conversation",
    "hf_instruction_response",
    "inputs_json",
    "mmvu",
    "mooncake_hf",
    "mooncake_trace",
    "mt_bench",
    "multi_turn",
    "random_pool",
    "raw_payload",
    "sagemaker_data_capture",
    "sharegpt",
    "single_turn",
    "spec_bench",
    "speed_bench",
    "speed_bench_qualitative",
    "speed_bench_throughput_100k",
    "speed_bench_throughput_16k",
    "speed_bench_throughput_1k",
    "speed_bench_throughput_2k",
    "speed_bench_throughput_32k",
    "speed_bench_throughput_8k",
    "synthetic",
    "synthetic_rankings",
];

/// Conversation sampling strategies.
const SAMPLER_CENSUS: &[&str] = &["random", "sequential", "shuffle"];

fn production_registry() -> AIPerfRegistry {
    NativeAIPerfRegistryFactory
        .build()
        .expect("the production registry composes")
}

/// Sorted, deduplicated view of `ids` for set comparison.
fn sorted(ids: impl IntoIterator<Item = impl AsRef<str>>) -> Vec<String> {
    let mut sorted: Vec<String> = ids
        .into_iter()
        .map(|id| id.as_ref().to_string())
        .collect::<Vec<_>>();
    sorted.sort();
    sorted.dedup();
    sorted
}

/// Compare a registered category with its literal inventory, naming every
/// drift. An empty inventory or an empty registered category is itself a
/// failure, so a census can never pass vacuously.
fn census_drift(category: &str, actual: &[String], expected: &[&str]) -> Result<(), String> {
    if expected.is_empty() {
        return Err(format!("{category} census declares no ids"));
    }
    if actual.is_empty() {
        return Err(format!(
            "{category} census: the production registry registers nothing"
        ));
    }
    let missing: Vec<&str> = expected
        .iter()
        .copied()
        .filter(|id| !actual.iter().any(|found| found == id))
        .collect();
    let undeclared: Vec<&str> = actual
        .iter()
        .map(String::as_str)
        .filter(|id| !expected.contains(id))
        .collect();
    if missing.is_empty() && undeclared.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{category} census drift: declared but not registered {missing:?}; \
         registered but not declared {undeclared:?} (add an intentional \
         component here); registered: {actual:?}"
    ))
}

fn assert_census(category: &str, actual: &[String], expected: &[&str]) {
    if let Err(drift) = census_drift(category, actual, expected) {
        panic!("{drift}");
    }
}

fn registered_transports(registry: &AIPerfRegistry) -> Vec<String> {
    sorted(
        registry
            .transport_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id),
    )
}

#[test]
fn endpoint_census_is_exact() {
    let registry = production_registry();
    let actual = sorted(
        registry
            .endpoints()
            .canonical_ids()
            .map(|id| id.as_str().to_string()),
    );
    assert_census("endpoint", &actual, &expected_endpoints());
}

#[test]
fn transport_census_is_exact() {
    let registry = production_registry();
    assert_census(
        "transport",
        &registered_transports(&registry),
        &expected_transports(),
    );
}

#[test]
fn workload_census_is_exact() {
    let registry = production_registry();
    let actual = sorted(
        registry
            .workload_descriptors()
            .into_iter()
            .map(|descriptor| descriptor.id),
    );
    assert_census("workload", &actual, &expected_workloads());
}

#[test]
fn exporter_census_is_exact() {
    let registry = production_registry();
    let actual = sorted(registry.exporters().names());
    assert_census("exporter", &actual, EXPORTER_CENSUS);
}

#[test]
fn dataset_format_census_is_exact_and_an_undeclared_format_does_not_resolve() {
    let registry = production_registry();
    let formats = registry.dataset_formats();
    assert_census(
        "dataset format",
        &sorted(formats.names()),
        DATASET_FORMAT_CENSUS,
    );
    for name in DATASET_FORMAT_CENSUS {
        assert!(
            formats.get(name).is_ok(),
            "dataset format {name:?} must resolve by explicit name"
        );
    }
    assert!(
        formats.get("definitely_not_a_dataset_format").is_err(),
        "an unregistered dataset format must fail closed"
    );
}

#[test]
fn sampler_census_is_exact_and_an_undeclared_sampler_is_refused_by_name() {
    let registry = production_registry();
    let samplers = registry.samplers();
    assert_census("sampler", &sorted(samplers.names()), SAMPLER_CENSUS);
    // The refusal a mistyped `--sampler` takes names every registered strategy.
    let error = match samplers.create(
        "definitely_not_a_sampler",
        &empty_resident_view(),
        RngRoot(Some(7)),
    ) {
        Ok(_) => panic!("an unregistered sampler must fail closed"),
        Err(error) => error.to_string(),
    };
    for name in SAMPLER_CENSUS {
        assert!(
            error.contains(name),
            "sampler refusal must name {name:?}; it said: {error}"
        );
    }
}

/// Negative control: a known provider missing from the production registry
/// fails the census and is named.
///
/// The registry has no removal hook, so the omission is applied to the ids
/// read from the real production registry: `http` is dropped from the
/// registered transports exactly as a lost registration would drop it.
#[test]
fn census_fails_naming_a_known_provider_missing_from_the_registry() {
    let registry = production_registry();
    let mut actual = registered_transports(&registry);
    let before = actual.len();
    actual.retain(|id| id != "http");
    assert_eq!(
        actual.len() + 1,
        before,
        "the control needs `http` registered to remove it"
    );
    let drift = census_drift("transport", &actual, &expected_transports())
        .expect_err("a registry missing `http` must fail the census");
    assert!(
        drift.contains("declared but not registered [\"http\"]"),
        "the drift must name the missing provider: {drift}"
    );
}

/// Negative control: an inventory that omits a registered provider fails the
/// census and names the undeclared id, so a deliberately short expected list
/// cannot pass.
#[test]
fn census_fails_naming_a_registered_provider_missing_from_the_inventory() {
    let registry = production_registry();
    let short: Vec<&str> = expected_transports()
        .into_iter()
        .filter(|id| *id != "sagemaker")
        .collect();
    let drift = census_drift("transport", &registered_transports(&registry), &short)
        .expect_err("an inventory omitting `sagemaker` must fail the census");
    assert!(
        drift.contains("registered but not declared [\"sagemaker\"]"),
        "the drift must name the undeclared provider: {drift}"
    );
}

/// Negative control: neither an empty registered category nor an empty
/// inventory passes vacuously.
#[test]
fn census_fails_when_either_side_is_empty() {
    let empty_actual = census_drift("transport", &[], &expected_transports())
        .expect_err("an empty registered category must fail the census");
    assert!(empty_actual.contains("registers nothing"), "{empty_actual}");
    let empty_expected = census_drift("transport", &["http".to_string()], &[])
        .expect_err("an empty inventory must fail the census");
    assert!(
        empty_expected.contains("declares no ids"),
        "{empty_expected}"
    );
}
