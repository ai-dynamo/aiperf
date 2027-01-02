// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::{ChatEndpoint, EndpointType, StatelessEndpointFactory};
use aiperf_core::registry::registry_option::ConstraintSubject;
use aiperf_core::registry::registry_option::OptionConstraint;
use aiperf_core::registry::registry_option::RegistryCategory;
use aiperf_core::registry::registry_option::RegistryConstraintSet;

use super::*;
use crate::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};

fn run(endpoint: &str, dataset: serde_json::Value, streaming: bool) -> BenchmarkRun {
    run_with_cfg(endpoint, dataset, streaming, serde_json::json!({}))
}

/// [`run`] plus extra `cfg` members, for rules that read config sections the
/// shared fixture does not carry.
fn run_with_cfg(
    endpoint: &str,
    dataset: serde_json::Value,
    streaming: bool,
    extra_cfg: serde_json::Value,
) -> BenchmarkRun {
    let mut cfg = serde_json::json!({
        "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
        "endpoint": {
            "urls": ["http://localhost:8000"],
            "type": endpoint,
            "url_strategy": "round_robin",
            "streaming": streaming,
            "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0,
            "connection_reuse": "pooled", "ssl_verify": true, "connection_limit": 2500,
            "keepalive_timeout": 300.0, "download_video_content": false,
            "polling_interval_seconds": 0.1, "extra": {}, "headers": {}, "http2": false,
            "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
            "wait_for_model_mode": "inference", "proxy_from_env": false
        },
        "transport": {"type": "http"},
        "datasets": [dataset]
    });
    cfg.as_object_mut()
        .expect("fixture cfg is an object")
        .extend(
            extra_cfg
                .as_object()
                .expect("extra cfg is an object")
                .clone(),
        );
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "registry-validation",
        "artifact_dir": "/tmp/registry-validation",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": 1,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .expect("test run decodes")
}

fn synthetic(extra: serde_json::Value) -> serde_json::Value {
    let mut dataset = serde_json::json!({"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic"});
    dataset
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    dataset
}

#[test]
fn inventory_is_sorted_unique_and_records_loaded_data_deferrals() {
    let registry = AIPerfRegistry::builtin().expect("built-ins compose");
    let inventory = RegistryOptionInventory::from_registry(&registry).unwrap();

    assert!(inventory.entries().windows(2).all(|pair| {
        let left = pair[0].constraint();
        let right = pair[1].constraint();
        (left.subject().category(), left.option(), left.rule_id())
            < (right.subject().category(), right.option(), right.rule_id())
    }));
    let rule_ids = inventory
        .entries()
        .iter()
        .map(|entry| entry.constraint().rule_id())
        .collect::<BTreeSet<_>>();
    assert_eq!(rule_ids.len(), inventory.entries().len());
    assert_eq!(inventory.deferrals().len(), 4);
    assert_eq!(inventory.category_local_rules().len(), 5);
    assert!(inventory.deferrals().iter().any(|deferral| {
        deferral.option().as_str() == "dataset.raw_token_ids"
            && deferral.rule_id().as_str() == "endpoint.raw_token_ids.loaded_data.v1"
            && deferral.requirement() == Some(CapabilityRequirement::RawTokenIds)
            && !deferral.reason().is_empty()
            && !deferral.migration_issue().is_empty()
    }));
    assert!(
        inventory
            .entries()
            .iter()
            .all(|entry| entry.constraint().option().as_str() != "dataset.raw_token_ids")
    );
}

#[test]
fn inventory_rejects_a_projection_for_an_uncomposed_component() {
    let mut registry = AIPerfRegistry::empty_or_base();
    registry
        .register_option_capability_projection(RegistryCapabilityProjection::new(
            RegistrySubject::new(
                RegistryCategory::Endpoint,
                RegistryComponentId::new("uncomposed").unwrap(),
            ),
            [Capability::Streaming],
        ))
        .unwrap();

    let error = RegistryOptionInventory::from_registry(&registry)
        .expect_err("projection without component must fail closed");
    assert!(
        error
            .to_string()
            .contains("registry option capability projection names uncomposed endpoint uncomposed")
    );
}

#[test]
fn endpoint_is_unavailable_until_its_factory_is_explicitly_composed() {
    let run = run(
        "chat",
        synthetic(serde_json::json!({"system_prompt": "exact"})),
        false,
    );
    let empty = AIPerfRegistry::empty_or_base();
    let error = RegistryOptionValidator::new(&empty)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("uncomposed endpoint must fail");
    assert_eq!(error.rule_id().as_str(), "endpoint.selected.v1");

    let mut composed = AIPerfRegistry::empty_or_base();
    composed
        .register_endpoint_factory(StatelessEndpointFactory::new(
            ChatEndpoint,
            EndpointType::Chat,
        ))
        .unwrap();
    RegistryOptionValidator::new(&composed)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("explicitly composed endpoint is available");
}

#[test]
fn unknown_endpoint_type_names_valid_types_and_suggests_the_closest() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run("chatt", synthetic(serde_json::json!({})), false);
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("an unrecognized endpoint type must fail");
    assert_eq!(error.rule_id().as_str(), "endpoint.selected.v1");
    assert_eq!(
        error.message(),
        "unknown endpoint type 'chatt'; valid endpoint types: \
         audio_transcription, chat, chat_embeddings, cohere_rankings, \
         completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, \
         image_generation, image_retrieval, kserve_chat, kserve_completions, \
         kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, \
         kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, \
         nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, \
         ollama_generate, \
         raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, \
         riva_natural_query, riva_punctuate_text, riva_text_classify, \
         riva_token_classify, riva_transform_text, riva_tts, sglang_generate, \
         sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, \
         template, video_generation, vllm_generate, vllm_grpc_generate; did you mean \
         'chat'?"
    );
}

#[test]
fn endpoint_alias_resolves_to_canonical_diagnostic_subject() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run(
        "vllm_token_generate",
        synthetic(serde_json::json!({
            "prompts": {
                "batch_size": 1,
                "isl": {"mean": 550.0, "stddev": 0.0},
                "random_corpus_style": "vllm",
                "cache_bust": {"target": "first_turn_prefix"}
            }
        })),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("vllm_generate does not support cache bust");

    assert_eq!(error.option().as_str(), "dataset.cache_bust");
    assert_eq!(error.subject().category(), RegistryCategory::Endpoint);
    assert_eq!(error.subject().component_id().as_str(), "vllm_generate");
    assert_eq!(error.rule_id().as_str(), "endpoint.cache_bust.v1");
}

/// The materialized tokenizer every run carries, whether or not the user
/// authored one (`default_tokenizer` supplies `builtin`; an absent name
/// derives from the primary model).
fn materialized_tokenizer(name: &str) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "revision": "main",
        "trust_remote_code": false,
        "apply_chat_template": false
    })
}

#[test]
fn authored_tokenizer_on_a_non_tokenizing_endpoint_is_refused() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run_with_cfg(
        "image_retrieval",
        synthetic(serde_json::json!({})),
        false,
        serde_json::json!({
            "tokenizer": materialized_tokenizer("bert-base-uncased"),
            "input_config_fields": ["tokenizer.", "tokenizer.name"],
        }),
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("image_retrieval neither tokenizes input nor reports token counts");

    assert_eq!(error.option().as_str(), "tokenizer.name");
    assert_eq!(error.subject().category(), RegistryCategory::Endpoint);
    assert_eq!(error.subject().component_id().as_str(), "image_retrieval");
    assert_eq!(error.rule_id().as_str(), "endpoint.tokenizer.v1");
    let rendered = error.to_string();
    assert!(
        rendered.contains("neither tokenizes its input nor reports token counts"),
        "{rendered}"
    );
    // Scoped to what holds for every workload: only the `scheduled` arm
    // substitutes the placeholder, so a discard claim would be false for the
    // graph, agent, legacy-agentic and static-accuracy arms.
    assert!(
        rendered.contains("no tokenizer setting can change what this endpoint measures"),
        "{rendered}"
    );
    assert!(!rendered.contains("would be discarded"), "{rendered}");
    assert!(!rendered.contains("would be ignored"), "{rendered}");
    // The remediation names the Config-v2 spelling of the authored leaf, with
    // the CLI flag beside it: the same leaf can be written as a `tokenizer:`
    // block or as a flag, and the provenance projection does not record which.
    assert!(rendered.contains("--tokenizer"), "{rendered}");
    assert!(
        rendered.contains("remove tokenizer.name (--tokenizer) to run against this endpoint"),
        "{rendered}"
    );
}

/// Every authored tokenizer member refuses on every non-tokenizing endpoint,
/// and the diagnostic names the member the way the user wrote it.
#[test]
fn every_authored_tokenizer_member_is_refused_on_every_non_tokenizing_endpoint() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let cases = [
        ("tokenizer.name", "tokenizer.name (--tokenizer)"),
        (
            "tokenizer.revision",
            "tokenizer.revision (--tokenizer-revision)",
        ),
        (
            "tokenizer.trust_remote_code",
            "tokenizer.trustRemoteCode (--tokenizer-trust-remote-code)",
        ),
        (
            "tokenizer.apply_chat_template",
            "tokenizer.applyChatTemplate (--apply-chat-template)",
        ),
        ("tokenizer.server_url", "tokenizer.serverUrl"),
    ];
    for endpoint in ["image_retrieval", "audio_transcription", "riva_asr"] {
        for (path, setting) in cases {
            let run = run_with_cfg(
                endpoint,
                synthetic(serde_json::json!({})),
                false,
                serde_json::json!({
                    "tokenizer": materialized_tokenizer("bert-base-uncased"),
                    "input_config_fields": ["tokenizer.", path],
                }),
            );
            let error = RegistryOptionValidator::new(&registry)
                .unwrap()
                .validate_endpoint_constraints(&run)
                .expect_err(&format!("{endpoint} must refuse an authored {path}"));
            assert_eq!(error.rule_id().as_str(), "endpoint.tokenizer.v1", "{path}");
            assert_eq!(error.subject().component_id().as_str(), endpoint);
            // The remediation names the member the way the user wrote it — the
            // Config-v2 spelling, with the CLI flag beside it — and the run
            // carries exactly one authored leaf, so the rendered setting list
            // is the single expected spelling. An exact clause rather than a
            // bare `contains(spelling)`: `--tokenizer` is a prefix of
            // `--tokenizer-revision`, so a bare containment check would still
            // pass if the mapping rendered the wrong member.
            let rendered = error.to_string();
            assert!(
                rendered.contains(&format!("remove {setting} to run against this endpoint")),
                "{endpoint} {path}: expected the diagnostic to name {setting}: {rendered}"
            );
        }
    }
}

/// An explicitly authored default value is still authorship: the oracle keys on
/// `model_fields_set`, not on whether the value differs from the default.
#[test]
fn an_explicitly_authored_default_value_is_refused() {
    let registry = AIPerfRegistry::builtin().unwrap();
    for path in ["tokenizer.revision", "tokenizer.trust_remote_code"] {
        let run = run_with_cfg(
            "image_retrieval",
            synthetic(serde_json::json!({})),
            false,
            serde_json::json!({
                "tokenizer": materialized_tokenizer("bert-base-uncased"),
                "input_config_fields": ["tokenizer.", path],
            }),
        );
        let error = RegistryOptionValidator::new(&registry)
            .unwrap()
            .validate_endpoint_constraints(&run)
            .unwrap_err();
        assert_eq!(error.rule_id().as_str(), "endpoint.tokenizer.v1", "{path}");
    }
}

/// The validator's half of the null-member divergence: given the projection
/// the shared provenance collector produces for a null member — the section
/// marker and no leaf — this rule accepts the run while the oracle refuses it.
/// See [`tokenizer_authored`].
///
/// The projection here is written by hand, so this test cannot detect a
/// collection regression and does not claim to. The collector half is pinned
/// by `a_null_member_records_the_section_but_no_leaf`
/// (`aiperf_workloads::resolve::options::input_config_provenance`), which
/// drives a null member through the real collector and fails if collection
/// starts recording the leaf. The collector lives in
/// `aiperf_workloads::resolve::options`, which is below this crate, so it cannot
/// be reached from here without a dev-dependency cycle.
#[test]
fn a_null_tokenizer_member_is_accepted() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run_with_cfg(
        "image_retrieval",
        synthetic(serde_json::json!({})),
        false,
        serde_json::json!({
            "tokenizer": materialized_tokenizer("model"),
            "input_config_fields": ["tokenizer."],
        }),
    );
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("a null member leaves no provenance leaf");
}

#[test]
fn a_converter_authored_tokenizer_section_is_not_user_authorship() {
    // Every CLI-only run seeds `input_config_fields` from
    // `cli_converter_authored_fields()`, and the tokenizer declaration's
    // `converter_authors = "tokenizer."` puts the bare section marker there
    // whether or not `--tokenizer` was passed. Reading that marker as
    // authorship would refuse every CLI-only run against a non-tokenizing
    // endpoint.
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run_with_cfg(
        "image_retrieval",
        synthetic(serde_json::json!({})),
        false,
        serde_json::json!({
            "tokenizer": materialized_tokenizer("model"),
            "input_config_fields": ["tokenizer."],
        }),
    );
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("a converter-authored tokenizer section is not user authorship");
}

#[test]
fn a_run_without_provenance_is_not_refused_for_its_tokenizer() {
    // A hand-built or peer-produced run may omit the projection entirely; the
    // rule must not invent authorship it cannot see.
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run_with_cfg(
        "image_retrieval",
        synthetic(serde_json::json!({})),
        false,
        serde_json::json!({"tokenizer": materialized_tokenizer("model")}),
    );
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("no provenance means no refusal");
}

#[test]
fn an_authored_tokenizer_on_a_tokenizing_endpoint_is_accepted() {
    // Control: embeddings tokenizes its input, so the authored policy is
    // resolved and used.
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run_with_cfg(
        "embeddings",
        synthetic(serde_json::json!({})),
        false,
        serde_json::json!({
            "tokenizer": materialized_tokenizer("bert-base-uncased"),
            "input_config_fields": ["tokenizer.", "tokenizer.name"],
        }),
    );
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("embeddings tokenizes input");
}

#[test]
fn streaming_fallback_and_synthetic_modality_errors_are_deterministic() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let non_streaming = run("embeddings", synthetic(serde_json::json!({})), true);
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&non_streaming)
        .expect("unsupported streaming falls back during endpoint preparation");

    let image = run(
        "completions",
        synthetic(serde_json::json!({
            "images": {
                "batch_size": 1,
                "format": "png",
                "height": {"mean": 16.0},
                "width": {"mean": 16.0},
                "source": "noise",
                "source_sampling": "random"
            }
        })),
        false,
    );
    let modality_error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&image)
        .expect_err("completions does not accept image input");
    assert_eq!(
        modality_error.rule_id().as_str(),
        "endpoint.input_modality.v1"
    );
}

#[test]
fn raw_token_endpoints_accept_synthetic_text_via_client_side_tokenization() {
    // `requires_raw_token_ids` describes the wire form, not the accepted
    // input surface: dataset preparation tokenizes synthetic text prompts
    // client-side for these endpoints, so their declared input modalities
    // carry Text alongside Tokens (the vllm_grpc_generate precedent).
    let registry = AIPerfRegistry::builtin().unwrap();
    for endpoint in [
        "vllm_generate",
        "sglang_generate",
        "sglang_runtime_v1_generate",
    ] {
        let run = run(endpoint, synthetic(serde_json::json!({})), false);
        RegistryOptionValidator::new(&registry)
            .unwrap()
            .validate_endpoint_constraints(&run)
            .unwrap_or_else(|error| {
                panic!("{endpoint} must accept synthetic text prompts: {error}")
            });
    }
}

#[test]
fn raw_token_endpoints_still_reject_incompatible_synthetic_modalities() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let image = run(
        "vllm_generate",
        synthetic(serde_json::json!({
            "images": {
                "batch_size": 1,
                "format": "png",
                "height": {"mean": 16.0},
                "width": {"mean": 16.0},
                "source": "noise",
                "source_sampling": "random"
            }
        })),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&image)
        .expect_err("vllm_generate does not accept image input");
    assert_eq!(error.rule_id().as_str(), "endpoint.input_modality.v1");
}

#[test]
fn rankings_endpoints_accept_synthetic_rankings_datasets() {
    // A synthetic rankings block derives the `rankings` input-modality
    // requirement, so every rankings endpoint declares Rankings among its
    // accepted inputs; the oracle composes rankings synthetic runs with no
    // input-modality gate at all.
    let registry = AIPerfRegistry::builtin().unwrap();
    let dataset = synthetic(serde_json::json!({
        "rankings": {
            "passages": {"value": 10.0},
            "passage_tokens": {"value": 128.0},
            "query_tokens": {"value": 32.0}
        }
    }));
    for endpoint in [
        "nim_rankings",
        "cohere_rankings",
        "hf_tei_rankings",
        "kserve_v2_rankings",
    ] {
        let run = run(endpoint, dataset.clone(), false);
        RegistryOptionValidator::new(&registry)
            .unwrap()
            .validate_endpoint_constraints(&run)
            .unwrap_or_else(|error| {
                panic!("{endpoint} must accept a synthetic rankings dataset: {error}")
            });
    }
}

#[test]
fn non_rankings_endpoints_still_reject_synthetic_rankings_datasets() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let run = run(
        "chat",
        synthetic(serde_json::json!({
            "rankings": {
                "passages": {"value": 10.0},
                "passage_tokens": {"value": 128.0},
                "query_tokens": {"value": 32.0}
            }
        })),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("chat does not accept rankings input");
    assert_eq!(error.rule_id().as_str(), "endpoint.input_modality.v1");
}

#[test]
fn media_endpoints_accept_synthetic_media_datasets() {
    // A synthetic audio or images block derives the matching input-modality
    // requirement alongside the always-present text leg, so the endpoints
    // whose payloads consume that media leg declare it among their accepted
    // inputs (the accepted-surface semantics, extended to the
    // remainder); the oracle composes these synthetic runs with no
    // input-modality gate at all.
    let registry = AIPerfRegistry::builtin().unwrap();
    let audio = synthetic(serde_json::json!({
        "audio": {
            "batch_size": 1,
            "length": {"mean": 0.1},
            "format": "wav",
            "sample_rates": [16.0],
            "depths": [16],
            "channels": 1
        }
    }));
    for endpoint in ["audio_transcription", "riva_asr"] {
        let run = run(endpoint, audio.clone(), false);
        RegistryOptionValidator::new(&registry)
            .unwrap()
            .validate_endpoint_constraints(&run)
            .unwrap_or_else(|error| {
                panic!("{endpoint} must accept a synthetic audio dataset: {error}")
            });
    }
    let images = synthetic(serde_json::json!({
        "images": {
            "batch_size": 1,
            "format": "png",
            "height": {"mean": 16.0},
            "width": {"mean": 16.0},
            "source": "noise",
            "source_sampling": "random"
        }
    }));
    let run = run("image_retrieval", images, false);
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .unwrap_or_else(|error| {
            panic!("image_retrieval must accept a synthetic image dataset: {error}")
        });
}

#[test]
fn non_media_endpoints_still_reject_synthetic_media_datasets() {
    let registry = AIPerfRegistry::builtin().unwrap();
    // embeddings declares text-only input, so a synthetic audio block must
    // stay rejected (chat would be the wrong foil: it declares
    // [Text, Image, Audio, Video]).
    let audio = run(
        "embeddings",
        synthetic(serde_json::json!({
            "audio": {
                "batch_size": 1,
                "length": {"mean": 0.1},
                "format": "wav",
                "sample_rates": [16.0],
                "depths": [16],
                "channels": 1
            }
        })),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&audio)
        .expect_err("embeddings does not accept audio input");
    assert_eq!(error.rule_id().as_str(), "endpoint.input_modality.v1");

    // video_generation consumes only the text prompt leg of a turn, so a
    // synthetic video block stays rejected: declared modalities describe
    // the accepted input surface, and video is not part of it.
    let video = run(
        "video_generation",
        synthetic(serde_json::json!({
            "video": {
                "batch_size": 1,
                "duration": 1.0,
                "fps": 8,
                "format": "mp4",
                "codec": "libx264",
                "synth_type": "noise",
                "audio": {"sample_rate": 44.1, "channels": 1, "depth": 16}
            }
        })),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&video)
        .expect_err("video_generation does not accept video input");
    assert_eq!(error.rule_id().as_str(), "endpoint.input_modality.v1");
}

#[test]
fn dry_run_accepts_streaming_configuration_without_live_response_frames() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), true)).unwrap();
    value["cfg"]["transport"] = serde_json::json!({"type": "dry_run"});
    let dry_run: BenchmarkRun = serde_json::from_value(value.clone()).unwrap();
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_transport_constraints(&dry_run)
        .expect("dry-run fabricates the configured streaming token semantics");

    value["cfg"]["transport"] = serde_json::json!({"type": "http"});
    let http: BenchmarkRun = serde_json::from_value(value).unwrap();
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_transport_constraints(&http)
        .expect("HTTP transport declares response streaming");
}

#[test]
fn uncomposed_unknown_transport_keeps_the_generic_message() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["transport"] = serde_json::json!({"type": "plugin", "id": "no-such-transport"});
    let run: BenchmarkRun = serde_json::from_value(value).unwrap();
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_transport_constraints(&run)
        .expect_err("unknown plugin transport is not composed");
    assert_eq!(
        error.message(),
        "selected component is not composed in this runner"
    );
}

#[test]
fn every_named_endpoint_profile_preserves_streaming_fallback() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["endpoint_profiles"] = serde_json::json!({
        "z_streaming": {"type": "chat_embeddings", "streaming": true},
        "a_streaming": {"type": "embeddings", "streaming": true}
    });
    let run: BenchmarkRun = serde_json::from_value(value).unwrap();

    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("each named profile reaches endpoint-owned streaming fallback");
}

#[test]
fn malformed_named_profile_streaming_cites_the_profile_shape_rule() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["endpoint_profiles"] = serde_json::json!({
        "secondary": {"type": "chat", "streaming": "yes"}
    });
    let run: BenchmarkRun = serde_json::from_value(value).unwrap();

    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect_err("a non-boolean named-profile streaming value is refused");
    assert_eq!(error.option().as_str(), "endpoint.streaming");
    assert_eq!(error.rule_id().as_str(), "endpoint.selected.v1");
    assert_eq!(
        error.message(),
        "additional endpoint profile streaming must be boolean"
    );
}

#[test]
fn dataset_facts_are_not_broadcast_to_unselected_named_profiles() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value = serde_json::to_value(run(
        "chat",
        synthetic(serde_json::json!({"system_prompt": "default-owned"})),
        false,
    ))
    .unwrap();
    value["cfg"]["endpoint_profiles"] = serde_json::json!({
        "graph_embeddings": {"type": "embeddings", "streaming": false}
    });
    let run: BenchmarkRun = serde_json::from_value(value).unwrap();

    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&run)
        .expect("graph profile selection remains a loaded-graph deferral");
}

#[test]
fn dry_run_accepts_streaming_in_any_endpoint_profile() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["transport"] = serde_json::json!({"type": "dry_run"});
    value["cfg"]["endpoint_profiles"] = serde_json::json!({
        "secondary": {"type": "chat", "streaming": true}
    });
    let run: BenchmarkRun = serde_json::from_value(value).unwrap();

    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_transport_constraints(&run)
        .expect("dry-run fabricates streaming token semantics for every profile");
}

#[test]
fn transport_streaming_projection_requires_an_explicit_descriptor_fact() {
    let non_streaming = aiperf_core::model::exchange::catalog::TransportDescriptor {
        id: "test_non_streaming",
        description: "test transport without stream semantics",
        clock: aiperf_core::model::exchange::catalog::ClockKind::Real,
        features: &[],
        url_schemes: &[],
    };

    let dry_run = transport_option_capability_projection(
        &aiperf_core::model::exchange::catalog::DRY_RUN_TRANSPORT_DESCRIPTOR,
    )
    .expect("dry-run descriptor has a valid registry ID");
    let non_streaming = transport_option_capability_projection(&non_streaming)
        .expect("test descriptor has a valid registry ID");

    assert!(
        dry_run.capabilities().contains(&Capability::Streaming),
        "dry-run explicitly declares synthetic streaming configuration semantics"
    );
    assert!(
        !non_streaming
            .capabilities()
            .contains(&Capability::Streaming),
        "a transport without the descriptor fact remains non-streaming"
    );
}

#[test]
fn provider_inventory_is_scoped_to_the_constraint_category() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    let inventory = RegistryOptionInventory::from_registry(&registry).unwrap();
    let endpoint = inventory
        .entries()
        .iter()
        .find(|entry| entry.constraint().rule_id().as_str() == "endpoint.input_modality.v1")
        .unwrap();
    assert!(
        endpoint
            .satisfying_component_ids()
            .iter()
            .all(|id| id.as_str() != "http")
    );
    let transport = inventory
        .entries()
        .iter()
        .find(|entry| entry.constraint().rule_id().as_str() == "transport.streaming.v1")
        .unwrap();
    assert!(
        transport
            .satisfying_component_ids()
            .iter()
            .any(|id| id.as_str() == "http")
    );
    assert!(
        transport
            .satisfying_component_ids()
            .iter()
            .all(|id| id.as_str() != "chat")
    );
}

#[test]
fn test_only_endpoints_are_filtered_from_composed_provider_enumerations() {
    use aiperf_core::endpoints::models::EndpointResult;
    use aiperf_core::endpoints::{
        EffectiveEndpointConfig, EndpointDescriptor, EndpointFactory, Modality, PreparedEndpoint,
        TokenContextPolicy,
    };

    static TEST_ONLY_DESCRIPTOR: EndpointDescriptor = EndpointDescriptor {
        // Shares its id with the composed `http` TRANSPORT: the filter
        // must remove only the endpoint-category subject.
        id: "http",
        aliases: &[],
        description: "test-only enumeration filter fixture",
        endpoint_path: Some("/v1/test-only-echo"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        token_context_policy: TokenContextPolicy::None,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[Modality::Text],
        output_modalities: &[Modality::Tokens],
        metrics_title: "Test Only Echo Metrics",
        // Deliberately NOT "fixture": the pin must distinguish a
        // test_only-keyed filter from a service_kind-keyed one.
        service_kind: "test_only_echo",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: true,
    };

    #[derive(Debug)]
    struct TestOnlyHttpFactory;

    impl EndpointFactory for TestOnlyHttpFactory {
        fn descriptor(&self) -> &'static EndpointDescriptor {
            &TEST_ONLY_DESCRIPTOR
        }

        fn prepare(
            &self,
            _config: EffectiveEndpointConfig,
        ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
            panic!("never prepared in this test")
        }
    }

    let mut registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("stock runner registry composes");
    registry
        .extend_endpoints(|builder| builder.register_factory(TestOnlyHttpFactory))
        .expect("test-only endpoint registers");
    let inventory = RegistryOptionInventory::from_registry(&registry).unwrap();

    // Site 1: entry construction — the endpoint input-modality constraint's
    // provider list excludes the test-only endpoint named `http`.
    let endpoint_modality = inventory
        .entries()
        .iter()
        .find(|entry| entry.constraint().rule_id().as_str() == "endpoint.input_modality.v1")
        .unwrap();
    assert!(
        endpoint_modality
            .satisfying_component_ids()
            .iter()
            .all(|id| id.as_str() != "http"),
        "entry enumeration must exclude the test-only endpoint"
    );
    // Positive control: a user-facing text endpoint survives the same
    // enumeration, so a filter that hid EVERY endpoint could not pass vacuously.
    assert!(
        endpoint_modality
            .satisfying_component_ids()
            .iter()
            .any(|id| id.as_str() == "chat"),
        "entry enumeration keeps the user-facing chat endpoint"
    );
    // Its projection stays complete for validation.
    assert!(
        inventory.projections().iter().any(|projection| projection
            .subject()
            .component_id()
            .as_str()
            == "http"
            && projection.subject().category() == RegistryCategory::Endpoint),
        "validation keeps the test-only endpoint's projection"
    );
    // Site 2: the method query — the endpoint-category enumeration
    // excludes it (the retention fixture carries no RawTokenIds
    // capability, so the help-level pin cannot observe this site).
    assert!(
        inventory
            .satisfying_component_ids(RegistryCategory::Endpoint, CapabilityRequirement::Streaming)
            .iter()
            .all(|id| id.as_str() != "http"),
        "method enumeration must exclude the test-only endpoint"
    );
    // Positive control at the method site as well.
    assert!(
        inventory
            .satisfying_component_ids(RegistryCategory::Endpoint, CapabilityRequirement::Streaming)
            .iter()
            .any(|id| id.as_str() == "chat"),
        "method enumeration keeps the user-facing chat endpoint"
    );
    // Category isolation: the real `http` TRANSPORT survives both
    // enumeration sites even though it shares the component id.
    let transport_streaming = inventory
        .entries()
        .iter()
        .find(|entry| entry.constraint().rule_id().as_str() == "transport.streaming.v1")
        .unwrap();
    assert!(
        transport_streaming
            .satisfying_component_ids()
            .iter()
            .any(|id| id.as_str() == "http"),
        "entry enumeration keeps the same-ID transport"
    );
    assert!(
        inventory
            .satisfying_component_ids(
                RegistryCategory::Transport,
                CapabilityRequirement::Streaming
            )
            .iter()
            .any(|id| id.as_str() == "http"),
        "method enumeration keeps the same-ID transport"
    );
}

#[test]
fn forbids_relations_are_evaluated_by_the_pure_validator() {
    let mut registry = AIPerfRegistry::builtin().unwrap();
    registry
        .register_option_constraints(
            RegistryConstraintSet::new(
                RegistryCategory::Endpoint,
                vec![OptionConstraint::forbids_when_present(
                    canonical_option("dataset.system_prompt"),
                    ConstraintSubject::Selected(RegistryCategory::Endpoint),
                    CapabilityRequirement::SystemMessage,
                    registry_rule("endpoint.system_message.forbidden_test.v1"),
                )],
            )
            .unwrap(),
        )
        .unwrap();
    let with_system_prompt = run(
        "chat",
        synthetic(serde_json::json!({"system_prompt": "exact"})),
        false,
    );
    let error = RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_endpoint_constraints(&with_system_prompt)
        .expect_err("forbids relation must reject a present capability");
    assert_eq!(
        error.rule_id().as_str(),
        "endpoint.system_message.forbidden_test.v1"
    );
}

#[test]
fn fixed_schedule_uses_selected_sampler_capability() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["datasets"] = serde_json::json!([{
        "type": "file",
        "path": "/tmp/registry-validation.jsonl",
        "sampling": "random",
        "options": {}
    }]);
    value["cfg"]["phases"] = serde_json::json!([{
        "name": "profiling",
        "kind": "profiling",
        "exclude_from_results": false,
        "seamless": false,
        "requests": 1,
        "type": "fixed_schedule",
        "auto_offset": true
    }]);
    let incompatible: BenchmarkRun = serde_json::from_value(value.clone()).unwrap();
    let validator = RegistryOptionValidator::new(&registry).unwrap();
    let error = validator
        .validate_sampler(&incompatible)
        .expect_err("random sampling lacks stable sequential replay");
    assert_eq!(error.option().as_str(), "phase.fixed_schedule");
    assert_eq!(error.subject().component_id().as_str(), "random");
    assert_eq!(error.rule_id().as_str(), "sampler.fixed_schedule_replay.v1");

    value["cfg"]["datasets"][0]["sampling"] = serde_json::json!("sequential");
    let compatible: BenchmarkRun = serde_json::from_value(value).unwrap();
    validator
        .validate_sampler(&compatible)
        .expect("sequential sampler declares stable replay");
}

#[test]
fn user_centric_uses_selected_dataset_format_capability() {
    let registry = AIPerfRegistry::builtin().unwrap();
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["datasets"] = serde_json::json!([{
        "type": "file",
        "path": "/tmp/registry-validation.jsonl",
        "format": "single_turn",
        "sampling": "sequential",
        "options": {}
    }]);
    value["cfg"]["phases"] = serde_json::json!([{
        "name": "profiling",
        "kind": "profiling",
        "exclude_from_results": false,
        "seamless": false,
        "requests": 4,
        "type": "user_centric",
        "rate": 1.0,
        "users": 4
    }]);
    let incompatible: BenchmarkRun = serde_json::from_value(value.clone()).unwrap();
    let validator = RegistryOptionValidator::new(&registry).unwrap();
    let error = validator
        .validate_dataset_format(&incompatible)
        .expect_err("single-turn format lacks multi-turn capability");
    assert_eq!(error.option().as_str(), "phase.user_centric");
    assert_eq!(error.subject().component_id().as_str(), "single_turn");
    assert_eq!(
        error.rule_id().as_str(),
        "dataset_format.user_centric_multi_turn.v1"
    );

    value["cfg"]["datasets"][0]["format"] = serde_json::json!("multi_turn");
    let compatible: BenchmarkRun = serde_json::from_value(value).unwrap();
    validator
        .validate_dataset_format(&compatible)
        .expect("multi-turn format declares the required capability");
}

#[test]
fn graph_dataset_formats_defer_to_the_graph_input_registry() {
    let registry = AIPerfRegistry::builtin().expect("built-ins compose");
    let mut value =
        serde_json::to_value(run("chat", synthetic(serde_json::json!({})), false)).unwrap();
    value["cfg"]["datasets"] = serde_json::json!([{
        "type": "file",
        "path": "/tmp/agentx-weka-trace.jsonl",
        "format": "weka_trace",
        "sampling": "sequential",
        "options": {}
    }]);
    let graph_run: BenchmarkRun = serde_json::from_value(value).unwrap();
    RegistryOptionValidator::new(&registry)
        .unwrap()
        .validate_dataset_format(&graph_run)
        .expect("graph format validation belongs to the composed graph adapter");
}
