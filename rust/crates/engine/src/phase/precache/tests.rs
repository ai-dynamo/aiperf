// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::sync::Arc;

use aiperf_core::protocol::protocol_dto::{TokenizerBindingIdentity, TokenizerSpec};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::tokenizers::ClassPipeline;
use aiperf_results::accuracy::AccuracyEvaluator;
use aiperf_workloads::dataset::Dataset;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::json;
use {
    aiperf_workloads::dataset::model::Conversation,
    aiperf_workloads::dataset::model::ConversationContextMode,
    aiperf_workloads::dataset::model::Turn,
};

use aiperf_workloads::input::dataset_input::PreparedDatasetInput;
use {
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::NativeStaticAccuracyPlan,
    crate::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
};
use {
    crate::phase::precache::RuntimePreparedInputSnapshot,
    crate::phase::precache::RuntimePreparedInputSnapshotLimits,
    crate::phase::precache::SnapshotDescriptor,
    crate::phase::precache::materialization_config_digest,
};
use {
    aiperf_workloads::scheduling::agentic_tree::TreeSpec,
    aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier,
};

#[test]
fn corpus_loader_metadata_requires_explicit_nullable_format_and_rejects_unknown_fields() {
    for detected in [json!(null), json!("single_turn")] {
        assert!(
            serde_json::from_value::<super::ResolvedLoaderMetadata>(json!({
                "version": 3, "detected_input_format": detected,
            }))
            .is_ok()
        );
    }
    for invalid in [
        json!({"version": 3}),
        json!({"version": 3, "detected_input_format": null, "unknown": true}),
        json!({"version": 3, "detected_input_format": 5}),
    ] {
        assert!(serde_json::from_value::<super::ResolvedLoaderMetadata>(invalid).is_err());
    }
}

#[derive(Debug)]
struct NeverEvaluatorFactory;

#[async_trait(?Send)]
impl StaticAccuracyEvaluatorFactory for NeverEvaluatorFactory {
    async fn spawn(
        &self,
        _process: &StaticAccuracyEvaluatorProcessSpec,
    ) -> anyhow::Result<Box<dyn AccuracyEvaluator>> {
        anyhow::bail!("snapshot tests must not spawn an evaluator")
    }
}

fn evaluator_factory() -> Arc<dyn StaticAccuracyEvaluatorFactory> {
    Arc::new(NeverEvaluatorFactory)
}

fn encoded_without_descriptor_field(encoded: &[u8], field: &str) -> Vec<u8> {
    let descriptor_len = u64::from_le_bytes(encoded[12..20].try_into().unwrap()) as usize;
    let payload_len = u64::from_le_bytes(encoded[20..28].try_into().unwrap()) as usize;
    let descriptor_end = super::HEADER_BYTES + descriptor_len;
    let payload_end = descriptor_end + payload_len;
    let mut descriptor: serde_json::Value =
        serde_json::from_slice(&encoded[super::HEADER_BYTES..descriptor_end]).unwrap();
    descriptor.as_object_mut().unwrap().remove(field);
    let descriptor = serde_json::to_vec(&descriptor).unwrap();
    let mut stripped = encoded[..12].to_vec();
    stripped.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
    stripped.extend_from_slice(&(payload_len as u64).to_le_bytes());
    stripped.extend_from_slice(&descriptor);
    stripped.extend_from_slice(&encoded[descriptor_end..payload_end]);
    let digest = blake3::hash(&stripped);
    stripped.extend_from_slice(digest.as_bytes());
    stripped
}

#[test]
fn runtime_ui_and_its_default_cadence_do_not_change_the_materialization_digest() {
    use aiperf_core::config::model::runtime::UiType;
    // Cache creation resolves the Config-only `dashboard` default while a
    // piped profile derives `none` (and `--verbose` `simple`): presentation
    // must not refuse the archive. An authored cadence stays identity.
    let digest = |ui: UiType, stats_interval: f64| digest_with_fields(ui, stats_interval, None);
    let headless = digest(UiType::None, 30.0);
    assert_eq!(digest(UiType::Dashboard, 5.0), headless);
    assert_eq!(digest(UiType::Simple, 30.0), headless);
    assert_ne!(
        digest(UiType::None, 10.0),
        headless,
        "an authored cadence remains identity"
    );
}

#[test]
fn an_authored_cadence_equal_to_the_dashboard_default_stays_identity() {
    use aiperf_core::config::model::runtime::UiType;
    // `runtime.stats_interval: 5` authored: cache creation resolves the
    // Config-only `dashboard` default, a piped profile resolves `none`. Both
    // must agree, and must differ from the unauthored headless cadence.
    let authored = std::collections::BTreeSet::from(["runtime.stats_interval".to_owned()]);
    let cache_create = digest_with_fields(UiType::Dashboard, 5.0, Some(authored.clone()));
    let piped_profile = digest_with_fields(UiType::None, 5.0, Some(authored.clone()));
    assert_eq!(cache_create, piped_profile);
    assert_eq!(
        digest_with_fields(UiType::Simple, 5.0, Some(authored)),
        piped_profile
    );
    let unauthored = std::collections::BTreeSet::from(["runtime.ui".to_owned()]);
    let headless = digest_with_fields(UiType::None, 30.0, Some(unauthored.clone()));
    assert_ne!(cache_create, headless);
    assert_eq!(
        digest_with_fields(UiType::Dashboard, 5.0, Some(unauthored)),
        headless,
        "an unauthored dashboard cadence is presentation"
    );
}

fn digest_with_fields(
    ui: aiperf_core::config::model::runtime::UiType,
    stats_interval: f64,
    input_config_fields: Option<std::collections::BTreeSet<String>>,
) -> String {
    use aiperf_core::config::model::runtime::Runtime;
    let mut run = serde_json::from_value::<aiperf_core::config::model::BenchmarkRun>(json!({
        "benchmark_id": "bench",
        "artifact_dir": "/tmp/artifacts",
        "cfg": {},
        "cli_command": null,
        "label": "run",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .expect("decode BenchmarkRun");
    run.cfg.runtime = Some(Runtime {
        ui,
        stats_interval: Some(stats_interval),
        ..Runtime::default()
    });
    run.cfg.input_config_fields = input_config_fields;
    materialization_config_digest(&run, Some(&TokenizerSpec::default()))
}

/// Dataset filters reshape the selected records, so they must ride inside the
/// digested materialization input — otherwise a cached unfiltered (or
/// differently filtered) run's prepared conversations would be reused.
/// The digest covers `cfg.datasets` wholesale, so the pin lives at the
/// serialization boundary: distinct filters or entry provenance must
/// produce distinct digests.
#[test]
fn dataset_filters_and_entry_provenance_change_the_materialization_digest() {
    let run = |options: serde_json::Value, entries_explicit: Option<bool>| {
        let mut dataset = json!({
            "type": "public",
            "name": "h_cua_perf",
            "format": "h_cua_perf",
            "source": {
                "type": "hugging_face",
                "dataset": "Hcompany/h_cua_perf",
                "subset": "default",
                "split": "train"
            },
            "sampling": "sequential",
            "options": options,
        });
        if let Some(explicit) = entries_explicit {
            dataset["entries"] = json!(20);
            dataset["entries_explicit"] = json!(explicit);
        }
        serde_json::from_value::<aiperf_core::config::model::BenchmarkRun>(json!({
            "benchmark_id": "bench",
            "artifact_dir": "/tmp/artifacts",
            "cfg": {"datasets": [dataset]},
            "cli_command": null,
            "label": "run",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        }))
        .expect("decode BenchmarkRun")
    };
    let unfiltered =
        materialization_config_digest(&run(json!({}), None), Some(&TokenizerSpec::default()));
    assert_ne!(
        unfiltered,
        materialization_config_digest(
            &run(json!({"n_screenshots": "3"}), None),
            Some(&TokenizerSpec::default())
        )
    );
    assert_ne!(
        unfiltered,
        materialization_config_digest(
            &run(json!({"max_trace_length": "40"}), None),
            Some(&TokenizerSpec::default())
        )
    );
    // An explicit `--num-dataset-entries 20` selects the first 20
    // sessions; the same scalar backfilled from `--request-count` selects
    // nothing. Same entries value, different corpus: the digests differ.
    assert_ne!(
        materialization_config_digest(&run(json!({}), Some(true)), Some(&TokenizerSpec::default())),
        materialization_config_digest(
            &run(json!({}), Some(false)),
            Some(&TokenizerSpec::default())
        ),
    );
}

#[test]
fn authored_fork_parent_policy_makes_archive_identity_independent_of_environment() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::authored_fork_parent_policy_makes_archive_identity_independent_of_environment"
        ),
        &[("AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES", None)],
    ) {
        return;
    }
    let run = |authored| {
        serde_json::from_value::<aiperf_core::config::model::BenchmarkRun>(json!({
            "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts",
            "cfg": {"datasets": [{"type": "file", "format": "weka_trace", "sampling": "sequential",
                "options": {"fork_parent_messages": authored}}]},
            "cli_command": null, "label": "", "random_seed": 17,
            "planned_replay_traces": [], "sweep_id": null, "trial": 0,
            "variation": null, "variables": {}
        }))
        .unwrap()
    };
    let mut digests = Vec::new();
    for environment in ["false", "true"] {
        // SAFETY: environment mutation is confined to this isolated child.
        unsafe { std::env::set_var("AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES", environment) };
        digests.push(materialization_config_digest(
            &run(false),
            Some(&TokenizerSpec::default()),
        ));
    }
    assert_eq!(
        digests[0], digests[1],
        "unused ambient values cannot change authored materialization identity"
    );
    assert_ne!(
        digests[0],
        materialization_config_digest(&run(true), Some(&TokenizerSpec::default())),
        "the effective authored fork policy remains bound"
    );
}

/// Effective class-selection identity is part of archive compatibility, but
/// process-local cache directories are not. An older provenance schema is refused.
#[test]
fn effective_tokenizer_identity_binds_archive_provenance_without_source_paths() {
    let run = serde_json::from_value::<aiperf_core::config::model::BenchmarkRun>(json!({
        "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts", "cfg": {},
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .unwrap();
    let identity = |repository: Option<&str>, class: ClassPipeline| TokenizerBindingIdentity {
        name_or_path: repository.map(str::to_owned),
        repository: repository.map(str::to_owned),
        class: Some(class),
    };
    let spec = |repository: Option<&str>, directory: &str, class: ClassPipeline| TokenizerSpec {
        name: directory.to_owned(),
        identity: identity(repository, class),
        ..TokenizerSpec::default()
    };
    let raw = ClassPipeline::FromFile;
    let llama = ClassPipeline::Llama {
        add_prefix_space: true,
        legacy: false,
    };
    let online = spec(
        Some("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        "/controller/cache",
        raw,
    );
    let same_elsewhere = spec(
        Some("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        "/worker/different-cache",
        raw,
    );
    let offline = spec(
        Some("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
        "/worker/different-cache",
        llama,
    );
    let generic_online = spec(Some("org/model"), "/controller/cache", raw);
    let mut generic_offline = spec(Some("org/model"), "/worker/different-cache", raw);
    generic_offline.identity.name_or_path = None;
    let other_repository = spec(Some("other/model"), "/worker/different-cache", raw);
    let digest = |tokenizer: &TokenizerSpec| materialization_config_digest(&run, Some(tokenizer));
    assert_eq!(digest(&online), digest(&same_elsewhere));
    assert_ne!(digest(&online), digest(&offline));
    assert_eq!(
        digest(&generic_online),
        digest(&generic_offline),
        "online/offline mode alone cannot refuse an identical repository and class"
    );
    assert_ne!(
        digest(&generic_online),
        digest(&other_repository),
        "a different repository remains incompatible even with the same class"
    );
    let per_model_changed = TokenizerSpec {
        per_model_identity: std::collections::BTreeMap::from([(
            "qwen".to_owned(),
            identity(Some("other/model"), raw),
        )]),
        ..generic_online.clone()
    };
    assert_ne!(digest(&generic_online), digest(&per_model_changed));
    let per_model_class_changed = TokenizerSpec {
        per_model_identity: std::collections::BTreeMap::from([(
            "qwen".to_owned(),
            identity(Some("org/model"), llama),
        )]),
        ..generic_online.clone()
    };
    assert_eq!(
        super::tokenizer_identity_json(&per_model_class_changed),
        json!({
            "repository": "org/model",
            "per_model_repository": {"qwen": "org/model"},
            "class_identity": {"pipeline": "from_file"},
            "per_model_class_identity": {
                "qwen": {"pipeline": "llama", "add_prefix_space": true, "legacy": false},
            },
        }),
        "the archive identity JSON keeps its recorded shape"
    );
    assert_eq!(
        super::tokenizer_identity_json(&TokenizerSpec::default()),
        json!({
            "repository": null,
            "per_model_repository": {},
            "class_identity": null,
            "per_model_class_identity": {},
        }),
        "a binding with no class selection records null, as before"
    );
    assert_ne!(digest(&generic_online), digest(&per_model_class_changed));

    let provenance = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&generic_online),
    );
    super::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&generic_offline),
    )
    .expect("the same repository and class accept across offline modes and cache directories");
    let mismatch = super::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&other_repository),
    )
    .expect_err("a different repository must refuse the archive");
    assert!(
        mismatch
            .to_string()
            .contains("materialization_config_blake3")
    );
    let per_model_mismatch = super::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&per_model_changed),
    )
    .expect_err("per-model repository changes must refuse the archive");
    assert!(
        per_model_mismatch
            .to_string()
            .contains("materialization_config_blake3")
    );
    let per_model_class_mismatch = super::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&per_model_class_changed),
    )
    .expect_err("per-model class changes must refuse the archive");
    assert!(
        per_model_class_mismatch
            .to_string()
            .contains("materialization_config_blake3")
    );

    let special_provenance = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&online),
    );
    super::check_archive_provenance_compatible(
        &special_provenance,
        &run,
        "scheduled",
        "http",
        Some(&offline),
    )
    .expect_err("opposite class-selection identity must refuse the archive");

    // Every provenance schema version other than the current one is refused.
    for older_version in [2, 3, 4] {
        let mut older = special_provenance.clone();
        older["provenance_schema_version"] = json!(older_version);
        let older_error = super::check_archive_provenance_schema_version(&older)
            .expect_err("a predecessor provenance schema must be refused");
        assert!(
            older_error.to_string().contains(&format!(
                "expected {}",
                super::ARCHIVE_PROVENANCE_SCHEMA_VERSION
            )),
            "v{older_version}: {older_error}"
        );
    }
}

#[test]
fn server_count_preparation_policy_is_bound_to_archive_identity() {
    let mut run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(json!({
        "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts", "cfg": {},
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .unwrap();
    run.cfg.endpoint = Some(
        aiperf_core::config::model::endpoint::Endpoint::materialized(
            "chat",
            vec!["http://localhost:8000".into()],
        ),
    );
    let client = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&TokenizerSpec::default()),
    );
    super::check_archive_provenance_compatible(
        &client,
        &run,
        "scheduled",
        "http",
        Some(&TokenizerSpec::default()),
    )
    .unwrap();
    run.cfg.endpoint.as_mut().unwrap().use_server_token_count = true;
    let server = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&TokenizerSpec::default()),
    );
    assert_ne!(
        client["materialization_config_blake3"],
        server["materialization_config_blake3"]
    );
    assert!(
        super::check_archive_provenance_compatible(
            &client,
            &run,
            "scheduled",
            "http",
            Some(&TokenizerSpec::default())
        )
        .unwrap_err()
        .to_string()
        .contains("materialization_config_blake3")
    );
    run.cfg.endpoint.as_mut().unwrap().use_server_token_count = false;
    assert!(
        super::check_archive_provenance_compatible(
            &server,
            &run,
            "scheduled",
            "http",
            Some(&TokenizerSpec::default())
        )
        .unwrap_err()
        .to_string()
        .contains("materialization_config_blake3")
    );
}

#[test]
fn archive_rejects_predecessor_preparation_semantics() {
    let run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(json!({
        "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts", "cfg": {},
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .unwrap();
    let tokenizer = TokenizerSpec::default();
    let current = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&tokenizer),
    );
    assert_eq!(
        current["preparation_semantics_version"],
        json!(super::ARCHIVE_PREPARATION_SEMANTICS_VERSION)
    );
    super::check_archive_provenance_compatible(
        &current,
        &run,
        "scheduled",
        "http",
        Some(&tokenizer),
    )
    .unwrap();

    let mut missing = current.clone();
    missing
        .as_object_mut()
        .unwrap()
        .remove("preparation_semantics_version");
    let error = super::check_archive_provenance_compatible(
        &missing,
        &run,
        "scheduled",
        "http",
        Some(&tokenizer),
    )
    .expect_err("preparation semantics are required");
    assert!(
        error.to_string().contains("preparation_semantics_version"),
        "{error}"
    );

    let mut predecessor = current;
    predecessor["preparation_semantics_version"] = json!(0);
    let error = super::check_archive_provenance_compatible(
        &predecessor,
        &run,
        "scheduled",
        "http",
        Some(&tokenizer),
    )
    .expect_err("a predecessor preparation-semantic version must be refused");
    assert!(
        error.to_string().contains("preparation_semantics_version"),
        "{error}"
    );
}

#[test]
fn effective_cache_seed_is_provenance_not_authored_compatibility_identity() {
    let mut run: aiperf_core::config::model::BenchmarkRun = serde_json::from_value(json!({
        "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts", "cfg": {},
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .unwrap();
    let mut provenance = super::build_archive_config_provenance(
        &run,
        "scheduled",
        "http",
        "Scheduled",
        Some(&TokenizerSpec::default()),
    );
    super::check_archive_provenance_compatible(
        &provenance,
        &run,
        "scheduled",
        "http",
        Some(&TokenizerSpec::default()),
    )
    .unwrap();
    assert_eq!(
        super::archive_effective_random_seed(&provenance).unwrap(),
        None
    );
    for seed in [0, u64::MAX] {
        provenance["effective_random_seed"] = json!(seed);
        assert_eq!(
            super::archive_effective_random_seed(&provenance).unwrap(),
            Some(seed)
        );
        super::check_archive_provenance_compatible(
            &provenance,
            &run,
            "scheduled",
            "http",
            Some(&TokenizerSpec::default()),
        )
        .unwrap();
        assert_eq!(run.random_seed, None);
    }
    for malformed in [json!(-1), json!(0.5), json!("secret-not-a-seed")] {
        provenance["effective_random_seed"] = malformed;
        let error = super::archive_effective_random_seed(&provenance).unwrap_err();
        assert!(!error.to_string().contains("secret-not-a-seed"));
    }
    run.random_seed = Some(0);
    assert!(
        super::check_archive_provenance_compatible(
            &provenance,
            &run,
            "scheduled",
            "http",
            Some(&TokenizerSpec::default())
        )
        .unwrap_err()
        .to_string()
        .contains("materialization_config_blake3")
    );
}

#[test]
fn source_urls_remain_distinct_while_credentials_and_endpoint_urls_do_not() {
    let mut first = json!({
        "datasets": [{"source": {"url": "https://user:pass@data.example/a?token=one"}}],
        "endpoint_profiles": {"default": {"url": "http://server-a"}},
    });
    let mut same_source = json!({
        "datasets": [{"source": {"url": "https://other:secret@data.example/a?token=two"}}],
        "endpoint_profiles": {"default": {"url": "http://server-b"}},
    });
    let mut different_source = json!({
        "datasets": [{"source": {"url": "https://data.example/b"}}],
        "endpoint_profiles": {"default": {"url": "http://server-b"}},
    });
    for value in [&mut first, &mut same_source, &mut different_source] {
        super::redact_endpoint_locations(&mut value["endpoint_profiles"]);
        super::redact_materialization_credentials(value);
    }
    assert_eq!(first, same_source);
    assert_ne!(first, different_source);
    assert!(!first.to_string().contains("token="));
    assert!(!first.to_string().contains("pass"));
}

#[test]
fn scheduled_round_trip_preserves_dataset_and_agentic_topology() {
    let mut source = aiperf_workloads::scheduling::agentic_tree::test_support::source_fixture();
    for (turn, (hit, total)) in source.iter_mut().flat_map(|row| &mut row.turns).zip([
        (1, 2),
        (-7, 0),
        (999, 10),
        (90, 100),
        (-2, -5),
    ]) {
        turn.theoretical_prefix_cache_hit_blocks = hit;
        turn.theoretical_prefix_cache_total_blocks = total;
    }
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &source,
        true,
        true,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let trees = aiperf_workloads::scheduling::agentic_tree::build_tree_specs(&source).unwrap();
    let lanes = aiperf_workloads::scheduling::agentic_tree::test_support::lane_fixture(&source);
    let plan = NativeDatasetPlan::PreparedLinear(PreparedDatasetInput {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: Some(17),
        default_output_tokens: 64,
        skip_inputs_json: true,
        cache_bust_target: None,
        cache_bust_media_uuids: false,
        agentic_cache_bust_target: Some(
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix,
        ),
        agentic_trees: Arc::new(trees.clone()),
        agentic_lanes: Arc::new(lanes.clone()),
        warmup_handoff: empty_warmup_handoff_carrier(),
        remote_provenance: None,
        end_conversation_on_truncation: false,
    });
    for target in [
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemPrefix,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::SystemSuffix,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
    ] {
        let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
            &source,
            true,
            true,
            target,
            aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
        )
        .unwrap();
        let candidate = NativeDatasetPlan::PreparedLinear(PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: Some(17),
            default_output_tokens: 64,
            skip_inputs_json: true,
            cache_bust_target: None,
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: Some(target),
            agentic_trees: Arc::new(trees.clone()),
            agentic_lanes: Arc::new(lanes.clone()),
            warmup_handoff: empty_warmup_handoff_carrier(),
            remote_provenance: None,
            end_conversation_on_truncation: false,
        });
        let encoded = RuntimePreparedInputSnapshot::from_dataset_plan(&candidate)
            .unwrap()
            .encode()
            .unwrap();
        let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
        assert_eq!(decoded.encode().unwrap(), encoded);
        let NativeDatasetPlan::PreparedLinear(restored) =
            decoded.restore(evaluator_factory()).unwrap()
        else {
            panic!("scheduled snapshot restored as another workload kind");
        };
        assert_eq!(restored.agentic_cache_bust_target, Some(target));
        assert!(restored.cache_bust_target.is_none());
    }
    let snapshot = RuntimePreparedInputSnapshot::from_dataset_plan(&plan).unwrap();
    let encoded = snapshot.encode().unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
    assert_eq!(decoded.encode().unwrap(), encoded);
    let NativeDatasetPlan::PreparedLinear(restored) = decoded.restore(evaluator_factory()).unwrap()
    else {
        panic!("expected canonical scheduled input");
    };
    assert_eq!(restored.random_seed, Some(17));
    assert_eq!(restored.default_output_tokens, 64);
    assert!(restored.skip_inputs_json);
    assert_eq!(restored.agentic_trees.as_ref(), &trees);
    assert_eq!(restored.agentic_lanes.as_ref(), &lanes);
    assert_eq!(restored.agentic_lanes.recycle_roots, ["root"]);
    assert!(restored.resident_endpoint_binding.is_none());
    assert_eq!(restored.dataset.conversations()[0].turns.len(), 3);
    assert!(
        restored.dataset.conversations()[0].turns[1]
            .message_program
            .is_some()
    );
    let super::SnapshotDescriptor::Scheduled {
        agentic_source_program_version,
        ..
    } = &snapshot.descriptor
    else {
        panic!("unexpected test case")
    };
    assert_eq!(*agentic_source_program_version, Some(5));
    for version in [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(6)] {
        let mut forged = snapshot.clone();
        let super::SnapshotDescriptor::Scheduled {
            agentic_source_program_version,
            ..
        } = &mut forged.descriptor
        else {
            panic!("unexpected test case")
        };
        *agentic_source_program_version = version;
        let error = forged.encode().unwrap_err().to_string();
        assert!(
            error.contains("canonical source-program/original-index"),
            "{error}"
        );
        assert!(error.contains("aiperf cache create"), "{error}");
    }
    // A valid outer hash must not let a pre-policy source version through
    // the consumer, either. Same-width JSON edit preserves framing lengths.
    let mut stale = snapshot.encode().unwrap();
    let needle = b"\"agentic_source_program_version\":5";
    let offset = stale
        .windows(needle.len())
        .position(|bytes| bytes == needle)
        .unwrap();
    stale[offset + needle.len() - 1] = b'4';
    let footer = stale.len() - 32;
    let digest = blake3::hash(&stale[..footer]);
    stale[footer..].copy_from_slice(digest.as_bytes());
    let error = RuntimePreparedInputSnapshot::decode(&stale)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("canonical source-program/original-index"),
        "{error}"
    );
    // Forge a structurally intact v4 archive with the pre-window dataset
    // descriptor. Recompute its inner framing/hash so rejection proves the
    // required logical-window contract, not merely an integrity failure.
    let bytes = &snapshot.payload;
    assert_eq!(&bytes[..8], b"AIPDS\0\0\0");
    let descriptor_len = u64::from_le_bytes(bytes[12..20].try_into().unwrap()) as usize;
    let mut descriptor: serde_json::Value =
        serde_json::from_slice(&bytes[28..28 + descriptor_len]).unwrap();
    for conversation in descriptor["conversations"].as_array_mut().unwrap() {
        for turn in conversation["turns"].as_array_mut().unwrap() {
            turn.as_object_mut().unwrap().remove("message_window");
        }
    }
    let descriptor = serde_json::to_vec(&descriptor).unwrap();
    let segments = &bytes[28 + descriptor_len..bytes.len() - 32];
    let mut payload = bytes[..12].to_vec();
    payload.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
    payload.extend_from_slice(&(segments.len() as u64).to_le_bytes());
    payload.extend_from_slice(&descriptor);
    payload.extend_from_slice(segments);
    let digest = blake3::hash(&payload);
    payload.extend_from_slice(digest.as_bytes());
    let mut forged = snapshot.clone();
    forged.payload = payload;
    let error = forged.encode().unwrap_err().to_string();
    assert!(error.contains("explicit logical window"), "{error}");
    let mut descriptor = serde_json::to_value(&snapshot.descriptor).unwrap();
    descriptor["agentic_trees"][0]
        .as_object_mut()
        .unwrap()
        .remove("prefix_cache_blocks_by_member");
    assert!(serde_json::from_value::<super::SnapshotDescriptor>(descriptor).is_err());
    let mut forged = snapshot.clone();
    let super::SnapshotDescriptor::Scheduled { agentic_trees, .. } = &mut forged.descriptor else {
        panic!("unexpected test case")
    };
    agentic_trees[0]
        .prefix_cache_blocks_by_member
        .get_mut("child")
        .unwrap()
        .pop();
    assert!(forged.encode().is_err());
    for field in [
        "agentic_source_program_version",
        "agentic_lanes",
        "agentic_trees",
    ] {
        let mut descriptor = serde_json::to_value(&snapshot.descriptor).unwrap();
        descriptor.as_object_mut().unwrap().remove(field);
        if let Ok(descriptor) = serde_json::from_value::<super::SnapshotDescriptor>(descriptor) {
            let forged = RuntimePreparedInputSnapshot {
                descriptor,
                payload: snapshot.payload.clone(),
            };
            assert!(forged.encode().is_err(), "missing {field} must fail closed");
        }
    }
    let mut descriptor = serde_json::to_value(&snapshot.descriptor).unwrap();
    descriptor["agentic_reset_context_version"] = json!(2);
    assert!(serde_json::from_value::<super::SnapshotDescriptor>(descriptor).is_err());
    let mut forged = snapshot.clone();
    let super::SnapshotDescriptor::Scheduled { agentic_lanes, .. } = &mut forged.descriptor else {
        panic!("unexpected test case")
    };
    agentic_lanes.lanes[0].completed_prefixes.remove("child");
    assert!(forged.encode().is_err());
    let mut forged = snapshot.clone();
    let super::SnapshotDescriptor::Scheduled { agentic_trees, .. } = &mut forged.descriptor else {
        panic!("unexpected test case")
    };
    agentic_trees[0].recorded_intervals[0].api_time_ms = Some(99.0);
    assert!(forged.encode().is_err());
}

#[test]
fn canonical_archive_skips_missing_metadata_without_losing_branch_occurrences() {
    let source = aiperf_workloads::scheduling::agentic_tree::test_support::ghost_source_fixture();
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        &source,
        false,
        false,
        aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let trees = aiperf_workloads::scheduling::agentic_tree::build_tree_specs(&source).unwrap();
    let lanes = aiperf_workloads::scheduling::agentic_tree::test_support::lane_fixture(&source);
    let plan = NativeDatasetPlan::PreparedLinear(PreparedDatasetInput {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        detected_input_format: None,
        random_seed: Some(7),
        default_output_tokens: 8,
        skip_inputs_json: false,
        cache_bust_target: None,
        cache_bust_media_uuids: false,
        agentic_cache_bust_target: Some(
            aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
        ),
        agentic_trees: Arc::new(trees.clone()),
        agentic_lanes: Arc::new(lanes.clone()),
        warmup_handoff: empty_warmup_handoff_carrier(),
        remote_provenance: None,
        end_conversation_on_truncation: false,
    });
    let snapshot = RuntimePreparedInputSnapshot::from_dataset_plan(&plan).unwrap();
    let encoded = snapshot.encode().unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
    let NativeDatasetPlan::PreparedLinear(restored) = decoded.restore(evaluator_factory()).unwrap()
    else {
        panic!("expected canonical scheduled input");
    };
    assert_eq!(restored.agentic_trees.as_ref(), &trees);
    assert_eq!(restored.agentic_lanes.as_ref(), &lanes);
    assert_eq!(
        restored.agentic_trees[0].branches[0].child_session_ids,
        ["ghost", "child", "child"]
    );
    assert_eq!(restored.agentic_trees[0].children, ["child"]);
    assert_eq!(
        restored.agentic_trees[0].joins[0].required_children,
        ["child", "child"]
    );
    assert_eq!(restored.agentic_lanes.lanes[0].members.len(), 3);
    let mut forged = snapshot.clone();
    let super::SnapshotDescriptor::Scheduled { agentic_lanes, .. } = &mut forged.descriptor else {
        panic!("unexpected test case")
    };
    agentic_lanes.lanes[0]
        .completed_prefixes
        .insert("ghost".into(), 0);
    assert!(forged.encode().is_err());
    let mut forged = snapshot;
    let super::SnapshotDescriptor::Scheduled { agentic_trees, .. } = &mut forged.descriptor else {
        panic!("unexpected test case")
    };
    agentic_trees[0].joins[0]
        .required_children
        .insert(0, "ghost".into());
    assert!(forged.encode().is_err());
}

/// Encode a Scheduled descriptor without a target, independent of the
/// current DTO encoder, to pin both byte acceptance and policy refusal.
fn scheduled_snapshot_without_target(trees: &[TreeSpec]) -> Vec<u8> {
    let mut store = LayeredSegmentBuilder::new();
    let body = store
        .intern_raw(Bytes::from_static(br#"{"input":"cached"}"#))
        .unwrap();
    let mut conversation = Conversation::new("root");
    conversation.turns.push(Turn {
        body: smallvec::smallvec![body],
        ..Turn::default()
    });
    let dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap();
    let payload =
        aiperf_workloads::dataset::snapshot::PreparedDatasetSnapshot::from_dataset(&dataset)
            .unwrap()
            .encode()
            .unwrap();
    let descriptor = format!(
        "{{\"workload_kind\":\"scheduled\",\"random_seed\":null,\"default_output_tokens\":1,\"skip_inputs_json\":false,\"agentic_trees\":{}}}",
        serde_json::to_string(trees).unwrap(),
    );
    let mut bytes = Vec::new();
    bytes.extend_from_slice(super::MAGIC);
    bytes.extend_from_slice(&super::FORMAT_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(descriptor.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(descriptor.as_bytes());
    bytes.extend_from_slice(&payload);
    bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
    bytes
}

#[test]
fn ordinary_marker_policy_round_trips_without_agentic_reset_claims() {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;

    for target in [
        CacheBustTarget::SystemPrefix,
        CacheBustTarget::SystemSuffix,
        CacheBustTarget::FirstTurnPrefix,
        CacheBustTarget::FirstTurnSuffix,
        CacheBustTarget::WarmupIsolationSystem,
        CacheBustTarget::WarmupIsolationFirstTurn,
    ] {
        let old =
            RuntimePreparedInputSnapshot::decode(&scheduled_snapshot_without_target(&[])).unwrap();
        let mut plan = old.restore(evaluator_factory()).unwrap();
        let NativeDatasetPlan::PreparedLinear(input) = &mut plan else {
            panic!("unexpected test case");
        };
        input.cache_bust_target = Some(target);
        let snapshot = RuntimePreparedInputSnapshot::from_dataset_plan(&plan).unwrap();
        let SnapshotDescriptor::Scheduled {
            agentic_cache_bust_target,
            agentic_source_program_version,
            ..
        } = &snapshot.descriptor
        else {
            panic!("unexpected test case");
        };
        assert!(agentic_cache_bust_target.is_none());
        assert!(agentic_source_program_version.is_none());
        let decoded = RuntimePreparedInputSnapshot::decode(&snapshot.encode().unwrap()).unwrap();
        let NativeDatasetPlan::PreparedLinear(restored) =
            decoded.restore(evaluator_factory()).unwrap()
        else {
            panic!("unexpected test case");
        };
        assert_eq!(restored.cache_bust_target, Some(target));
        assert_eq!(restored.marker_target(), Some(target));
        assert!(restored.agentic_cache_bust_target.is_none());
        let NativeDatasetPlan::PreparedLinear(input) = &mut plan else {
            panic!("unexpected test case");
        };
        input.agentic_cache_bust_target = Some(target);
        assert!(
            RuntimePreparedInputSnapshot::from_dataset_plan(&plan)
                .unwrap_err()
                .to_string()
                .contains("mixes ordinary and agentic")
        );
    }
}

#[test]
fn ordinary_scheduled_archive_without_target_remains_byte_identical() {
    let old_bytes = scheduled_snapshot_without_target(&[]);
    let snapshot = RuntimePreparedInputSnapshot::decode(&old_bytes).unwrap();
    assert_eq!(snapshot.encode().unwrap(), old_bytes);
    let NativeDatasetPlan::PreparedLinear(input) = snapshot.restore(evaluator_factory()).unwrap()
    else {
        panic!("unexpected test case");
    };
    assert_eq!(input.cache_bust_target, None);
    assert!(!input.cache_bust_media_uuids);

    let request = [9u8; 32];
    let mut corpus = snapshot.clone();
    let SnapshotDescriptor::Scheduled {
        resolved_loader, ..
    } = &mut corpus.descriptor
    else {
        panic!("unexpected test case")
    };
    *resolved_loader = Some(super::ResolvedLoaderMetadata {
        version: 3,
        detected_input_format: None,
        graph_request: Some(request),
    });
    let encoded = corpus.encode().unwrap();
    let without_field = encoded_without_descriptor_field(&encoded, "cache_bust_media_uuids");
    let decoded = RuntimePreparedInputSnapshot::decode(&without_field).unwrap();
    let restored = decoded.restore_scheduled_corpus(request).unwrap();
    assert!(!restored.cache_bust_media_uuids);

    assert_eq!(
        RuntimePreparedInputSnapshot::from_dataset_plan(&NativeDatasetPlan::PreparedLinear(input))
            .unwrap()
            .encode()
            .unwrap(),
        old_bytes
    );
}

#[test]
fn non_current_runtime_archive_version_is_refused_before_payload_decode() {
    let mut bytes = Vec::from(*super::MAGIC);
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    bytes.extend_from_slice(&0_u64.to_le_bytes());
    let digest = blake3::hash(&bytes);
    bytes.extend_from_slice(digest.as_bytes());
    let error = RuntimePreparedInputSnapshot::decode(&bytes)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("unsupported runtime prepared-input snapshot version 4"),
        "{error}"
    );
}

#[test]
fn agentic_scheduled_archive_without_target_requires_regeneration() {
    let trees = aiperf_workloads::scheduling::agentic_tree::build_tree_specs(
        &aiperf_workloads::scheduling::agentic_tree::test_support::source_fixture(),
    )
    .unwrap();
    let old_bytes = scheduled_snapshot_without_target(&trees);
    let error = RuntimePreparedInputSnapshot::decode(&old_bytes)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("scheduled agentic prepared-input archive"),
        "{error}"
    );
    assert!(
        error.contains("canonical source-program/original-index"),
        "{error}"
    );
    assert!(
        error.contains("aiperf cache create -f CONFIG -o ARCHIVE"),
        "{error}"
    );
}

#[test]
fn static_accuracy_refuses_descriptor_only_archive() {
    let plan = NativeDatasetPlan::StaticAccuracy(NativeStaticAccuracyPlan {
        benchmark: "fixture".to_owned(),
        tasks: Some(vec!["task-a".to_owned()]),
        n_shots: Some(2),
        enable_cot: Some(true),
        grader: Some("strict".to_owned()),
        system_prompt: Some("answer".to_owned()),
        verbose: true,
        process: StaticAccuracyEvaluatorProcessSpec {
            python_executable: "/usr/bin/python3".into(),
            worker_module: "aiperf.evaluator".to_owned(),
            grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
            grader_pool_start: crate::capture::accuracy::native::GraderPoolStart::AtLoad,
        },
        evaluator_factory: evaluator_factory(),
        prepared: None,
    });
    assert!(RuntimePreparedInputSnapshot::from_dataset_plan(&plan).is_err());
}

#[test]
fn static_accuracy_round_trip_preserves_private_grading_input() {
    let prepared: aiperf_results::accuracy::protocol::EvaluatorPreparedArchive =
        serde_json::from_value(json!({
            "identity": {
                "protocol": 1,
                "worker_version": "fixture",
                "python_version": "3.13",
                "python_executable": "/usr/bin/python3",
                "packages": {"fixture": "1"},
                "worker_source_sha256": "a".repeat(64),
                "dependency_lock_sha256": "b".repeat(64),
                "capabilities": ["load", "next_problems", "grade_batch", "shutdown"]
            },
            "loaded": {
                "benchmark": "fixture",
                "problem_count": 1,
                "dataset": {"provider": "fixture", "benchmark": "fixture", "evaluation_splits": []},
                "grader": "FixtureGrader"
            },
            "config": {"seed": 7},
            "grader_override": null,
            "items": [{
                "problem": {
                    "problem_id": "opaque-1",
                    "task": "task",
                    "prompt": "question",
                    "messages": [{"role": "user", "content": "question"}],
                    "generation": {"max_tokens": 2, "temperature": 0.0, "top_p": 1.0}
                },
                "ground_truth": "private grading truth"
            }]
        }))
        .unwrap();
    let plan = NativeDatasetPlan::StaticAccuracy(NativeStaticAccuracyPlan {
        benchmark: "fixture".to_owned(),
        tasks: None,
        n_shots: None,
        enable_cot: None,
        grader: None,
        system_prompt: None,
        verbose: false,
        process: StaticAccuracyEvaluatorProcessSpec {
            python_executable: "/usr/bin/python3".into(),
            worker_module: "aiperf.evaluator".to_owned(),
            grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
            grader_pool_start: crate::capture::accuracy::native::GraderPoolStart::AtLoad,
        },
        evaluator_factory: evaluator_factory(),
        prepared: Some(Arc::new(prepared)),
    });
    let encoded = RuntimePreparedInputSnapshot::from_dataset_plan(&plan)
        .unwrap()
        .encode()
        .unwrap();
    let restored = RuntimePreparedInputSnapshot::decode(&encoded)
        .unwrap()
        .restore(evaluator_factory())
        .unwrap();
    let NativeDatasetPlan::StaticAccuracy(restored) = restored else {
        panic!("expected static accuracy");
    };
    assert_eq!(
        restored.prepared.unwrap().items[0].ground_truth,
        "private grading truth"
    );
}

fn raw_body_snapshot(body: &[u8]) -> RuntimePreparedInputSnapshot {
    raw_body_snapshot_with_remote_provenance(body, None)
}

fn remote_provenance_fixture() -> serde_json::Map<String, serde_json::Value> {
    serde_json::from_value(json!({
        "source_url": "https://datasets.example/corpus.jsonl",
        "revision": "0123456789abcdef",
        "download_blake3": "blake3:fixture"
    }))
    .unwrap()
}

fn raw_body_snapshot_with_remote_provenance(
    body: &[u8],
    remote_provenance: Option<serde_json::Map<String, serde_json::Value>>,
) -> RuntimePreparedInputSnapshot {
    let mut store = LayeredSegmentBuilder::new();
    let body = store.intern_raw(Bytes::copy_from_slice(body)).unwrap();
    let mut conversation = Conversation::new("raw-body");
    conversation.turns.push(Turn {
        body: smallvec::smallvec![body],
        ..Turn::default()
    });
    let dataset = Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap();
    RuntimePreparedInputSnapshot::from_dataset_plan(&NativeDatasetPlan::PreparedLinear(
        PreparedDatasetInput {
            dataset: Arc::new(dataset),
            resident_endpoint_binding: None,
            detected_input_format: None,
            random_seed: Some(17),
            default_output_tokens: 16,
            skip_inputs_json: false,
            cache_bust_target: None,
            cache_bust_media_uuids: false,
            agentic_cache_bust_target: None,
            agentic_trees: Arc::new(Vec::new()),
            agentic_lanes: Arc::default(),
            warmup_handoff: empty_warmup_handoff_carrier(),
            remote_provenance,
            end_conversation_on_truncation: false,
        },
    ))
    .unwrap()
}

#[test]
fn scheduled_round_trip_preserves_remote_provenance() {
    let provenance = remote_provenance_fixture();
    let encoded = raw_body_snapshot_with_remote_provenance(
        br#"{"input":"scheduled provenance"}"#,
        Some(provenance.clone()),
    )
    .encode()
    .unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
    let NativeDatasetPlan::PreparedLinear(restored) = decoded.restore(evaluator_factory()).unwrap()
    else {
        panic!("scheduled snapshot restored as another workload kind");
    };
    assert_eq!(restored.remote_provenance, Some(provenance));
}

/// Proves an in-memory sealed snapshot, NOT archive save/load proof.
/// Archive owners: the `aiperf` binary's cache tests,
/// the `aiperf` dataset-cache-archive e2e suite,
/// and the engine online-execution tests.
#[test]
fn raw_body_snapshot_restore_recapture_preserves_exact_bytes_and_stored_seal() {
    // Both spellings are valid, semantically identical JSON. The seal must bind
    // their exact bytes, not a parsed or reserialized view of the request body.
    const BODY: &[u8] = b"{ \"input\": \"raw\\u0020bytes\", \"n\": 1 }\r\n";
    let mut changed = BODY.to_vec();
    changed[1] = b'\t';
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(BODY).unwrap(),
        serde_json::from_slice::<serde_json::Value>(&changed).unwrap(),
    );
    assert_eq!(BODY.iter().zip(&changed).filter(|(a, b)| a != b).count(), 1);

    let mut seals = Vec::new();
    for body in [BODY, changed.as_slice()] {
        let encoded = raw_body_snapshot(body).encode().unwrap();
        let footer = encoded.len() - super::DIGEST_BYTES;
        let stored_seal = &encoded[footer..];
        assert_eq!(stored_seal, blake3::hash(&encoded[..footer]).as_bytes());

        // This proves the snapshot member's codec, not tar+zstd persistence or
        // authenticity: an author who can replace the bytes can reseal them.
        let loaded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
        assert_eq!(loaded.encode().unwrap(), encoded);
        let restored = loaded.restore(evaluator_factory()).unwrap();
        let NativeDatasetPlan::PreparedLinear(input) = &restored else {
            panic!("a scheduled snapshot must restore as a scheduled plan");
        };
        let handles = &input.dataset.conversations()[0].turns[0].body;
        assert_eq!(handles.len(), 1);
        let segments = input.dataset.segments();
        assert_eq!(
            segments.bytes(segments.view(handles[0]).unwrap()).unwrap(),
            body
        );

        let recaptured = RuntimePreparedInputSnapshot::from_dataset_plan(&restored)
            .unwrap()
            .encode()
            .unwrap();
        assert_eq!(recaptured, encoded, "restore/re-capture must be byte-exact");
        assert_eq!(&recaptured[footer..], stored_seal);
        seals.push(stored_seal.to_vec());
    }
    assert_ne!(
        seals[0], seals[1],
        "one changed byte of valid prepared content must change the stored seal",
    );
}

#[test]
fn raw_body_snapshot_rejects_unresealed_content_corruption() {
    const BODY: &[u8] = b"{ \"input\": \"raw\\u0020bytes\", \"n\": 1 }\r\n";
    let mut encoded = raw_body_snapshot(BODY).encode().unwrap();
    let offset = encoded
        .windows(BODY.len())
        .position(|bytes| bytes == BODY)
        .expect("the snapshot must contain the verbatim request body");
    // Same valid JSON edit as the positive control, but without updating any
    // nested or outer seals. The outer snapshot must reject it before restore.
    encoded[offset + 1] = b'\t';
    let error = RuntimePreparedInputSnapshot::decode(&encoded).unwrap_err();
    // The nested dataset codec has a similarly worded integrity error. Pin the
    // outer error class so its check cannot be removed behind that fallback.
    assert!(
        matches!(
            &error,
            super::RuntimePreparedInputSnapshotError::Invalid(message)
                if message == "snapshot integrity hash mismatch"
        ),
        "{error}"
    );
}

#[test]
fn decode_rejects_corruption_and_limits_before_restore() {
    let mut encoded = scheduled_snapshot_without_target(&[]);
    encoded[20] ^= 0x80;
    assert!(RuntimePreparedInputSnapshot::decode(&encoded).is_err());

    let limits = RuntimePreparedInputSnapshotLimits {
        max_snapshot_bytes: encoded.len() - 1,
        ..RuntimePreparedInputSnapshotLimits::default()
    };
    assert!(RuntimePreparedInputSnapshot::decode_with_limits(&encoded, limits).is_err());
}

#[test]
fn graph_round_trip_preserves_remote_provenance() {
    let provenance = remote_provenance_fixture();
    let bundle = aiperf_core::model::graph::input::GraphInputBundle {
        programs: Vec::new(),
        segments: Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "remote_provenance".into(),
            root_count: 0,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let plan = NativeDatasetPlan::Graph(Box::new(aiperf_workloads::plan::GraphDatasetPlan {
        input: Arc::new(bundle),
        remote_provenance: Some(provenance.clone()),
        random_seed: Some(1),
        default_output_tokens: 1,
        bind_default_output_tokens: false,
        allow_dataset_wrap: false,
        t_star_window: Default::default(),
        cache_bust_target: Default::default(),
        cache_bust_media_uuids: true,
        system_prompt: None,
        ignore_trace_delays: false,
        system_idle_gap_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        replay_resume: false,
        playback_output: None,
        plan_fidelity_gate: false,
        catalog: None,
        lazy_recipe: None,
        loop_plan: None,
    }));
    let encoded = RuntimePreparedInputSnapshot::from_dataset_plan(&plan)
        .unwrap()
        .encode()
        .unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
    let NativeDatasetPlan::Graph(restored) = decoded.restore(evaluator_factory()).unwrap() else {
        panic!("graph snapshot restored as another workload kind");
    };
    assert_eq!(restored.remote_provenance, Some(provenance));
}

/// A corpus snapshot's recorded format must equal the format sealed inside its
/// graph payload; validation reads that format from one decode, not a restore.
#[test]
fn graph_corpus_format_must_match_sealed_payload() {
    let segments = LayeredSegmentBuilder::new().freeze().unwrap();
    let bundle = aiperf_core::model::graph::input::GraphInputBundle {
        programs: Vec::new(),
        segments: Arc::new(segments),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "sealed_format".into(),
            root_count: 0,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let dataset = NativeDatasetPlan::Graph(Box::new(aiperf_workloads::plan::GraphDatasetPlan {
        input: Arc::new(bundle),
        remote_provenance: None,
        random_seed: Some(1),
        default_output_tokens: 1,
        bind_default_output_tokens: false,
        allow_dataset_wrap: false,
        t_star_window: Default::default(),
        cache_bust_target: Default::default(),
        cache_bust_media_uuids: true,
        system_prompt: None,
        ignore_trace_delays: false,
        system_idle_gap_cap_seconds: None,
        trace_idle_gap_cap_seconds: None,
        replay_resume: false,
        playback_output: None,
        plan_fidelity_gate: false,
        catalog: None,
        lazy_recipe: None,
        loop_plan: None,
    }));
    let request = [7u8; 32];
    let mut snapshot = RuntimePreparedInputSnapshot::from_dataset_plan(&dataset).unwrap();
    let SnapshotDescriptor::Graph {
        resolved_loader, ..
    } = &mut snapshot.descriptor
    else {
        panic!("graph plan must capture a graph descriptor");
    };
    *resolved_loader = Some(super::ResolvedLoaderMetadata {
        version: 3,
        detected_input_format: Some("sealed_format".into()),
        graph_request: Some(request),
    });
    snapshot.validate_semantics().unwrap();
    assert_eq!(snapshot.resolved_input_format(), Some("sealed_format"));
    let restored = snapshot.restore_graph_corpus(request).unwrap();
    let NativeDatasetPlan::Graph(restored) = restored else {
        panic!("graph snapshot must restore a graph plan");
    };
    assert!(restored.remote_provenance.is_none());
    assert!(restored.cache_bust_media_uuids);
    let SnapshotDescriptor::Graph {
        cache_bust_media_uuids,
        ..
    } = &mut snapshot.descriptor
    else {
        panic!("unexpected test case")
    };
    *cache_bust_media_uuids = false;
    let encoded = snapshot.encode().unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&encoded).unwrap();
    let restored = decoded.restore_graph_corpus(request).unwrap();
    let NativeDatasetPlan::Graph(restored) = restored else {
        panic!("default-off graph snapshot must restore a graph plan");
    };
    assert!(!restored.cache_bust_media_uuids);

    let without_field = encoded_without_descriptor_field(&encoded, "cache_bust_media_uuids");
    let decoded = RuntimePreparedInputSnapshot::decode(&without_field).unwrap();
    let restored = decoded.restore_graph_corpus(request).unwrap();
    let NativeDatasetPlan::Graph(restored) = restored else {
        panic!("archive without media policy must restore a graph plan");
    };
    assert!(!restored.cache_bust_media_uuids);

    let mut forged = snapshot.clone();
    let SnapshotDescriptor::Graph {
        resolved_loader: Some(metadata),
        ..
    } = &mut forged.descriptor
    else {
        panic!("graph corpus must carry resolved loader metadata");
    };
    metadata.detected_input_format = Some("other_format".into());
    let error = forged.validate_semantics().unwrap_err().to_string();
    assert!(error.contains("differs from sealed payload"), "{error}");
    assert!(forged.encode().is_err());
    // Do not assert on `restore_graph_corpus` here. `validate_corpus` checks only
    // corpus metadata — by design, so a restore does not repeat the whole
    // semantic pass — and a snapshot reaches a worker through `decode`, which
    // does run `validate_semantics`. The wire path is what must reject a forged
    // descriptor, and `encode` above is that path's first half.

    let mut missing = snapshot;
    let SnapshotDescriptor::Graph {
        resolved_loader: Some(metadata),
        ..
    } = &mut missing.descriptor
    else {
        panic!("unexpected test case");
    };
    metadata.detected_input_format = None;
    assert!(missing.validate_semantics().is_err());
}

const PINNED_VERSION: &str = "etag:\"v1\"";
const ARCHIVED_SHA: &str = "aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11aa11";
const OTHER_SHA: &str = "bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22bb22";
/// Credential-bearing authored reference: refusals must never echo it.
const SECRET_REF: &str = "https://user:hunter2@datasets.example/trace.jsonl?token=abc";

fn remote_file_run(
    path: &str,
    version: Option<&str>,
    sha256: Option<&str>,
) -> aiperf_core::config::model::BenchmarkRun {
    let mut dataset = json!({
        "type": "file",
        "format": "mooncake_trace",
        "sampling": "sequential",
        "options": {},
        "path": path,
    });
    if let Some(version) = version {
        dataset["resolved_version"] = json!(version);
    }
    if let Some(sha256) = sha256 {
        dataset["resolved_sha256"] = json!(sha256);
    }
    serde_json::from_value(json!({
        "benchmark_id": "bench", "artifact_dir": "/tmp/artifacts",
        "cfg": {"datasets": [dataset]},
        "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .expect("decode remote file BenchmarkRun")
}

fn archived_remote_provenance(
    version: Option<&str>,
    file_digests: &[&str],
) -> serde_json::Map<String, serde_json::Value> {
    let mut provenance = json!({
        "source_type": "remote_file",
        "ref": aiperf_core::model::exchange::redact::redact_url(SECRET_REF),
        "pinned_ref": "https://datasets.example/trace.jsonl#v1",
        "format": "mooncake_trace",
        "files": file_digests
            .iter()
            .map(|sha256| json!({"path": "trace.jsonl", "sha256": sha256, "size_bytes": 1}))
            .collect::<Vec<_>>(),
        "manifest_sha256": null,
    });
    if let Some(version) = version {
        provenance["resolved_version"] = json!(version);
    }
    serde_json::from_value(provenance).unwrap()
}

/// The parent's access-stage pins are execution constraints, not authored
/// materialization identity: a cache-created (unpinned) archive must match a
/// pinned profile run of the same authored source, while the source itself
/// stays part of the identity.
#[test]
fn access_stage_pins_do_not_change_the_materialization_digest() {
    let tokenizer = TokenizerSpec::default();
    let digest = |run: &aiperf_core::config::model::BenchmarkRun| {
        materialization_config_digest(run, Some(&tokenizer))
    };
    let unpinned = digest(&remote_file_run(SECRET_REF, None, None));
    assert_eq!(
        unpinned,
        digest(&remote_file_run(
            SECRET_REF,
            Some(PINNED_VERSION),
            Some(ARCHIVED_SHA)
        ))
    );
    assert_eq!(
        unpinned,
        digest(&remote_file_run(SECRET_REF, Some("unversioned"), None))
    );
    assert_eq!(
        unpinned,
        digest(&remote_file_run(SECRET_REF, None, Some(ARCHIVED_SHA)))
    );
    assert_ne!(
        unpinned,
        digest(&remote_file_run(
            "https://datasets.example/other.jsonl",
            None,
            None
        )),
        "the authored source remains materialization identity"
    );
}

#[test]
fn forged_inference_markers_cannot_remove_explicit_remote_format_identity() {
    use aiperf_core::config::model::dataset::Dataset;
    let tokenizer = TokenizerSpec::default();
    let mut authored = remote_file_run(SECRET_REF, None, None);
    let Dataset::File(file) = &mut authored.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("unexpected test case")
    };
    file.format = None;
    let provenance = super::build_archive_config_provenance(
        &authored,
        "scheduled",
        "http",
        "Scheduled",
        Some(&tokenizer),
    );
    let sealed = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    for format in ["mooncake_trace", "single_turn"] {
        let mut sender = remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA));
        let Dataset::File(file) = &mut sender.cfg.datasets.as_mut().unwrap()[0] else {
            panic!("unexpected test case")
        };
        file.format = Some(format.to_owned());
        // Round-trip through the public strict DTO, exactly as an external
        // protocol sender can. A private-looking spelling establishes no trust.
        sender.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
            "datasets.0.path".to_owned(),
            "datasets.0.format".to_owned(),
            "inferred.datasets.0.remote_format".to_owned(),
        ]));
        let sender: aiperf_core::config::model::BenchmarkRun =
            serde_json::from_value(serde_json::to_value(sender).unwrap()).unwrap();
        super::check_restored_remote_pin(&sender, Some(&sealed))
            .expect("unchanged version and content do not establish loader identity");
        let mismatch = super::check_archive_provenance_compatible(
            &provenance,
            &sender,
            "scheduled",
            "http",
            Some(&tokenizer),
        )
        .expect_err("forged provenance cannot authorize a format-erasing digest");
        assert!(
            mismatch
                .to_string()
                .contains("materialization_config_blake3")
        );
    }
}

#[test]
fn publication_paths_and_unknown_provenance_do_not_erase_remote_formats() {
    let mut run = remote_file_run(SECRET_REF, None, None);
    let original = materialization_config_digest(&run, None);
    for field in [
        "datasets.0.format",
        "datasets.*.format",
        "datasets.@trace.format",
        "datasets.0",
        "datasets.*",
        "datasets.@trace",
        "datasets",
        "inferred.datasets.0.remote_format",
        "inferred.datasets.1.remote_format",
    ] {
        run.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
            "datasets.0.path".to_owned(),
            field.to_owned(),
        ]));
        assert_eq!(
            original,
            materialization_config_digest(&run, None),
            "{field}"
        );
    }
    run.cfg.input_config_fields = Some(Default::default());
    assert_eq!(original, materialization_config_digest(&run, None));
}

#[test]
fn caller_pin_constraints_and_diagnostic_binding_are_not_acquisition_evidence() {
    let single = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    assert!(
        super::check_restored_remote_pin(&remote_file_run(SECRET_REF, None, None), None).is_err()
    );
    super::check_restored_remote_pin(&remote_file_run(SECRET_REF, None, None), Some(&single))
        .expect("no caller pin is not acquisition evidence; the consumer resolves independently");
    super::check_archive_remote_source_binding(
        &remote_file_run(SECRET_REF, None, None),
        Some(&single),
    )
    .expect("diagnostic restore checks sealed source evidence without resolving the origin");
    let mut local = remote_file_run(SECRET_REF, None, None);
    if let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut local.cfg.datasets.as_mut().unwrap()[0]
    {
        file.path = Some("/tmp/local.jsonl".to_owned());
    }
    super::check_restored_remote_pin(&local, None)
        .expect("local archive replay needs no remote observation");
    super::check_restored_remote_pin(
        &remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA)),
        Some(&single),
    )
    .expect("an exact single-file pin restores");
    for version in [Some(PINNED_VERSION), None] {
        super::check_restored_remote_pin(
            &remote_file_run(SECRET_REF, None, Some(ARCHIVED_SHA)),
            Some(&archived_remote_provenance(version, &[ARCHIVED_SHA])),
        )
        .expect("a SHA-only pin restores matching content independently of its version");
    }
    let commit = "0123456789abcdef0123456789abcdef01234567";
    super::check_restored_remote_pin(
        &remote_file_run(SECRET_REF, Some(commit), None),
        Some(&archived_remote_provenance(
            Some(commit),
            &[ARCHIVED_SHA, OTHER_SHA],
        )),
    )
    .expect("an exact immutable multi-file version restores");
}

#[test]
fn remote_archive_manifest_observation_is_exact_and_source_bound() {
    use aiperf_core::config::model::dataset::Dataset;
    for actual in [None, Some(ARCHIVED_SHA)] {
        let mut sealed = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
        sealed.insert("manifest_sha256".to_owned(), json!(actual));
        for observed in [None, Some(ARCHIVED_SHA), Some(OTHER_SHA), Some("invalid")] {
            let mut acquired = sealed.clone();
            acquired.insert("manifest_sha256".to_owned(), json!(observed));
            let expected = actual == observed && observed != Some("invalid");
            assert_eq!(
                super::check_acquired_archive_remote_provenance(&sealed, &acquired).is_ok(),
                expected,
                "independently acquired absence, presence and exact digest must match"
            );
        }
        let mut unknown = sealed.clone();
        unknown.remove("manifest_sha256");
        assert!(super::check_acquired_archive_remote_provenance(&sealed, &unknown).is_err());
        assert!(super::check_acquired_archive_remote_provenance(&unknown, &sealed).is_err());
        for (key, value) in [
            ("resolved_version", json!("etag:new")),
            ("files", json!([])),
            ("layout", json!("different-layout")),
        ] {
            let mut acquired = sealed.clone();
            acquired.insert(key.to_owned(), value);
            assert!(
                super::check_acquired_archive_remote_provenance(&sealed, &acquired).is_err(),
                "{key}"
            );
        }
    }
    let run = remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA));
    let mut missing = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    missing.remove("manifest_sha256");
    assert!(super::check_archive_remote_source_binding(&run, Some(&missing)).is_err());
    assert!(super::check_restored_remote_pin(&run, Some(&missing)).is_err());
    let mut foreign = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    foreign.insert(
        "ref".to_owned(),
        json!("https://datasets.example/another.jsonl"),
    );
    assert!(super::check_archive_remote_source_binding(&run, Some(&foreign)).is_err());
    let mut unsigned_query = run.clone();
    let Dataset::File(file) = &mut unsigned_query.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("unexpected test case")
    };
    file.path = Some(format!("{SECRET_REF}&part=2"));
    assert!(
        super::check_archive_remote_source_binding(
            &unsigned_query,
            Some(&archived_remote_provenance(
                Some(PINNED_VERSION),
                &[ARCHIVED_SHA]
            ))
        )
        .is_err(),
        "non-credential query changes cannot cross the source binding"
    );
}

#[test]
fn diagnostic_source_binding_uses_current_canonicalization_and_retains_public_content_pins() {
    let mut archived = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    for (authored, public) in [
        (
            "https://DATASETS.EXAMPLE:443/source.jsonl",
            "https://datasets.example/source.jsonl",
        ),
        (
            "http://DATASETS.EXAMPLE:80/source.jsonl",
            "http://datasets.example/source.jsonl",
        ),
    ] {
        archived.insert("ref".to_owned(), json!(public));
        super::check_archive_remote_source_binding(
            &remote_file_run(authored, None, None),
            Some(&archived),
        )
        .expect("source-free diagnostic accepts equivalent host case and default port");
    }
    let signed = format!(
        "https://DATASETS.EXAMPLE:443/source.jsonl?X-Amz-Signature=secret-canary&X-Amz-Expires=60#sha256={ARCHIVED_SHA}"
    );
    let public = format!(
        "https://datasets.example/source.jsonl?X-Amz-Signature=<redacted>&X-Amz-Expires=60#sha256={ARCHIVED_SHA}"
    );
    archived.insert("ref".to_owned(), json!(public));
    let original = remote_file_run(&signed, None, None);
    super::check_archive_remote_source_binding(&original, Some(&archived))
        .expect("redaction and signed-query normalization preserve an identical public pin");
    let changed = signed.replace(ARCHIVED_SHA, OTHER_SHA);
    for format in ["mooncake_trace", "weka_trace"] {
        let mut changed_run = remote_file_run(&changed, None, None);
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut changed_run.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("unexpected test case")
        };
        file.format = Some(format.to_owned());
        let error = super::check_archive_remote_source_binding(&changed_run, Some(&archived))
            .expect_err("scheduled and typed-graph bindings must retain a changed public SHA-256 fragment even without caller pins");
        assert!(!error.to_string().contains("secret-canary"));
        assert!(
            super::check_restored_remote_pin(&changed_run, Some(&archived)).is_err(),
            "{format}"
        );
    }
}

#[test]
fn restored_remote_pin_refuses_every_drift_without_echoing_the_source() {
    let single = archived_remote_provenance(Some(PINNED_VERSION), &[ARCHIVED_SHA]);
    let multi =
        |version: &str| archived_remote_provenance(Some(version), &[ARCHIVED_SHA, OTHER_SHA]);
    let cases = [
        (
            remote_file_run(SECRET_REF, None, Some(ARCHIVED_SHA)),
            None,
            "carries no remote provenance",
        ),
        (
            remote_file_run(SECRET_REF, None, Some(OTHER_SHA)),
            Some(single.clone()),
            "holds remote content sha256",
        ),
        (
            remote_file_run(SECRET_REF, None, Some(ARCHIVED_SHA)),
            Some(archived_remote_provenance(None, &[])),
            "holds 0 remote files",
        ),
        (
            remote_file_run(SECRET_REF, None, Some(ARCHIVED_SHA)),
            Some(multi(PINNED_VERSION)),
            "holds 2 remote files",
        ),
        (
            remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA)),
            None,
            "carries no remote provenance",
        ),
        (
            remote_file_run(SECRET_REF, Some("etag:\"v2\""), Some(ARCHIVED_SHA)),
            Some(single.clone()),
            "holds remote source version \"etag:\\\"v1\\\"\"",
        ),
        (
            remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA)),
            Some(archived_remote_provenance(None, &[ARCHIVED_SHA])),
            "holds remote source version <missing>",
        ),
        (
            remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(OTHER_SHA)),
            Some(single.clone()),
            "holds remote content sha256",
        ),
        (
            remote_file_run(SECRET_REF, Some(PINNED_VERSION), Some(ARCHIVED_SHA)),
            Some(multi(PINNED_VERSION)),
            "holds 2 remote files",
        ),
        (
            remote_file_run(SECRET_REF, Some("unversioned"), None),
            Some(multi("unversioned")),
            "mutable remote version",
        ),
        (
            remote_file_run(SECRET_REF, Some("etag:W/\"v1\""), None),
            Some(multi("etag:W/\"v1\"")),
            "mutable remote version",
        ),
    ];
    for (run, provenance, needle) in cases {
        let message = super::check_restored_remote_pin(&run, provenance.as_ref())
            .expect_err(needle)
            .to_string();
        assert!(message.contains(needle), "{needle}: {message}");
        for secret in ["hunter2", "token=abc", "datasets.example"] {
            assert!(!message.contains(secret), "{secret} leaked: {message}");
        }
    }
}
