// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Cross-crate guard for the embedded public-dataset catalog.
//!
//! The catalog lives in `aiperf_core::config::model::public_catalog`. This test lives
//! in `aiperf` so it can validate every catalog format against the runtime
//! loader registry.

use std::collections::BTreeSet;
use std::path::Path;

use aiperf_core::config::model::public_catalog::catalog_entries;
use aiperf_core::config::model::workload_kind::is_builtin_graph_format;
use aiperf_engine::runtime::extensions::{AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory};

/// Public-dataset names the native decoder accepts without a catalog entry:
/// the generic Mooncake and Weka replay loaders are selected by name and
/// resolved from their own CLI flags, not from `public_datasets.yaml`.
const GENERIC_LOADER_NAMES: [&str; 2] = ["mooncake_hf", "weka_hf"];

/// Guard the stringly-typed YAML catalog: every entry must name a format that
/// the runtime can resolve — either a registered linear loader or a known
/// graph input format — and carry that format's required options, so a
/// typo'd format or a missing `prompt_column`/`conversation_column` fails here
/// instead of at runtime when a user selects the dataset.
#[test]
fn every_entry_has_a_resolvable_format_and_required_options() {
    let registry = BuiltinAIPerfRegistryFactory
        .build()
        .expect("builtin formats register");
    let formats = registry.dataset_formats();
    for (name, meta) in catalog_entries() {
        let resolvable = formats.get(&meta.format).is_ok() || is_builtin_graph_format(&meta.format);
        assert!(
            resolvable,
            "catalog entry {name:?} uses unresolvable format {:?} \
             (not a registered loader nor a known graph-input format)",
            meta.format
        );
        match meta.format.as_str() {
            "hf_instruction_response" => assert!(
                meta.options.contains_key("prompt_column")
                    || meta.options.contains_key("prompt_template"),
                "catalog entry {name:?} (hf_instruction_response) needs a \
                 `prompt_column` or `prompt_template` option"
            ),
            "hf_conversation" => assert!(
                meta.options.contains_key("conversation_column"),
                "catalog entry {name:?} (hf_conversation) needs a `conversation_column` option"
            ),
            _ => {}
        }
    }
}

/// The published Config-v2 schema's `$defs.PublicDatasetType` is the closed
/// enum editors and external tooling use for `dataset.dataset`. The native
/// decoder resolves the authored name against the embedded catalog (and the
/// CLI's own error guidance lists `catalog_entries()`), so the enum must admit
/// every catalog key plus the two generic loader names that are accepted
/// without a catalog entry. A schema that omits a catalog key rejects a config
/// the native decoder accepts, and one that carries a key the decoder rejects
/// advertises a dataset that cannot run.
///
/// The enum is a verbatim envelope carry, not declaration-derived, so nothing
/// else pins it to the catalog: adding a dataset to `catalog.yaml` without
/// editing the carry leaves the schema stale.
///
/// **Scope: native-catalog/schema agreement only.** This is not an
/// oracle-completeness check. The native catalog carries SPEED-Bench v1.1
/// `throughput_100k` selectors after the synchronized oracle pin; they have
/// no projection in the older oracle snapshot.
#[test]
fn schema_public_dataset_enum_matches_the_native_catalog() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let published: BTreeSet<String> = schema["$defs"]["PublicDatasetType"]["enum"]
        .as_array()
        .expect("PublicDatasetType must be a schema enum")
        .iter()
        .map(|value| {
            value
                .as_str()
                .expect("PublicDatasetType enum entries are strings")
                .to_owned()
        })
        .collect();

    let mut expected: BTreeSet<String> =
        catalog_entries().map(|(name, _)| name.to_owned()).collect();
    expected.extend(GENERIC_LOADER_NAMES.iter().map(|name| (*name).to_owned()));

    let missing: Vec<&String> = expected.difference(&published).collect();
    let extra: Vec<&String> = published.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "Config-v2 `$defs.PublicDatasetType` must equal the native public-dataset \
         accept-set (the embedded catalog plus {GENERIC_LOADER_NAMES:?}).\n\
         schema omits (native accepts): {missing:?}\n\
         schema advertises (native rejects): {extra:?}\n\
         Edit `crates/aiperf/config-schema/envelope-tail.jsonpart` and re-bless the \
         artifact with `AIPERF_REGENERATE_CONFIG_SCHEMA=1`; the two must stay byte-identical."
    );
}

/// The frozen Config-v2 schema must accept every dataset-item authoring key the
/// native decoder accepts.
///
/// `wekaNestedTimestampBasis`, `prefetchMediaUrls`, and
/// `endConversationOnTruncation` are declared dataset-item options
/// (`aiperf_workloads::resolve::options::canonical_options::dataset`) and consumed by the
/// public/file/synthetic lowerings; the file media batch sections and the
/// synthetic batch/block/delay keys are likewise declared. The hand-authored
/// dataset definitions (`aiperf`'s `envelope-tail.jsonpart`
/// for `$defs` and `aiperf`'s `benchmark/dataset.json` for
/// the singular `benchmark.dataset` shorthand) once omitted them. An editor
/// validating such a config then reported a spurious `additionalProperties`
/// error while `aiperf` ran the very same file, and the schema is the contract
/// external tooling reads.
///
/// Every representative document here is also one the **native validator**
/// accepts: a key that only the schema accepted would certify a configuration
/// `aiperf` refuses. Format-conditional rules the JSON schema cannot express
/// (a graph format refuses media prefetch, a non-WEKA dataset refuses the WEKA
/// basis, a graph dataset refuses conversation truncation) are covered by the
/// negative test below.
#[test]
fn schema_accepts_dataset_item_authoring_keys_the_decoder_accepts() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value, plural: bool| {
        let mut benchmark = serde_json::json!({
            "model": "mock-model",
            "endpoint": {"url": "http://localhost:8000", "type": "chat"},
            "tokenizer": {"name": "builtin"},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
        });
        if plural {
            benchmark["datasets"] = serde_json::json!([dataset]);
        } else {
            benchmark["dataset"] = dataset;
        }
        serde_json::json!({"schemaVersion": "2.0", "benchmark": benchmark})
    };

    let assert_accepted = |dataset: serde_json::Value, plural: bool, what: &str| {
        let doc = document(dataset, plural);
        let errors: Vec<String> = validator
            .iter_errors(&doc)
            .map(|error| error.to_string())
            .collect();
        assert!(
            errors.is_empty(),
            "Config-v2 schema rejects {what} (plural={plural}): {errors:?}"
        );
        let output = validate_native("case.json", &doc);
        assert!(
            output.status.success(),
            "native validation rejects {what} (plural={plural}), so this case cannot \
             certify schema/decoder agreement: {output:?}"
        );
    };

    // Public keys, each on a format the native validator accepts: the WEKA
    // basis is WEKA-only, while media prefetch and conversation truncation are
    // refused on graph formats (WEKA is one).
    let public_cases: [(&str, &str, serde_json::Value); 3] = [
        (
            "wekaNestedTimestampBasis",
            "semianalysis_cc_traces_weka",
            serde_json::json!("absolute"),
        ),
        ("prefetchMediaUrls", "sharegpt", serde_json::json!(true)),
        (
            "endConversationOnTruncation",
            "sharegpt",
            serde_json::json!(true),
        ),
    ];
    for (key, dataset_name, value) in public_cases {
        for plural in [false, true] {
            let mut dataset = serde_json::json!({
                "type": "public",
                "name": dataset_name,
                "dataset": dataset_name,
            });
            dataset[key] = value.clone();
            assert_accepted(dataset, plural, &format!("public key {key:?}"));
        }
    }

    // File: the batch-only media sections a `random_pool` file dataset accepts,
    // plus the batch/block/delay keys.
    for (key, value) in [
        ("images", serde_json::json!({"batchSize": 2})),
        ("audio", serde_json::json!({"batchSize": 2})),
        ("video", serde_json::json!({"batchSize": 2})),
        ("promptBatchSize", serde_json::json!(2)),
        ("imageBatchSize", serde_json::json!(2)),
        ("audioBatchSize", serde_json::json!(2)),
        ("videoBatchSize", serde_json::json!(2)),
        ("blockSize", serde_json::json!(16)),
        ("ignoreTraceDelays", serde_json::json!(true)),
        ("endConversationOnTruncation", serde_json::json!(true)),
    ] {
        for plural in [false, true] {
            let mut dataset = serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "random_pool",
            });
            dataset[key] = value.clone();
            assert_accepted(dataset, plural, &format!("file key {key:?}"));
        }
    }

    // Synthetic: the hoisted batch/block/delay keys.
    for (key, value) in [
        ("promptBatchSize", serde_json::json!(2)),
        ("imageBatchSize", serde_json::json!(2)),
        ("audioBatchSize", serde_json::json!(2)),
        ("videoBatchSize", serde_json::json!(2)),
        ("blockSize", serde_json::json!(16)),
        ("ignoreTraceDelays", serde_json::json!(true)),
        ("endConversationOnTruncation", serde_json::json!(true)),
    ] {
        for plural in [false, true] {
            let mut dataset = serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4},
            });
            dataset[key] = value.clone();
            assert_accepted(dataset, plural, &format!("synthetic key {key:?}"));
        }
    }

    // The decoder accepts both the camelCase and snake_case spelling of every
    // multi-word key (the macro adds the case counterpart as a serde alias).
    // The schema must mirror that, or an editor reports a spurious error for a
    // config `aiperf` runs.
    for (snake_key, dataset, value) in [
        (
            "end_conversation_on_truncation",
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
            serde_json::json!(true),
        ),
        (
            "weka_nested_timestamp_basis",
            serde_json::json!({
                "type": "public", "name": "semianalysis_cc_traces_weka",
                "dataset": "semianalysis_cc_traces_weka",
            }),
            serde_json::json!("absolute"),
        ),
        (
            "prompt_batch_size",
            serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "random_pool",
            }),
            serde_json::json!(2),
        ),
        (
            "prompt_batch_size",
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4},
            }),
            serde_json::json!(2),
        ),
        (
            "random_seed",
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4},
            }),
            serde_json::json!(7),
        ),
        (
            "turn_delay_ms",
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4}, "turns": 2,
            }),
            serde_json::json!(5),
        ),
        (
            "turnDelayMs",
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4}, "turns": 2,
            }),
            serde_json::json!(5),
        ),
        (
            "turn_delay",
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4}, "turns": 2,
            }),
            serde_json::json!(5),
        ),
    ] {
        for plural in [false, true] {
            let mut dataset = dataset.clone();
            dataset[snake_key] = value.clone();
            assert_accepted(dataset, plural, &format!("spelling {snake_key:?}"));
        }
    }
}

/// The schema must not advertise a dataset-item key the native decoder rejects.
///
/// `additionalProperties: false` is the property that makes the schema a
/// truthful contract: an editor validating a config that authors an unsupported
/// key reports success, so the schema must reject it and the native decoder must
/// reject it too. The keys below were once advertised on the dataset definitions
/// but are not declared dataset-item options, so native decoding fails with
/// `unknown field` while the schema accepted them.
#[test]
fn schema_rejects_dataset_item_keys_the_decoder_rejects() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value| {
        serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"url": "http://localhost:8000", "type": "chat"},
                "tokenizer": {"name": "builtin"},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                "dataset": dataset,
            },
        })
    };

    let cases: [(&str, serde_json::Value, serde_json::Value); 8] = [
        (
            "rankings",
            serde_json::json!({"passages": 2}),
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4},
            }),
        ),
        (
            "maxContextLength",
            serde_json::json!(8),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
        ),
        (
            "maxContextLength",
            serde_json::json!(8),
            serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "multi_turn",
            }),
        ),
        (
            "traceIdleGapCapSeconds",
            serde_json::json!(1.0),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
        ),
        (
            "traceIdleGapCapSeconds",
            serde_json::json!(1.0),
            serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "multi_turn",
            }),
        ),
        (
            "useThinkTimeOnly",
            serde_json::json!(true),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
        ),
        (
            "useThinkTimeOnly",
            serde_json::json!(true),
            serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "multi_turn",
            }),
        ),
        (
            "notARealOption",
            serde_json::json!(true),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
        ),
    ];
    for (key, value, dataset) in cases {
        let mut dataset = dataset;
        dataset[key] = value;
        let doc = document(dataset);
        assert!(
            validator.iter_errors(&doc).next().is_some(),
            "Config-v2 schema must reject the decoder-rejected dataset key {key:?}"
        );
        let output = validate_native("reject.json", &doc);
        assert!(
            !output.status.success(),
            "native decoding must reject the dataset key {key:?}: {output:?}"
        );
        let all = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            all.contains("unknown field") && all.contains(key),
            "native rejection of {key:?} must name the unknown field: {all}"
        );
    }
}

/// A document authoring both spellings of one dataset key is refused by the
/// decoder ("duplicate field"). Advertising both spellings without a
/// mutual-exclusion clause would let the schema accept a document native
/// decoding refuses, so the schema must refuse the duplicate too.
#[test]
fn schema_rejects_duplicate_dataset_key_spellings() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value| {
        serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"url": "http://localhost:8000", "type": "chat"},
                "tokenizer": {"name": "builtin"},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                "dataset": dataset,
            },
        })
    };

    let cases: [(&str, &str, serde_json::Value, serde_json::Value); 3] = [
        (
            "endConversationOnTruncation",
            "end_conversation_on_truncation",
            serde_json::json!(true),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
        ),
        (
            "turnDelay",
            "turn_delay_ms",
            serde_json::json!(5),
            serde_json::json!({
                "type": "synthetic", "name": "s", "entries": 4,
                "prompts": {"isl": 8, "osl": 4}, "turns": 2,
            }),
        ),
        (
            "promptBatchSize",
            "prompt_batch_size",
            serde_json::json!(2),
            serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "random_pool",
            }),
        ),
    ];
    for (camel, snake_key, value, dataset) in cases {
        let mut dataset = dataset;
        dataset[camel] = value.clone();
        dataset[snake_key] = value;
        let doc = document(dataset);
        assert!(
            validator.iter_errors(&doc).next().is_some(),
            "Config-v2 schema must reject a document authoring both {camel:?} and \
             {snake_key:?}"
        );
        let output = validate_native("duplicate.json", &doc);
        assert!(
            !output.status.success(),
            "native decoding must reject both {camel:?} and {snake_key:?}: {output:?}"
        );
        let all = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            all.contains("duplicate field"),
            "native rejection of both {camel:?} and {snake_key:?} must name the \
             duplicate field: {all}"
        );
    }
}

/// The batch-only file media sections advertise both spellings of the batch
/// size (`batchSize` and `batch_size`). The decoder refuses a document that
/// authors both — serde reports `duplicate field` — so the schema must refuse
/// it too. The top-level `allOf` clauses covered the dataset-item aliases, but
/// the nested media objects carried none, so the schema accepted a document
/// native decoding rejects.
#[test]
fn schema_rejects_duplicate_media_batch_aliases() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value, plural: bool| {
        let mut benchmark = serde_json::json!({
            "model": "mock-model",
            "endpoint": {"url": "http://localhost:8000", "type": "chat"},
            "tokenizer": {"name": "builtin"},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
        });
        if plural {
            benchmark["datasets"] = serde_json::json!([dataset]);
        } else {
            benchmark["dataset"] = dataset;
        }
        serde_json::json!({"schemaVersion": "2.0", "benchmark": benchmark})
    };

    for media in ["images", "audio", "video"] {
        for plural in [false, true] {
            let mut dataset = serde_json::json!({
                "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                "format": "random_pool",
            });
            dataset[media] = serde_json::json!({"batchSize": 2, "batch_size": 2});
            let doc = document(dataset, plural);
            assert!(
                validator.iter_errors(&doc).next().is_some(),
                "Config-v2 schema must reject {media} authoring both batchSize and \
                 batch_size (plural={plural})"
            );
            let output = validate_native("duplicate-media.json", &doc);
            assert!(
                !output.status.success(),
                "native decoding must reject {media} authoring both batchSize and \
                 batch_size (plural={plural}): {output:?}"
            );
            let all = format!(
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                all.contains("duplicate field"),
                "native rejection of duplicate {media} batch aliases must name the \
                 duplicate field: {all}"
            );
        }
    }
}

/// The file media sections accept a batch size and refuse every synthetic
/// shaping value. The decoder treats an explicit `null` as absent: each
/// shaping field is `Option<T>`, so `null` deserializes to `None` and
/// `has_non_batch_fields` stays false. The schema declared only the batch
/// keys, so it rejected `height: null`, `channels: null`, `fps: null` and
/// every other shaping key authored as null. The schema must accept exactly
/// what the decoder accepts.
#[test]
fn schema_accepts_explicit_null_media_shaping_fields() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value, plural: bool| {
        let mut benchmark = serde_json::json!({
            "model": "mock-model",
            "endpoint": {"url": "http://localhost:8000", "type": "chat"},
            "tokenizer": {"name": "builtin"},
            "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
        });
        if plural {
            benchmark["datasets"] = serde_json::json!([dataset]);
        } else {
            benchmark["dataset"] = dataset;
        }
        serde_json::json!({"schemaVersion": "2.0", "benchmark": benchmark})
    };

    let assert_accepted = |dataset: serde_json::Value, plural: bool, what: &str| {
        let doc = document(dataset, plural);
        let errors: Vec<String> = validator
            .iter_errors(&doc)
            .map(|error| error.to_string())
            .collect();
        assert!(
            errors.is_empty(),
            "Config-v2 schema rejects {what} (plural={plural}): {errors:?}"
        );
        let output = validate_native("media-null.json", &doc);
        assert!(
            output.status.success(),
            "native validation rejects {what} (plural={plural}), so the schema and \
             decoder disagree: {output:?}"
        );
    };

    let cases: [(&str, &[&str]); 3] = [
        (
            "images",
            &[
                "format",
                "height",
                "width",
                "source",
                "sourceSampling",
                "source_sampling",
            ],
        ),
        (
            "audio",
            &[
                "channels",
                "depths",
                "format",
                "length",
                "sampleRates",
                "sample_rates",
            ],
        ),
        (
            "video",
            &[
                "audio",
                "codec",
                "duration",
                "format",
                "fps",
                "synthType",
                "synth_type",
                "width",
                "height",
            ],
        ),
    ];
    for (media, fields) in cases {
        for plural in [false, true] {
            let base = || {
                serde_json::json!({
                    "type": "file", "name": "f", "path": "/tmp/trace.jsonl",
                    "format": "random_pool",
                })
            };
            // Control: the batch size alone is accepted by both validators.
            let mut dataset = base();
            dataset[media] = serde_json::json!({"batchSize": 2});
            assert_accepted(dataset, plural, &format!("{media} batch size alone"));
            // Each shaping field authored as an explicit null is accepted.
            for field in fields {
                let mut dataset = base();
                let mut media_value = serde_json::json!({"batchSize": 2});
                media_value[*field] = serde_json::Value::Null;
                dataset[media] = media_value;
                assert_accepted(dataset, plural, &format!("{media} {field}: null"));
            }
        }
    }
}

/// Negative guard: documents the schema accepts but native validation refuses
/// must be caught by native validation.
///
/// The JSON schema cannot express every format-conditional rule, so some
/// schema-accepted documents are still refused by native validation. That is
/// acceptable only because the native validator catches them — never because
/// the schema silently blesses them. Each case below is accepted by the schema
/// and must be rejected by `aiperf config validate` with the named diagnostic.
#[test]
fn schema_accepted_but_native_rejected_configurations_are_caught_by_native_validation() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let validator = jsonschema::validator_for(&schema).expect("Config-v2 schema compiles");

    let document = |dataset: serde_json::Value| {
        serde_json::json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"url": "http://localhost:8000", "type": "chat"},
                "tokenizer": {"name": "builtin"},
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 1},
                "dataset": dataset,
            },
        })
    };

    let weka = || {
        serde_json::json!({
            "type": "public", "name": "semianalysis_cc_traces_weka",
            "dataset": "semianalysis_cc_traces_weka",
        })
    };
    let cases: [(&str, serde_json::Value, serde_json::Value, &str); 3] = [
        (
            "prefetchMediaUrls",
            serde_json::json!(true),
            weka(),
            "prefetch_media_urls is not supported by graph replay format",
        ),
        (
            "endConversationOnTruncation",
            serde_json::json!(true),
            weka(),
            "end_conversation_on_truncation (--end-conversation-on-truncation) is not supported for DAG datasets or agentic replay",
        ),
        (
            "wekaNestedTimestampBasis",
            serde_json::json!("absolute"),
            serde_json::json!({"type": "public", "name": "sharegpt", "dataset": "sharegpt"}),
            "only applies to Weka public datasets",
        ),
    ];
    for (key, value, dataset, needle) in cases {
        let mut dataset = dataset;
        dataset[key] = value;
        let doc = document(dataset);
        assert!(
            validator.iter_errors(&doc).next().is_none(),
            "the schema is expected to accept {key:?} (it cannot express the \
             format-conditional rule); the native validator is the backstop"
        );
        let output = validate_native("divergent.json", &doc);
        assert!(
            !output.status.success(),
            "native validation must catch the schema-accepted-but-refused {key:?}: {output:?}"
        );
        let all = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            all.contains(needle),
            "native rejection of {key:?} must carry {needle:?}: {all}"
        );
    }
}

/// Run the native `config validate` on an authored Config-v2 document.
fn validate_native(name: &str, document: &serde_json::Value) -> std::process::Output {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, document.to_string()).expect("write config");
    std::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config validate")
}
