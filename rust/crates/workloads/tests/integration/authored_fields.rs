// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored-field diagnostics cross the public file-backed registry boundary.

use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::dataset::loader::{DatasetSource, LoadConfig};
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::loaders::registry::LoaderRegistry;
use serde_json::json;

#[tokio::test]
async fn report_physical_file_line_after_blank_records() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("rows.jsonl");
    std::fs::write(
        &path,
        "\n{\"text\":\"ok\"}\n{\"text\":\"bad\",\"max_tokens\":5}\n",
    )
    .unwrap();
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let error = registry
        .build_dataset(
            None,
            &LoadConfig::new(DatasetSource::Path(path)),
            &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("rows.jsonl, line 3"), "{error}");
    assert!(error.contains("output_length"), "{error}");
}

#[tokio::test]
async fn report_one_based_whole_json_records_and_nested_turns() {
    let directory = tempfile::tempdir().unwrap();
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let tokenizer = TiktokenTokenizer::builtin();
    for (format, valid, bad, suffix) in [
        (
            "single_turn",
            json!({"text":"ok"}),
            json!({"text":"bad", "max_tokens":5}),
            "",
        ),
        (
            "multi_turn",
            json!({"turns":[{"text":"ok"}]}),
            json!({"turns":[{"text":"ok"}, {"text":"bad", "max_tokens":5}]}),
            ", turn 2",
        ),
    ] {
        for (document, record) in [(bad.clone(), 1), (json!([valid, bad]), 2)] {
            let path = directory.path().join(format!("{format}-{record}.json"));
            std::fs::write(&path, serde_json::to_string_pretty(&document).unwrap()).unwrap();
            for explicit in [None, Some(format)] {
                let error = registry
                    .build_dataset(
                        explicit,
                        &LoadConfig::new(DatasetSource::Path(path.clone())),
                        &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                        &tokenizer,
                    )
                    .await
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(&format!(
                        "{format}-{record}.json, record {record}{suffix}: unknown dataset row field(s): 'max_tokens'."
                    )),
                    "{explicit:?}: {error}"
                );
            }
        }
    }
}

#[tokio::test]
async fn registry_rejects_single_turn_unknown_fields() {
    assert_registry_rejects(
        "single_turn",
        json!({"type":"single_turn", "text":"hello"}),
        false,
    )
    .await;
}

#[tokio::test]
async fn registry_rejects_multi_turn_outer_unknown_fields() {
    assert_registry_rejects(
        "multi_turn",
        json!({"type":"multi_turn", "turns":[{"text":"hello"}]}),
        false,
    )
    .await;
}

#[tokio::test]
async fn registry_rejects_multi_turn_nested_unknown_fields() {
    assert_registry_rejects(
        "multi_turn",
        json!({"type":"multi_turn", "turns":[{"text":"hello"}]}),
        true,
    )
    .await;
}

#[tokio::test]
async fn registry_rejects_random_pool_unknown_fields() {
    assert_registry_rejects(
        "random_pool",
        json!({"type":"random_pool", "text":"hello"}),
        false,
    )
    .await;
}

async fn assert_registry_rejects(format: &str, mut bad: serde_json::Value, nested: bool) {
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let tokenizer = TiktokenTokenizer::builtin();
    let directory = tempfile::tempdir().unwrap();
    let valid = bad.clone();
    let object = if nested {
        &mut bad["turns"][0]
    } else {
        &mut bad
    };
    object["zeta"] = json!({"nested": [1, 2, 3]});
    object["max_tokens"] = json!(5);
    object["alpha"] = json!(false);
    let path = directory.path().join(format!("{format}-{nested}.jsonl"));
    std::fs::write(&path, format!("\n{valid}\n{bad}\n")).unwrap();
    for (source, coordinate) in [
        (
            DatasetSource::Path(path),
            format!("{format}-{nested}.jsonl, line 3"),
        ),
        (
            DatasetSource::Inline(json!([valid, bad])),
            "<inline>, record 2".into(),
        ),
    ] {
        for explicit in [None, Some(format)] {
            let error = registry
                .build_dataset(
                    explicit,
                    &LoadConfig::new(source.clone()),
                    &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                    &tokenizer,
                )
                .await
                .unwrap_err()
                .to_string();
            let suffix = if nested { ", turn 1" } else { "" };
            assert!(error.contains(&format!("{coordinate}{suffix}: unknown dataset row field(s): 'alpha', 'max_tokens', 'zeta'.")), "{format} {explicit:?}: {error}");
            let hint = if format == "single_turn" || nested {
                "output_length"
            } else {
                "--osl"
            };
            assert!(error.contains(hint), "{error}");
            if format == "multi_turn" && !nested {
                assert!(
                    error.contains("Use output_length on each turn, or --osl"),
                    "{error}"
                );
            }
        }
    }
}

#[tokio::test]
async fn registry_accepts_turn_extensions_and_token_aliases() {
    let registry = LoaderRegistry::with_core_formats().unwrap();
    let tokenizer = TiktokenTokenizer::builtin();
    for row in [
        json!({"text":"hello", "model":"row-model", "endpoint":"/custom", "streaming":false,
            "extra_headers":{"vendor":"value"}, "request_parameters":{"key":"value"},
            "extra":{"vendor":{"anything":true}}}),
        json!({"raw_token_ids":[1,2], "output_length":3}),
        json!({"token_ids":[1,2], "output_length":3}),
    ] {
        for (format, record) in [
            ("single_turn", row.clone()),
            ("multi_turn", json!({"turns":[row.clone()]})),
        ] {
            registry
                .build_dataset(
                    Some(format),
                    &LoadConfig::new(DatasetSource::Inline(json!([record]))),
                    &ComposeConfig::new("mock-model", RngRoot::new(Some(42))),
                    &tokenizer,
                )
                .await
                .unwrap();
        }
    }
}
