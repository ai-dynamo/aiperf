// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production-path reachability guard for the public-dataset fast paths.
//!
//! Every optimization in this crate that decodes rows into a typed shape
//! instead of a `serde_json::Value` tree is gated on the *source*. A gate on the
//! source being a local path would never pass for a `--public-dataset <key>`
//! (every catalog key resolves to a Hugging Face or URL source), so an
//! optimization could land, be measured, and still never execute for any real
//! user.
//!
//! Two routes carry the decode for a catalog key:
//!
//! * The pinned SPEED-Bench resolver intercepts a catalog key before the
//!   local-path gate, and its cache reader decodes through the same typed
//!   function (`crate::dataset::loader::speed_bench_rows_from_path`).
//! * The shared public reader takes a per-row typed decoder and applies it on
//!   every source that yields authored per-row JSON — a line-delimited URL
//!   body, a Hugging Face `/rows` page, and a revision artifact — and on the
//!   value-only sources that have no authored text, by offering the row's
//!   re-encoded projection. `spec_bench` (a JSONL URL) and
//!   `hf_instruction_response` decode through it, including the Parquet
//!   fallback a wide `alpaca` corpus takes. A **whole-document** JSON body
//!   (the shipped `sharegpt` key) is excluded: its whole-body `Value` decode
//!   is the acceptance authority, so the typed decoder is additional work
//!   there (+24.4% `load()` measured) and that route keeps the generic reader.
//!
//! This module makes the class of defect visible. It asks the *production*
//! gate predicates (the same functions each loader branches on) what a catalog
//! key would do, and pins the answer. A new catalog key, a changed gate, or a
//! newly reachable fast path fails here with the key, the source it resolves
//! to, and the path it was expected to take.
//!
//! Two things are asserted, and they are different claims:
//!
//! * **Execution** — each fast path really does fire when its gate is
//!   satisfied. Proven by running the real loader over a real local JSONL file
//!   and observing a typed row in the result (`typed_decode_*_executes_*`), and
//!   by running the real loader over the real catalog source and observing the
//!   typed payload (`*_catalog_key_takes_the_typed_path`).
//! * **Reachability** — which catalog keys can satisfy the gate at all.
//!   Proven against the shared predicate, and pinned as an expectation table.

#![allow(clippy::panic)]

use std::path::PathBuf;
use std::sync::Arc;

use crate::dataset::fetch::DatasetFetcher;
use crate::dataset::loader::{DatasetLoader, DatasetSource, LoadConfig, RawRow, TypedRowPayload};
use aiperf_core::config::model::public_catalog::{PublicMeta, catalog_entries};
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Value, json};

use crate::dataset::public_formats::benchmarks::{
    SpecBenchDatasetLoader, SpeedBenchDatasetLoader, spec_bench_takes_typed_decode,
    spec_bench_typed_jsonl_path, speed_bench_typed_jsonl_path,
};
use crate::dataset::public_formats::huggingface::{
    HfInstructionDatasetLoader, hf_instruction_takes_typed_decode, hf_instruction_typed_jsonl_path,
};
use crate::dataset::public_formats::sharegpt::{
    ShareGptDatasetLoader, sharegpt_takes_typed_decode, sharegpt_typed_jsonl_path,
};
use crate::dataset::public_formats::speed_bench::resolve::routes_to_pinned_speed_bench;

/// One optimized fast path that a `--public-dataset` key could reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum FastPath {
    /// `spec_bench` typed `turns` decode (`benchmarks::load_spec_bench_jsonl`).
    SpecBench,
    /// SPEED-Bench typed fixed-column decode
    /// (`crate::dataset::loader::speed_bench_rows_from_path`).
    SpeedBench,
    /// `sharegpt` typed `conversations` decode (`sharegpt::load_sharegpt_jsonl`).
    ShareGpt,
    /// `hf_instruction_response` prompt-column-only decode
    /// (`huggingface::load_hf_instruction_jsonl`).
    HfInstruction,
}

impl FastPath {
    const ALL: [Self; 4] = [
        Self::SpecBench,
        Self::SpeedBench,
        Self::ShareGpt,
        Self::HfInstruction,
    ];

    /// The catalog `format` id this fast path belongs to.
    fn format(self) -> &'static str {
        match self {
            Self::SpecBench => "spec_bench",
            Self::SpeedBench => "speed_bench",
            Self::ShareGpt => "sharegpt",
            Self::HfInstruction => "hf_instruction_response",
        }
    }

    /// The typed payload variant the fast path produces.
    fn payload(self) -> &'static str {
        match self {
            Self::SpecBench => "TypedRowPayload::SpecBench",
            Self::SpeedBench => "TypedRowPayload::SpeedBench",
            Self::ShareGpt => "TypedRowPayload::Sharegpt",
            Self::HfInstruction => "TypedRowPayload::HfInstruction",
        }
    }

    /// Whether the production gate for this fast path accepts `config`.
    ///
    /// These are the exact predicates each loader branches on, not a
    /// restatement of them: if a loader's gate changes, this answer changes
    /// with it.
    ///
    /// The owning format is part of the question: a loader only ever runs for
    /// the format it registers, so a `spec_bench` config never reaches the
    /// `sharegpt` decode even though both gates accept the same sources.
    ///
    /// `SpecBench`, `ShareGpt`, and `HfInstruction` each have two routes: the
    /// format's own local-file reader for a local JSONL path, and the shared
    /// public reader with a per-row typed decoder for every other source that
    /// yields authored per-row JSON (a URL body, a Hugging Face `/rows` page,
    /// a revision artifact). Their predicates answer for both.
    ///
    /// `SpeedBench` reaches the typed decode through the pinned resolver,
    /// whose cache reader decodes through the same
    /// `crate::dataset::loader::speed_bench_rows_from_path` the local-path
    /// route uses. The resolver intercepts a catalog key before the local gate
    /// is ever reached, so both are asked here.
    fn is_reached(self, format: &str, config: &LoadConfig) -> bool {
        if self.format() != format {
            return false;
        }
        match self {
            Self::SpecBench => spec_bench_takes_typed_decode(config),
            Self::SpeedBench => {
                speed_bench_typed_jsonl_path(&config.source).is_some()
                    || routes_to_pinned_speed_bench(&config.source)
            }
            Self::ShareGpt => sharegpt_takes_typed_decode(config),
            Self::HfInstruction => hf_instruction_takes_typed_decode(config),
        }
    }
}

/// The catalog's `source` block, in the shape the production
/// `PublicDatasetSourceSpec` accepts (`{type: hugging_face | url, ...}`).
///
/// `deny_unknown_fields` is deliberate: a catalog authoring change that adds a
/// member this guard does not model must fail here rather than silently
/// classify the key as reachable or unreachable for the wrong reason.
#[derive(serde::Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum CatalogSourceSpec {
    Url {
        url: String,
    },
    HuggingFace {
        dataset: String,
        subset: String,
        split: String,
        #[serde(default)]
        revision: Option<String>,
    },
    /// One repository file named by `--hf-subset`; only the authored graph
    /// formats read it, so it never reaches a linear typed-decode fast path.
    HuggingFaceFile {
        dataset: String,
        path_template: String,
    },
}

/// Render a source the way a failure message should name it.
fn describe_source(source: &DatasetSource) -> String {
    match source {
        DatasetSource::Path(path) => format!("Path({})", path.display()),
        DatasetSource::Url(url) => format!("Url({url})"),
        DatasetSource::HuggingFace { dataset, split, .. } => {
            format!("HuggingFace({dataset}, split {split})")
        }
        DatasetSource::Inline(_) => "Inline".to_string(),
        DatasetSource::Bytes(_) => "Bytes".to_string(),
        DatasetSource::InlineObject(_) => "InlineObject".to_string(),
    }
}

/// Build the load configuration the production `--public-dataset` route builds
/// for this catalog key.
///
/// Mirrors `crate::input::dataset_builders::build_public_dataset`: the
/// catalog `source` block becomes the `DatasetSource`, and the catalog
/// `options` become the loader options. `max_rows` is left unset because it
/// depends on the run's request count, not on the catalog.
fn production_load_config(key: &str, meta: &PublicMeta) -> LoadConfig {
    let spec: CatalogSourceSpec =
        serde_json::from_value(meta.source.clone()).unwrap_or_else(|error| {
            panic!(
                "catalog key {key:?} has a source block the production \
             `PublicDatasetSourceSpec` shape does not accept: {error}. The reachability \
             answer below is only meaningful for a source the production route can build."
            )
        });
    let source = match spec {
        CatalogSourceSpec::Url { url } => DatasetSource::Url(url),
        CatalogSourceSpec::HuggingFace {
            dataset,
            subset,
            split,
            revision,
        } => DatasetSource::HuggingFace {
            dataset,
            config: subset,
            split,
            max_rows: None,
            revision,
        },
        // The graph route downloads this one file and reads it like a local
        // file; the linear route refuses it. A URL naming the same Hub file is
        // the closest remote shape for classification, and no fast path is
        // keyed on a graph format.
        CatalogSourceSpec::HuggingFaceFile {
            dataset,
            path_template,
        } => DatasetSource::Url(format!(
            "https://huggingface.co/datasets/{dataset}/resolve/main/{path_template}"
        )),
    };
    let mut config = LoadConfig::new(source);
    config.options = meta.options.clone();
    config
}

/// Catalog keys that reach each typed-decode fast path today.
///
/// The 36 `speed_bench` keys reach theirs through the pinned resolver, whose
/// cache reader decodes through the same
/// `crate::dataset::loader::speed_bench_rows_from_path` the local-path route
/// uses.
///
/// The other three fast paths reach theirs through the shared public reader's
/// per-row typed decoder, which runs on every source that yields authored
/// per-row JSON: `spec_bench` (a JSONL URL body), `sharegpt_vicuna` (Hugging
/// Face rows), a line-delimited `sharegpt` URL, and every
/// `hf_instruction_response` key whose options permit the prompt-column-only
/// decode. The shipped `sharegpt` key is a whole-document `.json` URL and does
/// **not** reach it (see [`sharegpt_catalog_key_keeps_the_generic_path`]).
///
/// The decoder also runs on the repository-artifact fallback, including a
/// Parquet artifact: `alpaca` and `alpaca_cleaned` resolve to `data/*.parquet`,
/// so a wide corpus that cannot use the Dataset Viewer takes the Parquet
/// reader. `decode_parquet` and `read_parquet_head` now take the decoder and
/// offer it each row's re-encoded projection, so the reachability claim holds
/// on both routes. Proven by
/// `hf_instruction_catalog_key_takes_the_typed_path_on_the_parquet_fallback`.
///
/// The three `hf_instruction_response` keys that set `prompt_template` or a
/// media column (`blazedit_5k`, `blazedit_10k`, `mmstar`) still keep the
/// generic `Value` row, because the composer reads more of those rows than the
/// one prompt member. They are pinned by
/// `hf_instruction_keys_needing_a_template_or_media_column_cannot_take_the_fast_path`.
///
/// If a change makes another fast path reachable from the catalog, add the keys
/// here in the same change — that is the record of the win becoming real.
const EXPECTED_REACHING_KEYS: &[(&str, FastPath)] = &[
    ("spec_bench", FastPath::SpecBench),
    ("sharegpt_vicuna", FastPath::ShareGpt),
    ("aimo", FastPath::HfInstruction),
    ("aimo_aime", FastPath::HfInstruction),
    ("aimo_numina_1_5", FastPath::HfInstruction),
    ("aimo_numina_cot", FastPath::HfInstruction),
    ("alpaca", FastPath::HfInstruction),
    ("alpaca_cleaned", FastPath::HfInstruction),
    ("dolly", FastPath::HfInstruction),
    ("instruct_coder", FastPath::HfInstruction),
    ("mmlu", FastPath::HfInstruction),
    ("spec_al_gsm8k", FastPath::HfInstruction),
    ("spec_al_humaneval", FastPath::HfInstruction),
    ("spec_al_math500", FastPath::HfInstruction),
    ("spec_al_mbpp", FastPath::HfInstruction),
    ("speed_bench_coding", FastPath::SpeedBench),
    ("speed_bench_humanities", FastPath::SpeedBench),
    ("speed_bench_math", FastPath::SpeedBench),
    ("speed_bench_multilingual", FastPath::SpeedBench),
    ("speed_bench_qa", FastPath::SpeedBench),
    ("speed_bench_qualitative", FastPath::SpeedBench),
    ("speed_bench_rag", FastPath::SpeedBench),
    ("speed_bench_reasoning", FastPath::SpeedBench),
    ("speed_bench_roleplay", FastPath::SpeedBench),
    ("speed_bench_stem", FastPath::SpeedBench),
    ("speed_bench_summarization", FastPath::SpeedBench),
    ("speed_bench_throughput_100k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_100k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_100k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_100k_mixed", FastPath::SpeedBench),
    ("speed_bench_throughput_16k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_16k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_16k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_16k_mixed", FastPath::SpeedBench),
    ("speed_bench_throughput_1k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_1k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_1k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_1k_mixed", FastPath::SpeedBench),
    ("speed_bench_throughput_2k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_2k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_2k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_2k_mixed", FastPath::SpeedBench),
    ("speed_bench_throughput_32k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_32k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_32k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_32k_mixed", FastPath::SpeedBench),
    ("speed_bench_throughput_8k", FastPath::SpeedBench),
    (
        "speed_bench_throughput_8k_high_entropy",
        FastPath::SpeedBench,
    ),
    (
        "speed_bench_throughput_8k_low_entropy",
        FastPath::SpeedBench,
    ),
    ("speed_bench_throughput_8k_mixed", FastPath::SpeedBench),
    ("speed_bench_writing", FastPath::SpeedBench),
];

/// Every catalog key, classified against every typed-decode fast path.
///
/// The failure message names the key, the source it resolves to, the fast path
/// it was expected to reach, and the fast path it actually reached.
#[test]
fn every_catalog_key_is_classified_against_every_typed_decode_fast_path() {
    let entries: Vec<(&'static str, &'static PublicMeta)> = catalog_entries().collect();
    assert!(
        !entries.is_empty(),
        "the embedded public-dataset catalog is empty; this guard would pass vacuously"
    );

    let mut offenders = Vec::new();
    for (key, meta) in entries {
        let config = production_load_config(key, meta);
        for fast_path in FastPath::ALL {
            let reached = fast_path.is_reached(&meta.format, &config);
            let expected = EXPECTED_REACHING_KEYS
                .iter()
                .any(|(expected_key, expected_path)| {
                    *expected_key == key && *expected_path == fast_path
                });
            if reached != expected {
                offenders.push(format!(
                    "  catalog key {key:?} (format {:?}, source {}) -> {}; expected {}.\n\
                     \x20   The gate for this fast path is the owning format plus a source that \
                     yields authored per-row JSON and loader options the typed shape can serve. \
                     Source is {}.",
                    meta.format,
                    describe_source(&config.source),
                    if reached {
                        format!("REACHES {}", fast_path.payload())
                    } else {
                        "does NOT reach the fast path (generic Value decode)".to_string()
                    },
                    if expected {
                        "to reach it"
                    } else {
                        "not to reach it"
                    },
                    describe_source(&config.source),
                ));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "the set of catalog keys reaching a typed-decode fast path changed:\n{}\n\
         Update EXPECTED_REACHING_KEYS in this file to record the new answer.",
        offenders.join("\n")
    );
}

/// Every fast path this guard models belongs to a format the catalog actually
/// names, so a renamed or retired format fails here instead of silently
/// classifying zero keys.
#[test]
fn every_guarded_fast_path_owns_a_catalog_format() {
    let formats: std::collections::BTreeSet<&'static str> = catalog_entries()
        .map(|(_, meta)| meta.format.as_str())
        .collect();
    for fast_path in FastPath::ALL {
        assert!(
            formats.contains(fast_path.format()),
            "guarded fast path {} owns format {:?}, which no catalog key uses; \
             the guard is classifying nothing",
            fast_path.payload(),
            fast_path.format()
        );
    }
}

/// Catalog keys resolve to public sources, not local paths. Typed-decoder
/// coverage must therefore reach the shared `HuggingFace`/`Url` reader; a
/// local-file-only optimization cannot cover catalog ingestion.
#[test]
fn no_catalog_key_resolves_to_a_local_path() {
    let mut path_keys = Vec::new();
    for (key, meta) in catalog_entries() {
        let config = production_load_config(key, meta);
        if matches!(config.source, DatasetSource::Path(_)) {
            path_keys.push(format!("{key} -> {}", describe_source(&config.source)));
        }
    }
    assert!(
        path_keys.is_empty(),
        "these catalog keys now resolve to a local path, which changes which \
         fast paths they can reach: {path_keys:?}"
    );
}

/// The catalog keys that own a fast path but do not reach it.
///
/// Non-reachability is not always a missing optimization: a route may opt out
/// deliberately. The exact list pins both these policy choices and constraints
/// so changes require an explicit decision rather than an invented coverage win.
///
/// Four catalog keys remain outside the typed routes. `blazedit_10k`,
/// `blazedit_5k` and `mmstar` are `hf_instruction_response` rows whose options
/// require a prompt template or media column, beyond the retained prompt member.
/// `sharegpt` is a whole-document ShareGpt URL that deliberately keeps generic
/// decode after the measured typed-route regression; see
/// `sharegpt_catalog_key_keeps_the_generic_path`. It is not an instruction row.
/// Merely routing these keys through the shared reader does not remove either
/// constraint.
#[test]
fn catalog_keys_that_still_miss_their_optimization() {
    let mut missing: Vec<&'static str> = Vec::new();
    for (key, meta) in catalog_entries() {
        let config = production_load_config(key, meta);
        for fast_path in FastPath::ALL {
            if fast_path.format() != meta.format {
                continue;
            }
            if !fast_path.is_reached(&meta.format, &config) {
                missing.push(key);
            }
        }
    }
    missing.sort_unstable();

    let mut expected: Vec<&str> = vec!["blazedit_10k", "blazedit_5k", "mmstar", "sharegpt"];
    expected.sort_unstable();

    assert_eq!(
        missing, expected,
        "the set of catalog keys that own a fast path but never execute it changed. \
         A key that left this list had its optimization made reachable; a key that \
         joined it regressed."
    );
}

/// The `hf_instruction_response` gate has a second, independent blocker.
///
/// Routing the typed decoder through the `HuggingFace`/`Url` acquisition path
/// satisfies the source half of the gate, but the prompt-column-only decode
/// still cannot serve a row that needs a `prompt_template` or a media column:
/// the composer reads more of those rows than the one prompt member. Three
/// catalog keys ask for exactly that, so they keep the generic path. Pinned so
/// the reason is recorded rather than rediscovered.
#[test]
fn hf_instruction_keys_needing_a_template_or_media_column_cannot_take_the_fast_path() {
    let mut blocked = Vec::new();
    for (key, meta) in catalog_entries() {
        if meta.format != "hf_instruction_response" {
            continue;
        }
        for option in [
            "prompt_template",
            "image_column",
            "video_column",
            "audio_column",
        ] {
            if meta.options.contains_key(option) {
                blocked.push((key, option));
            }
        }
    }
    assert_eq!(
        blocked,
        vec![
            ("blazedit_10k", "prompt_template"),
            ("blazedit_5k", "prompt_template"),
            ("mmstar", "image_column"),
        ],
        "the set of hf_instruction_response catalog keys whose options exclude the \
         prompt-column-only decode changed"
    );
}

// ---------------------------------------------------------------------------
// Execution: each fast path really fires when its gate is satisfied.
// ---------------------------------------------------------------------------

/// Write `rows` as a JSONL file and return its path.
fn write_jsonl(directory: &tempfile::TempDir, name: &str, rows: &[Value]) -> PathBuf {
    let path = directory.path().join(name);
    let body = rows
        .iter()
        .map(|row| row.to_string())
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, body).expect("write the JSONL fixture");
    path
}

/// The typed payload variant a row carries, if any.
fn typed_kind(row: &RawRow) -> Option<&'static str> {
    row.typed.as_ref().map(|typed| match typed {
        TypedRowPayload::Mooncake(_) => "Mooncake",
        TypedRowPayload::RawPayload(_) => "RawPayload",
        TypedRowPayload::Sharegpt(_) => "Sharegpt",
        TypedRowPayload::SpeedBench(_) => "SpeedBench",
        TypedRowPayload::SpecBench(_) => "SpecBench",
        TypedRowPayload::Bailian(_) => "Bailian",
        TypedRowPayload::Burst(_) => "Burst",
        TypedRowPayload::Baseten(_) => "Baseten",
        TypedRowPayload::HfInstruction(_) => "HfInstruction",
        TypedRowPayload::SageMaker(_) => "SageMaker",
        TypedRowPayload::MtBench(_) => "MtBench",
        TypedRowPayload::SingleTurn(_) => "SingleTurn",
    })
}

/// Assert every row took the typed decode and none kept a `Value` tree.
fn assert_typed(rows: &[RawRow], expected: &str, label: &str) {
    assert!(!rows.is_empty(), "{label}: the loader returned no rows");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            typed_kind(row),
            Some(expected),
            "{label}: row {index} did not take the typed decode (value is {}); \
             the fast path did not execute",
            if row.value.is_null() {
                "null".to_string()
            } else {
                format!("a {} tree", row.value)
            }
        );
        assert!(
            row.value.is_null(),
            "{label}: row {index} kept a Value tree alongside the typed payload"
        );
    }
}

/// Assert every row took the generic `Value` decode.
fn assert_generic(rows: &[RawRow], label: &str) {
    assert!(!rows.is_empty(), "{label}: the loader returned no rows");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            typed_kind(row),
            None,
            "{label}: row {index} unexpectedly took the typed decode"
        );
        assert!(
            !row.value.is_null(),
            "{label}: row {index} has neither a typed payload nor a Value tree"
        );
    }
}

#[tokio::test]
async fn spec_bench_typed_decode_executes_for_a_local_jsonl_file() {
    let directory = tempfile::tempdir().expect("temp dir");
    let path = write_jsonl(
        &directory,
        "question.jsonl",
        &[json!({"turns": ["first turn", "second turn"]})],
    );
    let config = LoadConfig::new(DatasetSource::Path(path.clone()));
    assert!(
        spec_bench_typed_jsonl_path(&config.source).is_some(),
        "the gate must accept a local JSONL path"
    );
    let rows = SpecBenchDatasetLoader
        .load(&config)
        .await
        .expect("load the spec_bench fixture");
    assert_typed(&rows, "SpecBench", "spec_bench local JSONL");
}

/// Both SPEED-Bench routes decode through
/// `crate::dataset::loader::speed_bench_rows_from_path`, so executing it here
/// proves the decoder behind the catalog route as well as the local-path one.
#[tokio::test]
async fn speed_bench_typed_decode_executes_for_a_local_jsonl_file() {
    let directory = tempfile::tempdir().expect("temp dir");
    let path = write_jsonl(
        &directory,
        "qualitative.jsonl",
        &[json!({
            // The typed decode requires the pinned 32-character question id;
            // a short id is rejected and falls back to the generic path.
            "question_id": "0123456789abcdef0123456789abcdef",
            "category": "coding",
            "messages": [{"role": "user", "content": "hello"}],
        })],
    );
    let config = LoadConfig::new(DatasetSource::Path(path.clone()));
    assert!(
        speed_bench_typed_jsonl_path(&config.source).is_some(),
        "the gate must accept a local JSONL path"
    );
    let rows = SpeedBenchDatasetLoader::PUBLIC
        .load(&config)
        .await
        .expect("load the SPEED-Bench fixture");
    assert_typed(&rows, "SpeedBench", "speed_bench local JSONL");
}

#[tokio::test]
async fn sharegpt_typed_decode_executes_for_a_local_jsonl_file() {
    let directory = tempfile::tempdir().expect("temp dir");
    let path = write_jsonl(
        &directory,
        "sharegpt.jsonl",
        &[json!({
            "conversations": [
                {"from": "human", "value": "hi"},
                {"from": "gpt", "value": "hello"},
            ],
        })],
    );
    let config = LoadConfig::new(DatasetSource::Path(path.clone()));
    assert!(
        sharegpt_typed_jsonl_path(&config.source).is_some(),
        "the gate must accept a local JSONL path"
    );
    let rows = ShareGptDatasetLoader
        .load(&config)
        .await
        .expect("load the sharegpt fixture");
    assert_typed(&rows, "Sharegpt", "sharegpt local JSONL");
}

#[tokio::test]
async fn hf_instruction_typed_decode_executes_for_a_local_jsonl_file() {
    let directory = tempfile::tempdir().expect("temp dir");
    let path = write_jsonl(
        &directory,
        "instruction.jsonl",
        &[json!({"instruction": "do the thing", "output": "done"})],
    );
    let mut config = LoadConfig::new(DatasetSource::Path(path.clone()));
    config
        .options
        .insert("prompt_column".to_string(), json!("instruction"));
    assert!(
        hf_instruction_typed_jsonl_path(&config).is_some(),
        "the gate must accept a local JSONL path with a prompt column"
    );
    let rows = HfInstructionDatasetLoader
        .load(&config)
        .await
        .expect("load the hf_instruction fixture");
    assert_typed(&rows, "HfInstruction", "hf_instruction local JSONL");
}

// ---------------------------------------------------------------------------
// Execution on the real catalog route, for the keys whose source is a URL.
// ---------------------------------------------------------------------------

/// Serves one fixed body for every fetch, so a URL-backed catalog key can be
/// loaded without a network.
struct StaticFetcher(Bytes);

#[async_trait]
impl DatasetFetcher for StaticFetcher {
    async fn fetch(
        &self,
        _url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> crate::dataset::error::Result<Bytes> {
        Ok(self.0.clone())
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> crate::dataset::error::Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

/// Routes a Hugging Face catalog key's requests so the Dataset Viewer `/rows`
/// attempt fails and the repository-artifact fallback serves a Parquet file.
///
/// `alpaca` and `alpaca_cleaned` resolve to `data/*.parquet`, so a wide corpus
/// takes this route whenever the Viewer is unavailable. The typed decode must
/// execute here too.
struct ParquetFallbackFetcher {
    parquet: Bytes,
    commit: String,
}

#[async_trait]
impl DatasetFetcher for ParquetFallbackFetcher {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> crate::dataset::error::Result<Bytes> {
        if url.contains("datasets-server.huggingface.co/rows") {
            return Err(crate::dataset::error::DatasetError::Validation(
                "forced /rows failure to exercise the Parquet fallback".to_string(),
            ));
        }
        if url.contains("/api/datasets/") {
            return Ok(Bytes::from(
                serde_json::to_vec(&json!({
                    "sha": self.commit,
                    "siblings": [{"rfilename": "data/train.parquet"}],
                }))
                .expect("serialize revision metadata"),
            ));
        }
        if url.contains("/resolve/") {
            return Ok(self.parquet.clone());
        }
        Err(crate::dataset::error::DatasetError::Validation(format!(
            "unexpected URL in the Parquet fallback test: {url}"
        )))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> crate::dataset::error::Result<Bytes> {
        self.fetch(url, "", bearer_token).await
    }
}

/// Load a URL-backed catalog key through its real production loader and return
/// the rows.
async fn load_url_catalog_key(key: &str, body: &str) -> (LoadConfig, Vec<RawRow>) {
    let (_, meta) = aiperf_core::config::model::public_catalog::lookup_entry(key)
        .unwrap_or_else(|| panic!("catalog key {key:?} is missing"));
    let mut config = production_load_config(key, meta);
    assert!(
        matches!(config.source, DatasetSource::Url(_)),
        "{key}: expected a URL source, got {}",
        describe_source(&config.source)
    );
    config.fetcher = Arc::new(StaticFetcher(Bytes::from(body.to_string())));
    let loader: Arc<dyn DatasetLoader> = match meta.format.as_str() {
        "spec_bench" => Arc::new(SpecBenchDatasetLoader),
        "sharegpt" => Arc::new(ShareGptDatasetLoader),
        other => panic!("{key}: unexpected format {other:?} for this guard"),
    };
    let rows = loader
        .load(&config)
        .await
        .unwrap_or_else(|error| panic!("{key}: the production loader failed: {error}"));
    (config, rows)
}

/// `spec_bench` is a URL-backed catalog key, and its typed decode runs.
///
/// This is the execution proof for the reachability claim: the real loader,
/// the real catalog source, and a real body — and the rows come back typed.
#[tokio::test]
async fn spec_bench_catalog_key_takes_the_typed_path() {
    let (config, rows) =
        load_url_catalog_key("spec_bench", r#"{"turns": ["first turn", "second turn"]}"#).await;
    assert!(
        spec_bench_takes_typed_decode(&config),
        "spec_bench resolves to {}; the shared reader must apply the typed decoder",
        describe_source(&config.source)
    );
    assert_typed(&rows, "SpecBench", "spec_bench catalog key");
}

/// The shipped `sharegpt` key resolves to a **whole-document** `.json` URL.
///
/// The shared reader's whole-body `Value` decode is the acceptance authority
/// on that route, so the typed decoder is additional work: a same-binary
/// toggle measured **+24.4% `load()`** on a 2,000-row whole-document corpus
/// with identical composed output. The key therefore keeps the generic reader
/// and is recorded in the "still misses" list rather than claimed as a win.
#[tokio::test]
async fn sharegpt_catalog_key_keeps_the_generic_path() {
    let (config, rows) = load_url_catalog_key(
        "sharegpt",
        r#"{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}"#,
    )
    .await;
    assert!(
        !sharegpt_takes_typed_decode(&config),
        "sharegpt resolves to {}; a whole-document body must keep the generic reader",
        describe_source(&config.source)
    );
    assert_generic(&rows, "sharegpt catalog key");
}

/// A line-delimited `sharegpt` URL is decoded per line, so the typed decoder
/// replaces the per-line `Value` tree and does run.
#[tokio::test]
async fn sharegpt_line_delimited_url_takes_the_typed_path() {
    let (_, meta) = aiperf_core::config::model::public_catalog::lookup_entry("sharegpt")
        .expect("catalog key \"sharegpt\" is missing");
    let mut config = production_load_config("sharegpt", meta);
    config.source = DatasetSource::Url("https://example.invalid/sharegpt.jsonl".into());
    config.fetcher = Arc::new(StaticFetcher(Bytes::from(
        "{\"conversations\": [{\"from\": \"human\", \"value\": \"hi\"}, \
         {\"from\": \"gpt\", \"value\": \"hello\"}]}\n\
         {\"conversations\": [{\"from\": \"human\", \"value\": \"again\"}, \
         {\"from\": \"gpt\", \"value\": \"ok\"}]}\n"
            .to_string(),
    )));
    assert!(
        sharegpt_takes_typed_decode(&config),
        "a .jsonl URL is decoded per line; the typed decoder must run"
    );
    let rows = ShareGptDatasetLoader
        .load(&config)
        .await
        .expect("load the .jsonl sharegpt URL");
    assert_typed(&rows, "Sharegpt", "sharegpt .jsonl URL");
}

/// Every `hf_instruction_response` catalog key whose options permit the
/// prompt-column-only decode reaches it through the real Hugging Face route.
///
/// The catalog resolves these keys to a `HuggingFace` source, so the served
/// `/rows` page is the production corpus. The decoder must fire on that page,
/// not only on a local file.
#[tokio::test]
async fn hf_instruction_catalog_key_takes_the_typed_path() {
    let (_, meta) = aiperf_core::config::model::public_catalog::lookup_entry("alpaca")
        .expect("catalog key \"alpaca\" is missing");
    let mut config = production_load_config("alpaca", meta);
    assert!(
        matches!(config.source, DatasetSource::HuggingFace { .. }),
        "alpaca: expected a Hugging Face source, got {}",
        describe_source(&config.source)
    );
    assert!(
        hf_instruction_takes_typed_decode(&config),
        "alpaca: the prompt-column-only decode must be permitted by its catalog options"
    );
    config.fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&json!({
            "num_rows_total": 1,
            "rows": [{"row": {
                "instruction": "do the thing",
                "input": "",
                "output": "unread completion",
            }}],
        }))
        .expect("serialize the served page"),
    )));
    let rows = HfInstructionDatasetLoader
        .load(&config)
        .await
        .expect("load the alpaca catalog source");
    assert_typed(&rows, "HfInstruction", "alpaca catalog key");
}

/// A wide `alpaca` corpus takes the repository-artifact fallback when the
/// Dataset Viewer `/rows` API is unavailable, and `alpaca`'s artifact is
/// `data/*.parquet`. The typed decode must execute on that fallback too.
///
/// The Parquet readers take the decoder and offer each row's re-encoded
/// projection, so this route also executes the typed decode; catalog
/// reachability alone does not establish fallback execution. This test forces
/// the fallback with a real Parquet artifact and observes the typed payload.
#[tokio::test]
async fn hf_instruction_catalog_key_takes_the_typed_path_on_the_parquet_fallback() {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";

    let schema = Arc::new(
        parse_message_type(
            "message schema { REQUIRED BYTE_ARRAY instruction (UTF8); \
             REQUIRED BYTE_ARRAY output (UTF8); }",
        )
        .expect("valid Parquet schema"),
    );
    let mut parquet_bytes = Vec::new();
    {
        let mut writer = SerializedFileWriter::new(&mut parquet_bytes, schema, Default::default())
            .expect("Parquet writer");
        let mut row_group = writer.next_row_group().expect("row group");
        let mut instruction = row_group
            .next_column()
            .expect("instruction column")
            .expect("present");
        instruction
            .typed::<ByteArrayType>()
            .write_batch(
                &[
                    ByteArray::from("do the thing".as_bytes().to_vec()),
                    ByteArray::from("do the other".as_bytes().to_vec()),
                ],
                None,
                None,
            )
            .expect("write instruction column");
        instruction.close().expect("close instruction column");
        let mut output = row_group
            .next_column()
            .expect("output column")
            .expect("present");
        output
            .typed::<ByteArrayType>()
            .write_batch(
                &[
                    ByteArray::from("unread completion".as_bytes().to_vec()),
                    ByteArray::from("also unread".as_bytes().to_vec()),
                ],
                None,
                None,
            )
            .expect("write output column");
        output.close().expect("close output column");
        row_group.close().expect("close row group");
        writer.close().expect("close Parquet writer");
    }

    let (_, meta) = aiperf_core::config::model::public_catalog::lookup_entry("alpaca")
        .expect("catalog key \"alpaca\" is missing");
    let mut config = production_load_config("alpaca", meta);
    assert!(
        hf_instruction_takes_typed_decode(&config),
        "alpaca: the prompt-column-only decode must be permitted by its catalog options"
    );
    config.fetcher = Arc::new(ParquetFallbackFetcher {
        parquet: Bytes::from(parquet_bytes),
        commit: COMMIT.to_string(),
    });
    let rows = HfInstructionDatasetLoader
        .load(&config)
        .await
        .expect("load the alpaca catalog source through the Parquet fallback");
    assert_eq!(rows.len(), 2);
    assert_typed(
        &rows,
        "HfInstruction",
        "alpaca catalog key, Parquet fallback",
    );
}

/// A catalog key that asks for a prompt template still takes the generic path.
///
/// This is the execution proof for the second, independent blocker:
/// `blazedit_5k` sets `prompt_template`, so the composer reads columns the
/// prompt-column-only decode does not keep. Routing the decoder through the
/// Hugging Face source cannot make this key typed, and the guard says so
/// rather than claiming a win that does not exist.
#[tokio::test]
async fn hf_instruction_template_catalog_key_takes_the_generic_path() {
    let (_, meta) = aiperf_core::config::model::public_catalog::lookup_entry("blazedit_5k")
        .expect("catalog key \"blazedit_5k\" is missing");
    let mut config = production_load_config("blazedit_5k", meta);
    assert!(
        !hf_instruction_takes_typed_decode(&config),
        "blazedit_5k sets prompt_template; the prompt-column-only decode must decline"
    );
    config.fetcher = Arc::new(StaticFetcher(Bytes::from(
        serde_json::to_vec(&json!({
            "num_rows_total": 1,
            "rows": [{"row": {
                "code": "print(1)",
                "change_request": "return 2",
            }}],
        }))
        .expect("serialize the served page"),
    )));
    let rows = HfInstructionDatasetLoader
        .load(&config)
        .await
        .expect("load the blazedit_5k catalog source");
    assert_generic(&rows, "blazedit_5k catalog key");
}

// ---------------------------------------------------------------------------
// The catalog-side gate inputs, pinned as data.
// ---------------------------------------------------------------------------

/// The catalog options a fast path reads must be the ones the catalog actually
/// authors, so a key cannot be excluded from a fast path by an option name
/// this crate never looks up.
#[test]
fn catalog_options_use_the_option_names_the_gates_read() {
    const GATE_OPTIONS: &[&str] = &[
        "prompt_column",
        "prompt_template",
        "image_column",
        "video_column",
        "audio_column",
        "conversation_column",
        "message_content_key",
        "multi_turn",
        "category",
    ];
    let mut unknown: Vec<(String, String)> = Vec::new();
    for (key, meta) in catalog_entries() {
        for option in meta.options.keys() {
            if !GATE_OPTIONS.contains(&option.as_str()) {
                unknown.push((key.to_string(), option.clone()));
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "catalog options this guard does not model: {unknown:?}. Add them to \
         GATE_OPTIONS and to the gate that reads them."
    );
}
