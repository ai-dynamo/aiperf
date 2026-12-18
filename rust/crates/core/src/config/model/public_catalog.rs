// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Embedded public-dataset source, format, and option metadata.
//!
//! `max_conversations` is computed at runtime rather than stored in the catalog.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::Deserialize;

/// Static per-dataset catalog metadata.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicMeta {
    /// Native loader format id.
    pub format: String,
    /// Source coordinates (HuggingFace or URL).
    pub source: serde_json::Value,
    /// Static loader options (columns/multi_turn/template).
    pub options: serde_json::Map<String, serde_json::Value>,
    /// Whether the loader streams rows (affects `max_conversations`).
    pub streaming: bool,
    /// Whether `entries` takes precedence for `max_conversations`.
    pub entries_first: bool,
    /// Whether the loader plans its selection itself (per session, from a
    /// manifest), so neither `max_conversations` nor a row cap may be derived
    /// for it: a row cap would cut a session mid-trajectory, and the oracle
    /// applies no request-count bound to these loaders at all
    /// (`BaseHFDatasetLoader._max_conversations` returns None when not
    /// streaming). Currently `h_cua_perf`.
    #[serde(default)]
    pub session_planned: bool,
    /// Whether the loader's records always carry timing data (the oracle's
    /// `PublicDatasetLoaderMetadata.has_timing_data`); gates `fixed_schedule`
    /// phases at
    /// config resolution.
    #[serde(default)]
    pub has_timing: bool,
    /// Default for the dataset's `end_conversation_on_truncation` option when
    /// the user leaves it unset (the oracle's
    /// `PublicDatasetLoaderMetadata.end_conversation_on_truncation`). True for
    /// multi-turn benchmark suites whose follow-up prompts assume a complete
    /// prior answer (SPEED-Bench qualitative and its per-category splits, and
    /// `spec_al_mtbench`). Absent means false.
    #[serde(default)]
    pub end_conversation_on_truncation: bool,
    /// Whether the loader defaults to one full pass over every conversation
    /// when the user authors no stop condition (the oracle's
    /// `PublicDatasetLoaderMetadata.full_pass_by_default`). The CLI resolves
    /// the implicit stop bound to `sessions: all` for these datasets instead
    /// of the generic request floor.
    #[serde(default)]
    pub full_pass_by_default: bool,
}

#[expect(
    clippy::expect_used,
    reason = "invariant: public_datasets.yaml is a checked-in asset embedded at compile time and parsed by the catalog unit tests"
)]
static CATALOG: LazyLock<BTreeMap<String, PublicMeta>> = LazyLock::new(|| {
    let catalog: BTreeMap<String, PublicMeta> =
        serde_yaml::from_str(include_str!("../../../resources/public_datasets.yaml"))
            .expect("embedded public_datasets.yaml is valid");
    // Alias resolution normalizes the query and then exact-matches. That is
    // unambiguous only when every key is already in normal form, so fail
    // closed at startup on a non-normalized key — a catalog authoring error,
    // never user input.
    for key in catalog.keys() {
        assert_eq!(
            normalize_name(key),
            key.as_str(),
            "public-dataset catalog keys must be normalized (lowercase, no dashes): {key:?}"
        );
    }
    catalog
});

/// Normalize a public-dataset name exactly as the Python oracle does
/// (`_normalize_name`, ai-dynamo/aiperf @ 62510dc2b):
/// lowercase, dashes to
/// underscores. The oracle applies it to `--public-dataset` values at enum
/// parse time via `_missing_`, so the native
/// CLI and Config-v2 paths do the same before catalog lookup.
///
/// Delegates to the shared oracle-normalization seam
/// ([`crate::registry::registry_id::normalize_ident`]) so there is one
/// implementation of the rule.
pub fn normalize_name(name: &str) -> String {
    crate::registry::registry_id::normalize_ident(name)
}

/// Look up a public dataset by name, returning the canonical catalog key and
/// its metadata. The name is normalized with [`normalize_name`] before the
/// lookup, matching the oracle's `--public-dataset` enum parsing; catalog
/// keys are guaranteed normalized at startup, so a normalized exact match is
/// the complete resolution.
pub fn lookup_entry(name: &str) -> Option<(&'static str, &'static PublicMeta)> {
    let normalized = normalize_name(name);
    CATALOG
        .get_key_value(normalized.as_str())
        .map(|(key, meta)| (key.as_str(), meta))
}

/// Look up a public dataset by name. See [`lookup_entry`].
pub fn lookup(name: &str) -> Option<&'static PublicMeta> {
    lookup_entry(name).map(|(_, meta)| meta)
}

/// Iterate every catalog entry as `(name, metadata)`.
///
/// Exposed so cross-crate tests (in the `aiperf` CLI crate, which can depend on
/// the runtime loader registry) can validate that every catalog format
/// resolves.
pub fn catalog_entries() -> impl Iterator<Item = (&'static str, &'static PublicMeta)> {
    CATALOG.iter().map(|(name, meta)| (name.as_str(), meta))
}

/// Source `type` of a catalog entry that downloads exactly one file of a
/// Hugging Face dataset repository.
///
/// The catalog spelling is `{type, dataset, path_template[, revision]}`, where
/// `path_template` names the file with a `{subset}` placeholder that the
/// authored `--hf-subset`/`hf_subset` fills. Resolution
/// ([`resolve_hub_file_source`]) replaces it with the exact repository-relative
/// `path`, so a resolved run carries `{type, dataset, path[, revision]}`.
pub const HUB_FILE_SOURCE_TYPE: &str = "hugging_face_file";

/// The placeholder `path_template` substitutes with the authored subset.
const SUBSET_PLACEHOLDER: &str = "{subset}";

/// Longest accepted subset, a bound on a value joined into a cache path.
const MAX_HUB_FILE_SUBSET_LEN: usize = 256;

/// Whether `source` is a single-file Hugging Face source.
pub fn is_hub_file_source(source: &serde_json::Value) -> bool {
    source.get("type").and_then(serde_json::Value::as_str) == Some(HUB_FILE_SOURCE_TYPE)
}

/// Refuse a subset that is not a relative path of safe segments.
///
/// The subset becomes part of a repository file path that the hub cache joins
/// onto its snapshot directory, so this is an unsafe-path boundary: every `/`
/// separated segment must be non-empty, must not be `.` or `..`, and may only
/// use ASCII letters, digits, `-`, `_` and `.`. That rules out absolute paths,
/// backslashes, drive letters, traversal and control characters by
/// construction instead of by enumeration.
pub fn validate_hub_file_subset(subset: &str) -> Result<(), String> {
    let refuse = |reason: &str| {
        Err(format!(
            "hf_subset {subset:?} is not a valid dataset file name: {reason}"
        ))
    };
    if subset.is_empty() {
        return refuse("it is empty");
    }
    if subset.len() > MAX_HUB_FILE_SUBSET_LEN {
        return refuse("it is longer than 256 bytes");
    }
    for segment in subset.split('/') {
        if segment.is_empty() {
            return refuse("it has an empty path segment (a leading, trailing or doubled '/')");
        }
        if segment == "." || segment == ".." {
            return refuse("'.' and '..' segments are not allowed");
        }
        if !segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
        {
            return refuse(
                "segments may only use ASCII letters, digits, '-', '_' and '.', separated by '/'",
            );
        }
    }
    Ok(())
}

/// The refusal for a single-file dataset selected without a subset.
///
/// `agentperf_v2` keeps the oracle loader's exact wording.
fn missing_hub_file_subset(name: &str) -> String {
    match name {
        "agentperf_v2" => {
            "AgentPerf v2 needs --hf-subset <model>/<side>, for example glm-5.3-flash/public."
                .to_owned()
        }
        _ => format!("public dataset {name} needs --hf-subset to select the file to download"),
    }
}

/// Resolve a single-file catalog source against the authored subset.
///
/// `source` is the catalog spelling `{type: hugging_face_file, dataset,
/// path_template[, revision]}`; the result is `{type, dataset, path[,
/// revision]}` with `path` the template filled by the validated `subset`.
/// A missing subset, an unsafe subset, or a malformed source is refused.
pub fn resolve_hub_file_source(
    name: &str,
    source: &serde_json::Value,
    subset: Option<&str>,
) -> Result<serde_json::Value, String> {
    let object = source
        .as_object()
        .filter(|_| is_hub_file_source(source))
        .ok_or_else(|| format!("public dataset {name} has no {HUB_FILE_SOURCE_TYPE} source"))?;
    let subset = subset.ok_or_else(|| missing_hub_file_subset(name))?;
    validate_hub_file_subset(subset)?;
    let dataset = object
        .get("dataset")
        .and_then(serde_json::Value::as_str)
        .filter(|dataset| !dataset.trim().is_empty())
        .ok_or_else(|| format!("public dataset {name} source names no repository"))?;
    let template = object
        .get("path_template")
        .and_then(serde_json::Value::as_str)
        .filter(|template| template.matches(SUBSET_PLACEHOLDER).count() == 1)
        .ok_or_else(|| {
            format!(
                "public dataset {name} source must carry a path_template with exactly one \
                 {SUBSET_PLACEHOLDER} placeholder"
            )
        })?;
    let mut resolved = serde_json::Map::new();
    resolved.insert("type".to_owned(), HUB_FILE_SOURCE_TYPE.into());
    resolved.insert("dataset".to_owned(), dataset.into());
    resolved.insert(
        "path".to_owned(),
        template.replace(SUBSET_PLACEHOLDER, subset).into(),
    );
    if let Some(revision) = object.get("revision") {
        let revision = revision
            .as_str()
            .filter(|revision| !revision.trim().is_empty())
            .ok_or_else(|| format!("public dataset {name} revision must be a non-empty string"))?;
        resolved.insert("revision".to_owned(), revision.into());
    }
    Ok(serde_json::Value::Object(resolved))
}

/// Recover the authored subset from a resolved single-file source.
///
/// The inverse of [`resolve_hub_file_source`] for catalog entry `name`: the
/// subset whose filled `path_template` is exactly `resolved.path`. `None` when
/// `name` is not a single-file catalog entry or no valid subset fills its
/// template to that path, so a caller never re-spells a source it cannot
/// reproduce.
pub fn hub_file_subset(name: &str, resolved: &serde_json::Value) -> Option<String> {
    let meta = lookup(name)?;
    let template = meta.source.get("path_template")?.as_str()?;
    let (prefix, suffix) = template.split_once(SUBSET_PLACEHOLDER)?;
    let path = resolved.get("path")?.as_str()?;
    let subset = path.strip_prefix(prefix)?.strip_suffix(suffix)?;
    let refilled = resolve_hub_file_source(name, &meta.source, Some(subset)).ok()?;
    (refilled.get("path") == resolved.get("path")).then(|| subset.to_owned())
}

/// Compute `max_conversations`.
///
/// Session-planned loaders get no cap; entries-first loaders prefer
/// `entries`; streaming loaders otherwise use the request cap.
pub fn max_conversations(
    meta: &PublicMeta,
    entries: Option<u32>,
    request_count: Option<u64>,
) -> Option<u32> {
    // Session-planned loaders own their selection; the oracle derives no
    // conversation cap for them (`_max_conversations` is None when not
    // streaming).
    if meta.session_planned {
        return None;
    }
    if meta.entries_first && entries.is_some() {
        return entries;
    }
    if meta.streaming {
        // The streaming bound is the request cap; a count beyond `u32::MAX`
        // saturates (the repo's convention for oversized positives) rather
        // than wrapping into a too-small cap.
        if let Some(cap) = request_count.map(|n| u32::try_from(n).unwrap_or(u32::MAX)) {
            return Some(cap);
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agentperf_v2_is_a_native_single_file_dag_source() {
        let meta = lookup("agentperf-v2").expect("agentperf_v2 in catalog");
        assert_eq!(meta.format, "dag_jsonl");
        assert_eq!(
            meta.source,
            serde_json::json!({
                "type": "hugging_face_file",
                "dataset": "ArtificialAnalysis/agentperf-v2",
                "path_template": "{subset}.dag.jsonl",
            })
        );
        assert!(meta.options.is_empty());
        assert!(!meta.streaming && !meta.entries_first && !meta.has_timing);
        assert!(!meta.session_planned);
    }

    #[test]
    fn hub_file_subset_names_exactly_one_repository_file() {
        let meta = lookup("agentperf_v2").unwrap();
        for (subset, path) in [
            ("glm-5.3-flash/public", "glm-5.3-flash/public.dag.jsonl"),
            (
                "deepseek-v4.1-flash/public",
                "deepseek-v4.1-flash/public.dag.jsonl",
            ),
            ("kimi-k3/public", "kimi-k3/public.dag.jsonl"),
        ] {
            let resolved = resolve_hub_file_source("agentperf_v2", &meta.source, Some(subset))
                .expect("a model/side subset resolves");
            assert_eq!(
                resolved,
                serde_json::json!({
                    "type": "hugging_face_file",
                    "dataset": "ArtificialAnalysis/agentperf-v2",
                    "path": path,
                })
            );
        }
        let mut pinned = meta.source.clone();
        pinned["revision"] = serde_json::json!("v2.0");
        let resolved =
            resolve_hub_file_source("agentperf_v2", &pinned, Some("kimi-k3/public")).unwrap();
        assert_eq!(resolved["revision"], serde_json::json!("v2.0"));
        assert!(resolved.get("path_template").is_none());
    }

    #[test]
    fn hub_file_subset_inverts_resolution_exactly() {
        let meta = lookup("agentperf_v2").unwrap();
        for subset in ["glm-5.3-flash/public", "kimi-k3/public", "a"] {
            let resolved =
                resolve_hub_file_source("agentperf_v2", &meta.source, Some(subset)).unwrap();
            assert_eq!(
                hub_file_subset("agentperf-v2", &resolved).as_deref(),
                Some(subset)
            );
        }
        for path in ["", ".dag.jsonl", "glm/public.jsonl", "../x.dag.jsonl"] {
            let resolved = serde_json::json!({"type": "hugging_face_file", "path": path});
            assert_eq!(hub_file_subset("agentperf_v2", &resolved), None, "{path}");
        }
        let resolved = serde_json::json!({"path": "glm/public.dag.jsonl"});
        assert_eq!(hub_file_subset("sharegpt", &resolved), None);
        assert_eq!(hub_file_subset("no_such_dataset", &resolved), None);
    }

    #[test]
    fn hub_file_subset_is_required_with_the_oracle_message() {
        let meta = lookup("agentperf_v2").unwrap();
        assert_eq!(
            resolve_hub_file_source("agentperf_v2", &meta.source, None).unwrap_err(),
            "AgentPerf v2 needs --hf-subset <model>/<side>, for example glm-5.3-flash/public."
        );
    }

    #[test]
    fn hub_file_subset_refuses_unsafe_paths() {
        let meta = lookup("agentperf_v2").unwrap();
        for subset in [
            "",
            "..",
            "../secrets",
            "glm/../../etc",
            "/etc/passwd",
            "glm-5.3-flash/public/",
            "glm//public",
            "./public",
            "glm\\public",
            "C:/public",
            "glm public",
            "glm\npublic",
            "glm\u{0}public",
            "glm/%2e%2e/public",
            &"a".repeat(257),
        ] {
            let error = resolve_hub_file_source("agentperf_v2", &meta.source, Some(subset))
                .expect_err("an unsafe subset is refused");
            assert!(
                error.contains("is not a valid dataset file name"),
                "{subset:?}: {error}"
            );
        }
    }

    #[test]
    fn hub_file_source_resolution_fails_closed_on_malformed_sources() {
        for source in [
            serde_json::json!({"type": "hugging_face", "dataset": "a/b"}),
            serde_json::json!({"type": "hugging_face_file", "path_template": "{subset}.x"}),
            serde_json::json!({"type": "hugging_face_file", "dataset": "a/b"}),
            serde_json::json!({"type": "hugging_face_file", "dataset": "a/b", "path_template": "fixed.x"}),
            serde_json::json!({"type": "hugging_face_file", "dataset": "a/b",
                "path_template": "{subset}/{subset}.x"}),
            serde_json::json!({"type": "hugging_face_file", "dataset": "a/b",
                "path_template": "{subset}.x", "revision": ""}),
        ] {
            assert!(
                resolve_hub_file_source("demo", &source, Some("m/public")).is_err(),
                "{source}"
            );
        }
    }

    #[test]
    fn full_pass_metadata_is_exactly_the_speed_and_spec_suites() {
        let flagged = catalog_entries()
            .filter(|(_, meta)| meta.full_pass_by_default)
            .map(|(name, _)| name)
            .collect::<Vec<_>>();
        let spec = [
            "spec_bench",
            "spec_al_gsm8k",
            "spec_al_math500",
            "spec_al_humaneval",
            "spec_al_mbpp",
            "spec_al_mtbench",
        ];
        assert_eq!(flagged.iter().filter(|name| spec.contains(name)).count(), 6);
        assert_eq!(
            flagged
                .iter()
                .filter(|name| name.starts_with("speed_bench"))
                .count(),
            36
        );
        assert_eq!(flagged.len(), 42, "no other public loader opts in");
        for name in [
            "speed_bench_throughput_32k_high_entropy",
            "speed_bench_throughput_100k",
            "speed_bench_throughput_100k_low_entropy",
            "speed_bench_throughput_100k_mixed",
            "speed_bench_throughput_100k_high_entropy",
        ] {
            assert!(flagged.contains(&name), "{name} must opt into full passes");
        }
        assert!(!flagged.contains(&"agentperf_v2"));
    }

    #[test]
    fn sharegpt_is_url_backed() {
        let meta = lookup("sharegpt").expect("sharegpt in catalog");
        assert_eq!(meta.format, "sharegpt");
        assert_eq!(meta.source["type"], serde_json::json!("url"));
    }

    /// The blazedit template is the oracle's, byte for byte.
    ///
    /// The reference is the oracle-extracted registry snapshot, pulled from
    /// the plugin registry by the public catalog generator, not a hand-written
    /// copy: it carries the double
    /// newlines and the fenced code block on its own lines that the loader
    /// formats into the request prompt
    /// (`dataset/loader/hf_instruction_response.py:84-85`). A single-newline,
    /// inline-fence variant silently changes every Blazedit prompt. The
    /// emitted-bytes golden must hold the same template, so it cannot drift
    /// from the snapshot either.
    #[test]
    fn blazedit_prompt_templates_match_the_oracle_plugin_registry() {
        let snapshot: serde_yaml::Value = serde_yaml::from_str(include_str!(
            "../../../../../contracts/public-datasets/v1/oracle-registry-snapshot.yaml"
        ))
        .expect("parse the oracle registry snapshot");
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/public-datasets/v1/blazedit-prompt-golden.json"
        ))
        .expect("parse Blazedit oracle golden");
        for name in ["blazedit_5k", "blazedit_10k"] {
            let oracle = snapshot["public_dataset_loader"][name]["metadata"]["prompt_template"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}: oracle snapshot has no prompt_template"));
            let meta = lookup(name).expect("blazedit key in catalog");
            assert_eq!(
                meta.options
                    .get("prompt_template")
                    .and_then(|value| value.as_str()),
                Some(oracle),
                "{name}: native catalog template"
            );
            assert_eq!(
                golden["prompt_template"].as_str(),
                Some(oracle),
                "{name}: emitted-bytes golden template"
            );
        }
    }

    #[test]
    fn h_cua_perf_is_native_and_session_planned() {
        // The H CUA Perf loader plans its selection per session from
        // the manifest, so the runtime derives no conversation/row cap.
        let meta = lookup("h_cua_perf").expect("h_cua_perf in catalog");
        assert_eq!(meta.format, "h_cua_perf");
        assert!(meta.session_planned);
        assert!(!meta.streaming && !meta.entries_first && !meta.has_timing);
        assert_eq!(
            meta.source["dataset"],
            serde_json::json!("Hcompany/h_cua_perf")
        );
        assert_eq!(meta.source["split"], serde_json::json!("train"));
        assert!(
            meta.source.get("revision").is_none(),
            "floats on the default branch like the oracle"
        );
        assert_eq!(max_conversations(meta, Some(5), Some(100)), None);
        assert_eq!(max_conversations(meta, None, None), None);
    }

    #[test]
    fn agentx_pinned_alias_resolves_to_the_weka_corpus() {
        let meta = lookup("semianalysis_cc_traces_weka_062126")
            .expect("documented AgentX pinned corpus alias is in catalog");
        assert_eq!(meta.format, "weka_trace");
        assert_eq!(
            meta.source["dataset"],
            serde_json::json!("semianalysisai/cc-traces-weka-062126")
        );
    }

    /// Public-dataset selectors that must resolve through `lookup`, including aliases.
    ///
    /// `weka_hf` has no catalog dataset coordinates. It resolves through the
    /// `--hf-weka-dataset` pairing in the binary's profile module instead.
    /// Public oracle reference: ai-dynamo/aiperf @ `62510dc2b`.
    const ORACLE_PINNED_KEYS: &[&str] = &[
        "aimo",
        "aimo_aime",
        "aimo_numina_1_5",
        "aimo_numina_cot",
        "ami",
        "blazedit_10k",
        "blazedit_5k",
        "exgentic",
        "exgentic_v2",
        "gigaspeech",
        "instruct_coder",
        "librispeech",
        "llava_onevision",
        "mmstar",
        "mmvu",
        "semianalysis_cc_traces_weka",
        "semianalysis_cc_traces_weka_061326",
        "semianalysis_cc_traces_weka_061326_256k",
        "semianalysis_cc_traces_weka_061526",
        "semianalysis_cc_traces_weka_061526_256k",
        "semianalysis_cc_traces_weka_062126",
        "semianalysis_cc_traces_weka_062126_256k",
        "semianalysis_cc_traces_weka_no_subagents",
        "semianalysis_cc_traces_weka_with_subagents",
        "semianalysis_cc_traces_weka_with_subagents_060226",
        "semianalysis_cc_traces_weka_with_subagents_060226_256k",
        "semianalysis_cc_traces_weka_with_subagents_060526",
        "semianalysis_cc_traces_weka_with_subagents_060526_256k",
        "semianalysis_cc_traces_weka_with_subagents_060826",
        "semianalysis_cc_traces_weka_with_subagents_060826_256k",
        "semianalysis_cc_traces_weka_with_subagents_256k",
        "sharegpt",
        "spec_al_gsm8k",
        "spec_al_humaneval",
        "spec_al_math500",
        "spec_al_mbpp",
        "spec_al_mtbench",
        "spec_bench",
        "speed_bench_coding",
        "speed_bench_humanities",
        "speed_bench_math",
        "speed_bench_multilingual",
        "speed_bench_qa",
        "speed_bench_rag",
        "speed_bench_reasoning",
        "speed_bench_roleplay",
        "speed_bench_stem",
        "speed_bench_summarization",
        "speed_bench_throughput_100k",
        "speed_bench_throughput_100k_high_entropy",
        "speed_bench_throughput_100k_low_entropy",
        "speed_bench_throughput_100k_mixed",
        "speed_bench_throughput_16k",
        "speed_bench_throughput_16k_high_entropy",
        "speed_bench_throughput_16k_low_entropy",
        "speed_bench_throughput_16k_mixed",
        "speed_bench_throughput_1k",
        "speed_bench_throughput_1k_high_entropy",
        "speed_bench_throughput_1k_low_entropy",
        "speed_bench_throughput_1k_mixed",
        "speed_bench_throughput_2k",
        "speed_bench_throughput_2k_high_entropy",
        "speed_bench_throughput_2k_low_entropy",
        "speed_bench_throughput_2k_mixed",
        "speed_bench_throughput_32k",
        "speed_bench_throughput_32k_high_entropy",
        "speed_bench_throughput_32k_low_entropy",
        "speed_bench_throughput_32k_mixed",
        "speed_bench_throughput_8k",
        "speed_bench_throughput_8k_high_entropy",
        "speed_bench_throughput_8k_low_entropy",
        "speed_bench_throughput_8k_mixed",
        "speed_bench_qualitative",
        "speed_bench_writing",
        "spgispeech",
        "vision_arena",
        "voxpopuli",
    ];

    /// Oracle Weka-trace key → HuggingFace repo mapping, from the pinned
    /// oracle's `plugins.yaml` `public_dataset_loader` entries'
    /// `metadata.hf_dataset_name` (lines 2040-2383).
    const ORACLE_WEKA_REPOS: &[(&str, &str)] = &[
        (
            "semianalysis_cc_traces_weka",
            "semianalysisai/cc-traces-weka-no-subagents-051826",
        ),
        (
            "semianalysis_cc_traces_weka_no_subagents",
            "semianalysisai/cc-traces-weka-no-subagents-051826",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents",
            "semianalysisai/cc-traces-weka-062126",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_256k",
            "semianalysisai/cc-traces-weka-062126-256k",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060226",
            "semianalysisai/cc-traces-weka-with-subagents-060226",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060226_256k",
            "semianalysisai/cc-traces-weka-with-subagents-060226-256k",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060526",
            "semianalysisai/cc-traces-weka-with-subagents-060526",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060526_256k",
            "semianalysisai/cc-traces-weka-with-subagents-060526-256k",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060826",
            "semianalysisai/cc-traces-weka-with-subagents-060826",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060826_256k",
            "semianalysisai/cc-traces-weka-with-subagents-060826-256k",
        ),
        (
            "semianalysis_cc_traces_weka_061326",
            "semianalysisai/cc-traces-weka-061326",
        ),
        (
            "semianalysis_cc_traces_weka_061326_256k",
            "semianalysisai/cc-traces-weka-061326-256k",
        ),
        (
            "semianalysis_cc_traces_weka_061526",
            "semianalysisai/cc-traces-weka-061526",
        ),
        (
            "semianalysis_cc_traces_weka_061526_256k",
            "semianalysisai/cc-traces-weka-061526-256k",
        ),
        (
            "semianalysis_cc_traces_weka_062126",
            "semianalysisai/cc-traces-weka-062126",
        ),
        (
            "semianalysis_cc_traces_weka_062126_256k",
            "semianalysisai/cc-traces-weka-062126-256k",
        ),
    ];

    /// One pinned native-only catalog row: `(key, format, dataset, subset,
    /// split, options)`.
    type PinnedEntry = (
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static [(&'static str, &'static str)],
    );

    /// Native-only catalog entries: keys the pinned oracle registry does not
    /// carry at all (its `public_dataset_loader` block has no entry for them),
    /// so no `oracle:` projection exists to pin their coordinates. Their
    /// current meaning is pinned here instead.
    ///
    /// The manifest's native projection is freshness-checked, not
    /// content-checked: a semantic edit to one of these entries (wrong prompt
    /// column, split, subset or dataset) regenerates cleanly and passes
    /// `public_dataset_catalogs.py --check`. Without this table nothing
    /// in the repository would notice.
    ///
    /// Each row is `(key, format, dataset, subset, split, options)`; the
    /// option set is compared exactly, so an added option also fails.
    const NATIVE_ONLY_PINNED_ENTRIES: &[PinnedEntry] = &[
        (
            "alpaca",
            "hf_instruction_response",
            "tatsu-lab/alpaca",
            "default",
            "train",
            &[("prompt_column", "instruction")],
        ),
        (
            "alpaca_cleaned",
            "hf_instruction_response",
            "yahma/alpaca-cleaned",
            "default",
            "train",
            &[("prompt_column", "instruction")],
        ),
        (
            "dolly",
            "hf_instruction_response",
            "databricks/databricks-dolly-15k",
            "default",
            "train",
            &[("prompt_column", "instruction")],
        ),
        (
            "mmlu",
            "hf_instruction_response",
            "cais/mmlu",
            "all",
            "test",
            &[("prompt_column", "question")],
        ),
        (
            "sharegpt_vicuna",
            "sharegpt",
            "Aeala/ShareGPT_Vicuna_unfiltered",
            "default",
            "train",
            &[],
        ),
        (
            "ultrachat",
            "hf_conversation",
            "HuggingFaceH4/ultrachat_200k",
            "default",
            "train_sft",
            &[
                ("conversation_column", "messages"),
                ("message_content_key", "content"),
            ],
        ),
    ];

    #[test]
    fn every_oracle_key_resolves() {
        for key in ORACLE_PINNED_KEYS {
            assert!(
                lookup(key).is_some(),
                "oracle key {key:?} missing from the native catalog"
            );
        }
    }

    #[test]
    fn dashed_and_capitalized_aliases_resolve_like_the_oracle() {
        // Oracle `_normalize_name`:
        // lowercase, dashes to underscores, applied to `--public-dataset`
        // values at enum parse time (`_missing_`).
        assert!(lookup("ShareGPT").is_some());
        assert!(lookup("speed-bench-qa").is_some());
        assert!(lookup("SEMIANALYSIS-CC-TRACES-WEKA-062126").is_some());
        for key in ORACLE_PINNED_KEYS {
            let alias = key.to_uppercase().replace('_', "-");
            assert_eq!(
                lookup(&alias).map(|meta| &meta.format),
                lookup(key).map(|meta| &meta.format),
                "alias {alias:?} must resolve like oracle key {key:?}"
            );
        }
    }

    #[test]
    fn weka_family_sources_match_the_oracle() {
        for (key, repo) in ORACLE_WEKA_REPOS {
            let meta = lookup(key)
                .unwrap_or_else(|| panic!("oracle key {key:?} missing from the native catalog"));
            assert_eq!(meta.format, "weka_trace", "{key}");
            assert_eq!(
                meta.source["type"],
                serde_json::json!("hugging_face"),
                "{key}"
            );
            assert_eq!(meta.source["dataset"], serde_json::json!(repo), "{key}");
            assert_eq!(meta.source["split"], serde_json::json!("train"), "{key}");
        }
    }

    /// Weka-trace keys that pin a repository commit: `(key, revision)`.
    ///
    /// The pin is the whole behavioural effect of the catalog change — a
    /// configured revision selects the repository-artifact acquisition route
    /// for every `AIPERF_DATASET_HF_ROUTE` value (`LoadConfig::
    /// resolve_hf_acquisition_route` in `aiperf_workloads::dataset`). Nothing
    /// else asserts it: [`weka_family_sources_match_the_oracle`] compares only
    /// `type`/`dataset`/`split`, and manifest regeneration accepts any string
    /// as a `hugging_face` revision, so a dropped, stale or transposed SHA
    /// regenerates cleanly and passes `public_dataset_catalogs.py
    /// --check`. The revisions are the repositories' `main` commits at pin
    /// time, each dated the same day as the corpus date in the key name.
    const WEKA_PINNED_REVISIONS: &[(&str, &str)] = &[
        (
            "semianalysis_cc_traces_weka_061326",
            "c66d8fdaf812342a1464820f22f53ccdfcfaff3a",
        ),
        (
            "semianalysis_cc_traces_weka_061326_256k",
            "55d6dfbd99ecbaaf71764b6c7ec269b80701ad68",
        ),
        (
            "semianalysis_cc_traces_weka_061526",
            "42610fc7e9449cde53d41a7aaf43660ae7856214",
        ),
        (
            "semianalysis_cc_traces_weka_061526_256k",
            "2c84cfa56b544a518011ff79dfce05c32ccce4f4",
        ),
        (
            "semianalysis_cc_traces_weka_062126",
            "23f152f6f0f9399a85901b89a6458def0ef16729",
        ),
        (
            "semianalysis_cc_traces_weka_062126_256k",
            "8fecd2fc56694469f758f0afbbb6335ad3043740",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060226",
            "db01a66be4404dc039bd18e9128c67b1d32d9722",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060226_256k",
            "2cb1a1ae14ee59ff4a4997e496f6a358b6d953b4",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060526",
            "8a5df339ba3c31a48dd79a2f5ceb81e08679266b",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060526_256k",
            "02b4f7853bd734a736a18a5c6471d779850b2328",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060826",
            "6015f0e9321017b964e6dab6adce84aa1b792922",
        ),
        (
            "semianalysis_cc_traces_weka_with_subagents_060826_256k",
            "74105717d89542231d66e2495872b49c5176b339",
        ),
        (
            "weka_cc_traces_062126",
            "23f152f6f0f9399a85901b89a6458def0ef16729",
        ),
    ];

    /// Weka-trace keys that deliberately float on the Hugging Face default
    /// branch.
    ///
    /// These are the rolling aliases: their contract is "the current default
    /// corpus", so pinning one would freeze what its name promises to track.
    /// The guard lists them explicitly so a pin added or dropped here is a
    /// visible decision rather than a silent regeneration diff.
    const WEKA_ROLLING_KEYS: &[&str] = &[
        "semianalysis_cc_traces_weka",
        "semianalysis_cc_traces_weka_no_subagents",
        "semianalysis_cc_traces_weka_with_subagents",
        "semianalysis_cc_traces_weka_with_subagents_256k",
    ];

    /// Drift guard: every `weka_trace` entry is either pinned to exactly the
    /// declared revision or declared rolling with no revision at all, and no
    /// key is classified twice or left unclassified.
    ///
    /// Without this, the acquisition route for the 13 pinned keys is keyed on
    /// strings no gate reads: a dropped revision silently returns the key to
    /// the Dataset Viewer, and a transposed SHA silently moves it to another
    /// commit, both with a green `public_dataset_catalogs.py --check`.
    #[test]
    fn weka_family_pinned_revisions_match_the_manifest() {
        for (key, revision) in WEKA_PINNED_REVISIONS {
            let meta = lookup(key).unwrap_or_else(|| {
                panic!("pinned weka key {key:?} is missing from the native catalog")
            });
            assert_eq!(meta.format, "weka_trace", "{key}: format drifted");
            assert_eq!(
                meta.source["revision"],
                serde_json::json!(revision),
                "{key} must pin its corpus revision"
            );
        }
        for key in WEKA_ROLLING_KEYS {
            let meta = lookup(key).unwrap_or_else(|| {
                panic!("rolling weka key {key:?} is missing from the native catalog")
            });
            assert_eq!(meta.format, "weka_trace", "{key}: format drifted");
            assert!(
                meta.source.get("revision").is_none(),
                "{key} is a rolling alias and must not pin a revision"
            );
        }

        let mut classified: Vec<&str> = WEKA_PINNED_REVISIONS
            .iter()
            .map(|(key, _)| *key)
            .chain(WEKA_ROLLING_KEYS.iter().copied())
            .collect();
        classified.sort_unstable();
        let mut deduped = classified.clone();
        deduped.dedup();
        assert_eq!(
            deduped.len(),
            classified.len(),
            "a weka_trace key is classified as both pinned and rolling"
        );

        let mut catalogued: Vec<&str> = catalog_entries()
            .filter(|(_, meta)| meta.format == "weka_trace")
            .map(|(name, _)| name)
            .collect();
        catalogued.sort_unstable();
        assert_eq!(
            deduped, catalogued,
            "the weka_trace pinned/rolling classification drifted from the catalog"
        );
    }

    #[test]
    fn native_only_entries_are_pinned() {
        for (key, format, dataset, subset, split, options) in NATIVE_ONLY_PINNED_ENTRIES {
            let meta = lookup(key).unwrap_or_else(|| {
                panic!("native-only key {key:?} is missing from the native catalog")
            });
            assert_eq!(meta.format, *format, "{key}: format drifted");
            assert_eq!(
                meta.source["type"],
                serde_json::json!("hugging_face"),
                "{key}: source type drifted"
            );
            assert_eq!(
                meta.source["dataset"],
                serde_json::json!(dataset),
                "{key}: dataset drifted"
            );
            assert_eq!(
                meta.source["subset"],
                serde_json::json!(subset),
                "{key}: subset drifted"
            );
            assert_eq!(
                meta.source["split"],
                serde_json::json!(split),
                "{key}: split drifted"
            );
            assert_eq!(
                meta.options.len(),
                options.len(),
                "{key}: option set drifted (expected {options:?}, got {:?})",
                meta.options
            );
            for (name, expected) in *options {
                assert_eq!(
                    meta.options.get(*name).and_then(|value| value.as_str()),
                    Some(*expected),
                    "{key}: option {name:?} drifted"
                );
            }
            // Alias resolution is part of the entry's contract too: the
            // oracle normalizes case and dashes before lookup.
            let alias = key.to_uppercase().replace('_', "-");
            assert_eq!(
                lookup(&alias).map(|resolved| resolved.format.as_str()),
                Some(*format),
                "{key}: alias {alias:?} must resolve like the canonical key"
            );
        }
    }

    #[test]
    fn unknown_names_still_miss() {
        assert!(lookup("not-a-dataset").is_none());
        assert!(lookup("").is_none());
        assert!(lookup("sharegpt2").is_none());
        // `weka_hf` is the one oracle key with no catalog entry on either
        // engine: it has no dataset coordinates in the oracle registry
        // (plugins.yaml) and resolves only through the
        // `--hf-weka-dataset` pairing special case in the `aiperf` binary's profile module.
        assert!(lookup("weka_hf").is_none());
    }
}
