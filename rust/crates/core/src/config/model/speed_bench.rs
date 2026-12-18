// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPEED-Bench selector tables shared by the catalog, the CLI, and the native
//! resolver.
//!
//! `nvidia/SPEED-Bench` publishes placeholder text in place of prompts whose
//! source datasets do not permit redistribution; AIPerf resolves the pinned
//! configs natively (see `aiperf_workloads::dataset::public_formats`). This module is the
//! single source of truth for the `--public-dataset` selector names, the
//! retired `--custom-dataset-type` spellings, the pinned coordinates, and the
//! per-config category vocabulary. The drift tests below pin the embedded
//! catalog against these tables so the two cannot diverge silently.

/// Hugging Face repository holding the published SPEED-Bench configs.
pub const SPEED_BENCH_DATASET: &str = "nvidia/SPEED-Bench";

/// Pinned revision of the published configs.
///
/// Resolution is defined against this exact commit: the resolver's manifests
/// and prompt construction are validated byte-for-byte at this pin, so moving
/// it is a product change that requires regenerating and re-validating those
/// manifests.
pub const SPEED_BENCH_REVISION: &str = "fa4e669bee2a4393c56aa8ed05a7c667897f9590";

/// SPEED-Bench config names (HF subsets), in published order.
pub const SPEED_BENCH_CONFIGS: &[&str] = &[
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
    "throughput_100k",
];

/// Semantic categories carried by rows of the `qualitative` config.
pub const QUALITATIVE_CATEGORIES: &[&str] = &[
    "coding",
    "humanities",
    "math",
    "multilingual",
    "qa",
    "rag",
    "reasoning",
    "roleplay",
    "stem",
    "summarization",
    "writing",
];

/// Throughput config suffixes by nominal input length.
pub const THROUGHPUT_SPLITS: &[&str] = &["1k", "2k", "8k", "16k", "32k", "100k"];

/// Entropy tiers carried by rows of every throughput config.
pub const THROUGHPUT_TIERS: &[&str] = &["low_entropy", "mixed", "high_entropy"];

/// Derive the `--public-dataset` selector for one config and optional category
/// filter, or `None` when the combination is not registered.
#[cfg(any(test, feature = "test-util"))]
pub fn selector_for(config: &str, category: Option<&str>) -> Option<String> {
    let name = if config == "qualitative" {
        match category {
            None => "speed_bench_qualitative".to_string(),
            Some(category) if QUALITATIVE_CATEGORIES.contains(&category) => {
                format!("speed_bench_{category}")
            }
            Some(_) => return None,
        }
    } else {
        let split = config.strip_prefix("throughput_")?;
        if !THROUGHPUT_SPLITS.contains(&split) {
            return None;
        }
        match category {
            None => format!("speed_bench_throughput_{split}"),
            Some(tier) if THROUGHPUT_TIERS.contains(&tier) => {
                format!("speed_bench_throughput_{split}_{tier}")
            }
            Some(_) => return None,
        }
    };
    Some(name)
}

/// Every registered `--public-dataset` selector backed by SPEED-Bench: the
/// qualitative aggregate and its per-category entries, then per throughput
/// split its aggregate followed by its per-tier entries.
pub const PUBLIC_DATASET_NAMES: &[&str] = &[
    "speed_bench_qualitative",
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
    "speed_bench_writing",
    "speed_bench_throughput_1k",
    "speed_bench_throughput_1k_low_entropy",
    "speed_bench_throughput_1k_mixed",
    "speed_bench_throughput_1k_high_entropy",
    "speed_bench_throughput_2k",
    "speed_bench_throughput_2k_low_entropy",
    "speed_bench_throughput_2k_mixed",
    "speed_bench_throughput_2k_high_entropy",
    "speed_bench_throughput_8k",
    "speed_bench_throughput_8k_low_entropy",
    "speed_bench_throughput_8k_mixed",
    "speed_bench_throughput_8k_high_entropy",
    "speed_bench_throughput_16k",
    "speed_bench_throughput_16k_low_entropy",
    "speed_bench_throughput_16k_mixed",
    "speed_bench_throughput_16k_high_entropy",
    "speed_bench_throughput_32k",
    "speed_bench_throughput_32k_low_entropy",
    "speed_bench_throughput_32k_mixed",
    "speed_bench_throughput_32k_high_entropy",
    "speed_bench_throughput_100k",
    "speed_bench_throughput_100k_low_entropy",
    "speed_bench_throughput_100k_mixed",
    "speed_bench_throughput_100k_high_entropy",
];

/// Custom-format spellings retired when the SPEED-Bench subsets moved to
/// `--public-dataset`.
///
/// The category and 1K-32K entropy-tier selectors were documented custom
/// formats; each rejects with migration advice rather than an unknown-format
/// error.
pub const MOVED_CUSTOM_FORMAT_NAMES: &[&str] = &[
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
    "speed_bench_writing",
    "speed_bench_throughput_1k_low_entropy",
    "speed_bench_throughput_1k_mixed",
    "speed_bench_throughput_1k_high_entropy",
    "speed_bench_throughput_2k_low_entropy",
    "speed_bench_throughput_2k_mixed",
    "speed_bench_throughput_2k_high_entropy",
    "speed_bench_throughput_8k_low_entropy",
    "speed_bench_throughput_8k_mixed",
    "speed_bench_throughput_8k_high_entropy",
    "speed_bench_throughput_16k_low_entropy",
    "speed_bench_throughput_16k_mixed",
    "speed_bench_throughput_16k_high_entropy",
    "speed_bench_throughput_32k_low_entropy",
    "speed_bench_throughput_32k_mixed",
    "speed_bench_throughput_32k_high_entropy",
];

/// Migration advice for a retired custom-format spelling, or `None` when the
/// name is not one of the retired selectors.
///
/// The `--custom-dataset-type` flag and the YAML `format:` key are two
/// spellings of the same choice and must migrate identically, so both
/// rejection sites share this message.
pub fn moved_custom_format_message(name: &str) -> Option<String> {
    MOVED_CUSTOM_FORMAT_NAMES.contains(&name).then(|| {
        format!(
            "'{name}' is a public-dataset selector, not a custom dataset format \
             (--custom-dataset-type / YAML 'format:'). Select SPEED-Bench subsets with \
             --public-dataset, and AIPerf \
             resolves the dataset for you, so --input-file is not needed:\n    aiperf profile \
             --public-dataset {name} ...\nSee docs/tutorials/speed-bench.md."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::super::public_catalog::catalog_entries;
    use super::*;

    #[test]
    fn tables_cover_every_split_and_tier_combination() {
        assert_eq!(QUALITATIVE_CATEGORIES.len(), 11);
        assert_eq!(SPEED_BENCH_CONFIGS.len(), 1 + THROUGHPUT_SPLITS.len());
        assert_eq!(
            PUBLIC_DATASET_NAMES.len(),
            1 + QUALITATIVE_CATEGORIES.len()
                + THROUGHPUT_SPLITS.len()
                + THROUGHPUT_SPLITS.len() * THROUGHPUT_TIERS.len()
        );
        // The 100K split has no moved custom-format tier selectors.
        assert_eq!(
            MOVED_CUSTOM_FORMAT_NAMES.len(),
            QUALITATIVE_CATEGORIES.len() + (THROUGHPUT_SPLITS.len() - 1) * THROUGHPUT_TIERS.len()
        );
    }

    #[test]
    fn moved_names_are_a_subset_of_public_dataset_names() {
        for name in MOVED_CUSTOM_FORMAT_NAMES {
            assert!(PUBLIC_DATASET_NAMES.contains(name), "{name}");
        }
    }

    #[test]
    fn moved_custom_format_message_points_at_public_dataset() {
        let message = moved_custom_format_message("speed_bench_math").expect("moved name");
        assert!(message.contains(
            "'speed_bench_math' is a public-dataset selector, not a custom dataset format"
        ));
        assert!(message.contains("--custom-dataset-type / YAML 'format:'"));
        assert!(message.contains("aiperf profile --public-dataset speed_bench_math ..."));
        assert!(message.contains("docs/tutorials/speed-bench.md"));
        assert!(moved_custom_format_message("speed_bench_qualitative").is_none());
        assert!(moved_custom_format_message("speed_bench_throughput_1k").is_none());
        assert!(moved_custom_format_message("speed_bench_throughput_100k_mixed").is_none());
        assert!(moved_custom_format_message("single_turn").is_none());
    }

    #[test]
    fn selector_for_derives_exactly_the_registered_names() {
        let mut derived = Vec::new();
        derived.push(selector_for("qualitative", None).expect("qualitative aggregate"));
        for category in QUALITATIVE_CATEGORIES {
            derived.push(selector_for("qualitative", Some(category)).expect("category selector"));
        }
        for split in THROUGHPUT_SPLITS {
            let config = format!("throughput_{split}");
            derived.push(selector_for(&config, None).expect("throughput aggregate"));
            for tier in THROUGHPUT_TIERS {
                derived.push(selector_for(&config, Some(tier)).expect("tier selector"));
            }
        }
        assert_eq!(derived, PUBLIC_DATASET_NAMES);
        assert!(selector_for("qualitative", Some("low_entropy")).is_none());
        assert!(selector_for("throughput_1k", Some("coding")).is_none());
        assert!(selector_for("throughput_3k", None).is_none());
        assert!(selector_for("narrative", None).is_none());
    }

    /// Drift guard: the embedded catalog must carry exactly these selectors,
    /// each pinned to the resolver's revision and pointing at the subset and
    /// category filter its name derives from.
    #[test]
    fn catalog_carries_every_speed_bench_selector_pinned() {
        let mut seen = Vec::new();
        for (name, meta) in catalog_entries() {
            if meta.format != "speed_bench" {
                continue;
            }
            seen.push(name);
            assert_eq!(
                meta.source["dataset"],
                serde_json::json!(SPEED_BENCH_DATASET),
                "{name} dataset"
            );
            assert_eq!(
                meta.source["type"],
                serde_json::json!("hugging_face"),
                "{name} source type"
            );
            assert_eq!(
                meta.source["split"],
                serde_json::json!("test"),
                "{name} split"
            );
            assert_eq!(
                meta.source["revision"],
                serde_json::json!(SPEED_BENCH_REVISION),
                "{name} must pin the resolver-validated revision"
            );
            let subset = meta.source["subset"].as_str().expect("subset string");
            assert!(SPEED_BENCH_CONFIGS.contains(&subset), "{name} subset");
            let category = meta.options.get("category").and_then(|c| c.as_str());
            assert_eq!(
                Some(name),
                selector_for(subset, category).as_deref(),
                "{name} must derive from its subset {subset:?} and category {category:?}"
            );
        }
        seen.sort_unstable();
        let mut want = PUBLIC_DATASET_NAMES.to_vec();
        want.sort_unstable();
        assert_eq!(seen, want, "catalog SPEED-Bench selectors drifted");
    }
}
