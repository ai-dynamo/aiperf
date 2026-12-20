// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical, immutable source coordinates for native accuracy benchmarks.
//!
//! Every entry mirrors the Python worker registration. File layouts are
//! source-revision artifacts, not datasets-server conversion paths.

use std::path::PathBuf;

use crate::accuracy::AccuracyError;
use crate::accuracy::benchmarks::DatasetSplit;
use serde_json::Value;

/// Direct file representation supported by the native source reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceFormat {
    /// Apache Parquet rows.
    Parquet,
    /// One JSON object per line.
    Jsonl,
    /// Headered CSV rows.
    Csv,
}

impl SourceFormat {
    /// Stable manifest name for this source representation.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Parquet => "parquet",
            Self::Jsonl => "jsonl",
            Self::Csv => "csv",
        }
    }
}

/// A direct source artifact contributing one native dataset split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SourceFile {
    /// Native split populated from this artifact.
    pub split: DatasetSplit,
    /// Path below the repository at the pinned revision.
    pub path: &'static str,
    /// Encoding used for this artifact.
    pub format: SourceFormat,
}

/// File selection that is intrinsic to a canonical source layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceFiles {
    /// Explicit, ordered source artifacts.
    Explicit(&'static [SourceFile]),
    /// One `dev` and one `test` Parquet artifact for every MMLU subject.
    MmluSubjects,
    /// One test Parquet artifact for every BigBench Hard task.
    BigBenchTasks,
    /// Release-selected ordered JSONL artifacts defined by the pinned LCB script.
    LiveCodeBenchRelease,
}

/// Row decoration that restores the information carried by a Hub config name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowDecoration {
    /// Source rows already carry every field consumed by the benchmark loader.
    None,
    /// Add each MMLU subject as `_subject`.
    MmluSubject,
    /// Add each BBH task as `_task` and its embedded prompt assets.
    BigBenchTask,
}

/// Immutable upstream source contract for one canonical native benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SourceSpec {
    /// Canonical native benchmark name.
    pub canonical_benchmark: &'static str,
    /// Python worker's Hugging Face dataset repository.
    pub repository: &'static str,
    /// Python worker's immutable dataset commit.
    pub revision: &'static str,
    /// Fixed Python worker subset/configuration, if one exists.
    pub subset: Option<&'static str>,
    /// Splits reported by the Python worker registration.
    pub evaluation_splits: &'static [&'static str],
    /// Source files selected at the pinned commit.
    pub files: SourceFiles,
    /// Configuration-derived fields to restore after decoding.
    pub decoration: RowDecoration,
}

/// One concrete artifact fetched from a source specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedSourceFile {
    /// Native split populated from this artifact.
    pub split: DatasetSplit,
    /// Path below the repository at the pinned revision.
    pub path: String,
    /// Direct representation decoded from this artifact.
    pub format: SourceFormat,
    /// MMLU subject or BBH task carried by the original Hub configuration.
    pub config: Option<String>,
}

const fn parquet(split: DatasetSplit, path: &'static str) -> SourceFile {
    SourceFile {
        split,
        path,
        format: SourceFormat::Parquet,
    }
}

const fn jsonl(split: DatasetSplit, path: &'static str) -> SourceFile {
    SourceFile {
        split,
        path,
        format: SourceFormat::Jsonl,
    }
}

const fn csv(split: DatasetSplit, path: &'static str) -> SourceFile {
    SourceFile {
        split,
        path,
        format: SourceFormat::Csv,
    }
}

const MMLU_PRO_FILES: &[SourceFile] = &[
    parquet(
        DatasetSplit::Validation,
        "data/validation-00000-of-00001.parquet",
    ),
    parquet(DatasetSplit::Test, "data/test-00000-of-00001.parquet"),
];
const AIME_FILES: &[SourceFile] = &[parquet(DatasetSplit::Train, "aime_2024_problems.parquet")];
const HELLASWAG_FILES: &[SourceFile] = &[
    parquet(DatasetSplit::Train, "data/train-00000-of-00001.parquet"),
    parquet(
        DatasetSplit::Validation,
        "data/validation-00000-of-00001.parquet",
    ),
];
const AIME24_FILES: &[SourceFile] = &[parquet(
    DatasetSplit::Train,
    "data/train-00000-of-00001.parquet",
)];
const AIME25_FILES: &[SourceFile] = &[parquet(
    DatasetSplit::Train,
    "data/train-00000-of-00001-243207c6c994e1bd.parquet",
)];
const MATH_500_FILES: &[SourceFile] = &[jsonl(DatasetSplit::Test, "test.jsonl")];
const GSM8K_FILES: &[SourceFile] = &[parquet(
    DatasetSplit::Test,
    "main/test-00000-of-00001.parquet",
)];
const GPQA_DIAMOND_FILES: &[SourceFile] = &[csv(DatasetSplit::Train, "gpqa_diamond.csv")];

const SPECS: &[SourceSpec] = &[
    SourceSpec {
        canonical_benchmark: "mmlu",
        repository: "lighteval/mmlu",
        revision: "31d46ab06e6934bb0d95f6918668716d1db6f921",
        subset: None,
        evaluation_splits: &["dev", "test"],
        files: SourceFiles::MmluSubjects,
        decoration: RowDecoration::MmluSubject,
    },
    SourceSpec {
        canonical_benchmark: "mmlu-pro",
        repository: "TIGER-Lab/MMLU-Pro",
        revision: "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        subset: None,
        evaluation_splits: &["validation", "test"],
        files: SourceFiles::Explicit(MMLU_PRO_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "aime",
        repository: "Maxwell-Jia/AIME_2024",
        revision: "8d88b2876a82a080e2f172cc9b25d0d9d2cb4792",
        subset: None,
        evaluation_splits: &["train"],
        files: SourceFiles::Explicit(AIME_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "hellaswag",
        repository: "Rowan/hellaswag",
        revision: "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        subset: None,
        evaluation_splits: &["train", "validation"],
        files: SourceFiles::Explicit(HELLASWAG_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "bigbench",
        repository: "lukaemon/bbh",
        revision: "982bb89fd79532a8ac676a61fc42eb1aeec63f99",
        subset: None,
        evaluation_splits: &["test"],
        files: SourceFiles::BigBenchTasks,
        decoration: RowDecoration::BigBenchTask,
    },
    SourceSpec {
        canonical_benchmark: "aime24",
        repository: "HuggingFaceH4/aime_2024",
        revision: "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        subset: None,
        evaluation_splits: &["train"],
        files: SourceFiles::Explicit(AIME24_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "aime25",
        repository: "yentinglin/aime_2025",
        revision: "6f71d77b0b89b9dabe07ab466c51df33f514df7f",
        subset: None,
        evaluation_splits: &["train"],
        files: SourceFiles::Explicit(AIME25_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "math-500",
        repository: "HuggingFaceH4/MATH-500",
        revision: "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        subset: None,
        evaluation_splits: &["test"],
        files: SourceFiles::Explicit(MATH_500_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "gsm8k",
        repository: "openai/gsm8k",
        revision: "740312add88f781978c0658806c59bc2815b9866",
        subset: Some("main"),
        evaluation_splits: &["test"],
        files: SourceFiles::Explicit(GSM8K_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "gpqa-diamond",
        repository: "Idavidrein/gpqa",
        revision: "633f5ee89ab8ad4522a9f850766b73f62147ffdd",
        subset: Some("gpqa_diamond"),
        evaluation_splits: &["train"],
        files: SourceFiles::Explicit(GPQA_DIAMOND_FILES),
        decoration: RowDecoration::None,
    },
    SourceSpec {
        canonical_benchmark: "lcb-codegeneration",
        repository: "livecodebench/code_generation_lite",
        revision: "0fe84c3912ea0c4d4a78037083943e8f0c4dd505",
        subset: None,
        evaluation_splits: &["test"],
        files: SourceFiles::LiveCodeBenchRelease,
        decoration: RowDecoration::None,
    },
];

/// Expand the source layout for one run without consulting mutable Hub metadata.
pub(crate) fn source_files(spec: &SourceSpec) -> Result<Vec<ResolvedSourceFile>, AccuracyError> {
    let explicit = |files: &'static [SourceFile]| {
        files
            .iter()
            .map(|file| ResolvedSourceFile {
                split: file.split,
                path: file.path.to_string(),
                format: file.format,
                config: None,
            })
            .collect()
    };
    match spec.files {
        SourceFiles::Explicit(files) => Ok(explicit(files)),
        SourceFiles::MmluSubjects => {
            let mut files =
                Vec::with_capacity(crate::accuracy::benchmarks::MMLU_SUBJECTS.len() * 2);
            for (split, name) in [(DatasetSplit::Dev, "dev"), (DatasetSplit::Test, "test")] {
                for subject in crate::accuracy::benchmarks::MMLU_SUBJECTS {
                    files.push(ResolvedSourceFile {
                        split,
                        path: format!("{subject}/{name}-00000-of-00001.parquet"),
                        format: SourceFormat::Parquet,
                        config: Some((*subject).to_string()),
                    });
                }
            }
            Ok(files)
        }
        SourceFiles::BigBenchTasks => Ok(crate::accuracy::benchmarks::BBH_TASKS
            .iter()
            .map(|task| ResolvedSourceFile {
                split: DatasetSplit::Test,
                path: format!("{task}/test-00000-of-00001.parquet"),
                format: SourceFormat::Parquet,
                config: Some((*task).to_string()),
            })
            .collect()),
        SourceFiles::LiveCodeBenchRelease => {
            let release = lcb_release_tag_from_environment();
            let Some(paths) = lcb_release_paths(&release) else {
                return invalid_lcb_release(spec, &release);
            };
            Ok(paths
                .into_iter()
                .map(|path| ResolvedSourceFile {
                    split: DatasetSplit::Test,
                    path,
                    format: SourceFormat::Jsonl,
                    config: None,
                })
                .collect())
        }
    }
}

/// Name of the environment variable overriding the LiveCodeBench release tag.
///
/// @env type: string
/// @env default: const
/// @env description: LiveCodeBench release tag selecting which `lcb_release_paths` file set is resolved. Unset or non-Unicode falls back to `v4_v5`.
const ACCURACY_LCB_RELEASE_TAG_ENV: &str = "AIPERF_ACCURACY_LCB_RELEASE_TAG";
const DEFAULT_ACCURACY_LCB_RELEASE_TAG: &str = "v4_v5";

/// Reads [`ACCURACY_LCB_RELEASE_TAG_ENV`] without caching, so unit tests can
/// exercise it directly.
fn lcb_release_tag_from_environment() -> String {
    aiperf_core::env::read_raw(ACCURACY_LCB_RELEASE_TAG_ENV)
        .ok()
        .flatten()
        .unwrap_or_else(|| DEFAULT_ACCURACY_LCB_RELEASE_TAG.to_string())
}

fn lcb_release_paths(release: &str) -> Option<Vec<String>> {
    let indices: Vec<u8> = if release == "release_latest" {
        (1..=6).collect()
    } else if let Some(last) = release.strip_prefix("release_v") {
        let last = last.parse::<u8>().ok()?;
        (1..=6).contains(&last).then(|| (1..=last).collect())?
    } else {
        let interval = release.strip_prefix('v')?;
        let (start, end) = match interval.split_once("_v") {
            Some(pair) => pair,
            None => (interval, interval),
        };
        let (start, end) = (start.parse::<u8>().ok()?, end.parse::<u8>().ok()?);
        if !(1..=6).contains(&start)
            || !(1..=6).contains(&end)
            || end < start
            || end == start && interval.contains("_v")
        {
            return None;
        }
        (start..=end).collect()
    };
    Some(
        indices
            .into_iter()
            .map(|index| {
                if index == 1 {
                    "test.jsonl".to_string()
                } else {
                    format!("test{index}.jsonl")
                }
            })
            .collect(),
    )
}

/// Restore configuration-derived fields after decoding a direct source artifact.
pub(crate) fn decorate_rows(rows: &mut [Value], config: Option<&str>, decoration: RowDecoration) {
    let Some(config) = config else {
        return;
    };
    let (field, include_bbh_assets) = match decoration {
        RowDecoration::MmluSubject => ("_subject", false),
        RowDecoration::BigBenchTask => ("_task", true),
        RowDecoration::None => return,
    };
    let cot = include_bbh_assets
        .then(|| crate::accuracy::benchmarks::bbh_cot_prompt(config))
        .flatten();
    let shot = include_bbh_assets
        .then(|| crate::accuracy::benchmarks::bbh_shot_prompt(config))
        .flatten();
    for row in rows {
        let Some(object) = row.as_object_mut() else {
            continue;
        };
        object.insert(field.to_string(), Value::String(config.to_string()));
        if let Some(cot) = cot {
            object.insert("_cot_prompt".to_string(), Value::String(cot.to_string()));
        }
        if let Some(shot) = shot {
            object.insert("_shot_prompt".to_string(), Value::String(shot.to_string()));
        }
    }
}

fn invalid_lcb_release<T>(spec: &SourceSpec, release: &str) -> Result<T, AccuracyError> {
    Err(AccuracyError::ReadDataset {
        path: PathBuf::from(spec.repository),
        message: format!(
            "unsupported LiveCodeBench release {release:?} for {} at {}",
            spec.repository, spec.revision
        ),
    })
}

/// Resolve one canonical native benchmark's pinned source specification.
pub(crate) fn source_spec(canonical_benchmark: &str) -> Result<&'static SourceSpec, AccuracyError> {
    SPECS
        .iter()
        .find(|spec| spec.canonical_benchmark == canonical_benchmark)
        .ok_or_else(|| AccuracyError::ReadDataset {
            path: PathBuf::from(canonical_benchmark),
            message: format!("no pinned native source manifest entry for {canonical_benchmark:?}"),
        })
}

#[cfg(test)]
mod tests {
    use super::source_spec;

    #[test]
    fn source_specs_match_python_worker_registrations() {
        let aime24 = source_spec("aime24").unwrap();
        assert_eq!(aime24.repository, "HuggingFaceH4/aime_2024");
        assert_eq!(aime24.revision, "2fe88a2f1091d5048c0f36abc874fb997b3dd99a");
        assert_eq!(aime24.evaluation_splits, ["train"]);

        let hellaswag = source_spec("hellaswag").unwrap();
        assert_eq!(hellaswag.repository, "Rowan/hellaswag");
        assert_eq!(
            hellaswag.revision,
            "218ec52e09a7e7462a5400043bb9a69a41d06b76"
        );
        assert_eq!(hellaswag.evaluation_splits, ["train", "validation"]);
    }

    #[test]
    fn every_native_registry_benchmark_has_a_pinned_source_spec() {
        for name in [
            "mmlu-pro",
            "mmlu",
            "aime",
            "hellaswag",
            "bigbench",
            "aime24",
            "aime25",
            "math-500",
            "gsm8k",
            "gpqa-diamond",
            "lcb-codegeneration",
        ] {
            assert_eq!(source_spec(name).unwrap().revision.len(), 40, "{name}");
        }
    }
}

#[cfg(test)]
mod accuracy_lcb_release_tag_env_tests {
    use super::*;

    // The tag is read from the process environment at each call. Each case runs
    // in its own child, the mechanism the crate's conventions prescribe for
    // process-wide state, so no in-process mutex serializes them.

    #[test]
    fn unset_falls_back_to_v4_v5() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::unset_falls_back_to_v4_v5"),
            &[(ACCURACY_LCB_RELEASE_TAG_ENV, None)],
        ) {
            return;
        }
        assert_eq!(lcb_release_tag_from_environment(), "v4_v5");
    }

    #[test]
    fn set_value_overrides_the_release_tag() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(module_path!(), "::set_value_overrides_the_release_tag"),
            &[(ACCURACY_LCB_RELEASE_TAG_ENV, Some("v6"))],
        ) {
            return;
        }
        assert_eq!(lcb_release_tag_from_environment(), "v6");
    }
}
