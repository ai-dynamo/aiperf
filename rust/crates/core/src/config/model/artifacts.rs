// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed artifact output policy.
//!
//! `inputs_path` and `trace` are always present. Per-record paths are present
//! only when their formats are selected.

use std::collections::BTreeSet;
use std::path::Path;

use crate::model::report::profile_contract::ProfileArtifactContract;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// The built-in default export stem. The built-in per-file names apply only
/// while no stem is authored; an authored stem renames secondary artifacts to
/// `<stem><suffix>` even when it equals this value, matching the oracle
/// `ArtifactsConfig.prefix` computed paths.
///
/// `aiperf_results::export::genai_perf::DEFAULT_STEM` holds the same value for
/// the summary exporter; `aiperf-core` cannot depend on `aiperf-results`, so
/// the two constants are kept in sync manually.
pub const DEFAULT_EXPORT_STEM: &str = "profile_export";

/// A pre-rendered UTF-8 file for the runner to materialize.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserFile {
    pub path: String,
    pub format: String,
    pub content: String,
}

/// The typed native output policy.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifacts {
    pub trace: bool,
    pub inputs_path: String,
    /// Normalized export stem from `--profile-export-prefix` or Config-v2
    /// `artifacts.prefix`. Drives the summary, timeslice, GPU-telemetry, and
    /// server-metrics export filenames; absent → built-in per-file names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_stem: Option<String>,
    /// Invoke the supported `aiperf plot` utility after a successful profile.
    #[serde(default)]
    pub auto_plot: bool,
    /// Make an auto-plot failure determine the profile exit status.
    #[serde(default)]
    pub plot_required: bool,
    /// Explicitly selected profile artifact contract. Absent resolves to the native
    /// default and never serializes, so unselected runs keep their prior
    /// wire bytes; an explicitly authored `native` stays explicit in the
    /// serialized provenance; `agentx-1.0.12` selects the pinned AgentX
    /// 1.0.12 artifact shapes. Optional-but-non-null: an explicit `null` and
    /// unknown spellings are rejected, unlike the sibling optional paths.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "crate::model::report::profile_contract::deserialize_optional_profile_contract"
    )]
    pub profile_contract: Option<ProfileArtifactContract>,
    /// Per-record JSONL (present when `jsonl`/`raw` selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records_path: Option<String>,
    /// Per-record Parquet (present when `parquet` selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records_parquet_path: Option<String>,
    /// Per-record CSV (present when `csv` selected).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub records_csv_path: Option<String>,
    /// Per-request outputs JSON (present when enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outputs_path: Option<String>,
    /// Raw per-record JSONL (present when `raw` enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_path: Option<String>,
    /// Once-rendered user files (present when authored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_files: Option<Vec<UserFile>>,
    /// Base path for the `--dry-run` dataset-analysis artifact family, relative to
    /// the run directory. Present only when the dry-run analysis is requested; the
    /// runtime emits `dataset_analysis.{txt,json,csv,html}` beside it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_analysis_path: Option<String>,
    /// KV-cache block size (tokens) for the dry-run cache-reuse analysis. Absent →
    /// the runtime default (16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_analysis_block_size: Option<u32>,
    /// Explicit realized-LRU cache capacity (blocks) to add as a sweep point in the
    /// dry-run analysis. Absent → capacity sweep only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_analysis_cache_blocks: Option<u64>,
    /// Emit per-conversation breakdowns in the dry-run analysis.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dataset_analysis_per_conversation: bool,
    /// Recorded-agent tool timing output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_tool_time_path: Option<String>,
    /// Recorded-agent trace summary output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_trace_summary_path: Option<String>,
    /// Recorded-agent normalized replay metrics JSON output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_replay_metrics_path: Option<String>,
    /// Optional recorded-agent normalized replay metrics CSV output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_replay_metrics_csv_path: Option<String>,
    /// Recorded-agent failed-task output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_replay_failures_path: Option<String>,
    /// Recorded-agent replay provenance output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_replay_provenance_path: Option<String>,
    /// Recorded-agent replay backend metadata output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_replay_backend_metadata_path: Option<String>,
}

impl Artifacts {
    /// Derive a summary/timeslice stem from a records-only output policy.
    /// Exporters and rerun ownership share this literal `.jsonl` suffix rule;
    /// callers keep the built-in names for the built-in records stem.
    pub fn records_export_stem(&self) -> Option<&str> {
        let name = Path::new(self.records_path.as_deref()?)
            .file_name()?
            .to_str()?;
        let stem = name.strip_suffix(".jsonl").unwrap_or(name);
        (!stem.is_empty()).then_some(stem)
    }

    /// Name a secondary export artifact: `<stem><suffix>` under an authored
    /// stem, else the built-in `default_name`. The rename keys on whether
    /// the stem is set, never on its value — an explicit `profile_export`
    /// renames like any other stem, matching the oracle's
    /// `ArtifactsConfig._base()`.
    pub fn secondary_export_name(&self, default_name: &str, suffix: &str) -> String {
        match self.export_stem.as_deref() {
            Some(stem) => format!("{stem}{suffix}"),
            None => default_name.to_owned(),
        }
    }

    /// Records JSONL path for execution. Raw export implies the metric-records
    /// stream even when the authored records selection is false; leaving that
    /// selection untouched lets a later adaptive raw=0 restore summary-only
    /// output, while an explicit records selection survives unchanged.
    pub fn records_path_for_export(&self) -> Option<String> {
        self.records_path.clone().or_else(|| {
            self.raw_path
                .as_ref()
                .map(|_| self.secondary_export_name("profile_export.jsonl", ".jsonl"))
        })
    }

    /// Validate that every output stays beneath the run artifact directory.
    pub fn validate_outer(&self) -> Result<()> {
        if let Some(stem) = self.export_stem.as_deref() {
            // `:` is refused on every platform. On Windows `C:foo` is a drive
            // prefix and `PathBuf::push` replaces the artifact directory with
            // it (resolving against drive C's current directory); on Unix the
            // same rule keeps the accepted stem set identical across hosts.
            ensure!(
                !stem.is_empty()
                    && !stem.contains(['/', '\\', ':'])
                    && !stem.contains("..")
                    && !stem.chars().any(char::is_control),
                "artifacts.export_stem must be a bare filename stem"
            );
        }
        let records_path = self.records_path_for_export();
        let mut paths = BTreeSet::new();
        for (field, path) in [
            ("artifacts.records_path", records_path.as_deref()),
            (
                "artifacts.records_parquet_path",
                self.records_parquet_path.as_deref(),
            ),
            (
                "artifacts.records_csv_path",
                self.records_csv_path.as_deref(),
            ),
            ("artifacts.raw_path", self.raw_path.as_deref()),
            ("artifacts.outputs_path", self.outputs_path.as_deref()),
            ("artifacts.inputs_path", Some(self.inputs_path.as_str())),
            (
                "artifacts.graph_tool_time_path",
                self.graph_tool_time_path.as_deref(),
            ),
            (
                "artifacts.graph_trace_summary_path",
                self.graph_trace_summary_path.as_deref(),
            ),
            (
                "artifacts.graph_replay_metrics_path",
                self.graph_replay_metrics_path.as_deref(),
            ),
            (
                "artifacts.graph_replay_metrics_csv_path",
                self.graph_replay_metrics_csv_path.as_deref(),
            ),
            (
                "artifacts.graph_replay_failures_path",
                self.graph_replay_failures_path.as_deref(),
            ),
            (
                "artifacts.graph_replay_provenance_path",
                self.graph_replay_provenance_path.as_deref(),
            ),
            (
                "artifacts.graph_replay_backend_metadata_path",
                self.graph_replay_backend_metadata_path.as_deref(),
            ),
        ] {
            if let Some(path) = path {
                validate_relative_path(path, field)?;
                ensure!(
                    paths.insert(path),
                    "duplicate artifact output path {path:?}"
                );
            }
        }
        if let Some(path) = self.records_path.as_deref() {
            ensure!(
                !Path::new(path)
                    .components()
                    .next()
                    .is_some_and(|component| component.as_os_str() == "checkpoints"),
                "artifacts.records_path must not use the reserved checkpoints namespace"
            );
        }
        for (index, file) in self
            .user_files
            .as_deref()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            let field = format!("artifacts.user_files[{index}].path");
            validate_relative_path(&file.path, &field)?;
            ensure!(
                paths.insert(file.path.as_str()),
                "duplicate artifact output path {:?}",
                file.path
            );
        }
        Ok(())
    }
}

/// Name the authoritative native report artifact for a run whose `artifacts`
/// section may be absent.
///
/// A projection of the run's policy onto the owning rule
/// (`crate::model::report::export_config::report_name`), not a second owner of
/// it: the rule and its constants live only there, and this only selects the
/// stem and handles the absent section.
pub fn report_artifact_name(artifacts: Option<&Artifacts>) -> String {
    crate::model::report::export_config::report_name(
        artifacts.and_then(|artifacts| artifacts.export_stem.as_deref()),
    )
}

/// Resolve the authoritative report's full path under `artifact_dir`.
///
/// [`report_artifact_name`] derives the name from the authored export stem, and
/// the report is the run's committed authority, so the join is guarded by
/// [`crate::model::report::export_config::export_artifact_path`] rather than a
/// bare `Path::join`. A bare join is not enough: `PathBuf::push` replaces the
/// base when the appended path carries a Windows drive/volume prefix, so
/// `artifact_dir.join("C:foo_aiperf-v2.json")` would write outside the run
/// directory on a Windows execution host.
pub fn report_artifact_path(
    artifact_dir: &Path,
    artifacts: Option<&Artifacts>,
) -> Result<std::path::PathBuf> {
    crate::model::report::export_config::export_artifact_path(
        artifact_dir,
        &report_artifact_name(artifacts),
    )
}

fn validate_relative_path(path: &str, field: &str) -> Result<()> {
    let path = Path::new(path);
    ensure!(!path.as_os_str().is_empty(), "{field} cannot be empty");
    ensure!(!path.is_absolute(), "{field} must be relative");
    ensure!(
        path.components()
            .all(|component| matches!(component, std::path::Component::Normal(_))),
        "{field} must contain only normal relative path components"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn artifacts_with_stem(export_stem: Option<&str>) -> Artifacts {
        Artifacts {
            inputs_path: "inputs.json".to_owned(),
            export_stem: export_stem.map(str::to_owned),
            ..Artifacts::default()
        }
    }

    #[test]
    fn records_output_rejects_the_reserved_checkpoint_namespace() {
        for path in ["checkpoints", "checkpoints/records.jsonl"] {
            let artifacts = Artifacts {
                records_path: Some(path.to_owned()),
                ..artifacts_with_stem(None)
            };
            let error = artifacts
                .validate_outer()
                .expect_err("the live checkpoint namespace is reserved");
            assert!(
                error.to_string().contains("reserved checkpoints namespace"),
                "{error}"
            );
        }
    }

    #[test]
    fn records_export_stem_strips_only_the_literal_jsonl_suffix() {
        for (path, expected) in [
            (None, None),
            (Some("nested/myrun.jsonl"), Some("myrun")),
            (Some("nested/records.data"), Some("records.data")),
            (
                Some("nested/profile_export.jsonl"),
                Some(DEFAULT_EXPORT_STEM),
            ),
            (Some(".jsonl"), None),
        ] {
            let artifacts = Artifacts {
                records_path: path.map(str::to_owned),
                ..Artifacts::default()
            };
            assert_eq!(artifacts.records_export_stem(), expected, "{path:?}");
        }
    }

    #[test]
    fn unset_stem_uses_default_names() {
        let artifacts = artifacts_with_stem(None);
        assert_eq!(
            artifacts.secondary_export_name("server_metrics_export.jsonl", "_server_metrics.jsonl"),
            "server_metrics_export.jsonl"
        );
    }

    #[test]
    fn authored_stem_renames_secondary_artifacts() {
        // The oracle keys the rename on whether `prefix` is set, never on its
        // value — an explicit `profile_export` renames exactly like `foo`.
        for (stem, expected) in [
            ("foo", "foo_server_metrics.jsonl"),
            (DEFAULT_EXPORT_STEM, "profile_export_server_metrics.jsonl"),
        ] {
            let artifacts = artifacts_with_stem(Some(stem));
            assert_eq!(
                artifacts
                    .secondary_export_name("server_metrics_export.jsonl", "_server_metrics.jsonl"),
                expected
            );
        }
        let artifacts = artifacts_with_stem(Some("foo"));
        assert_eq!(
            artifacts.secondary_export_name("gpu_telemetry_export.jsonl", "_gpu_telemetry.jsonl"),
            "foo_gpu_telemetry.jsonl"
        );
    }

    #[test]
    fn validate_outer_rejects_raw_implied_records_collisions() {
        for (stem, raw_path) in [
            (None, "profile_export.jsonl"),
            (Some("bench"), "bench.jsonl"),
        ] {
            let mut artifacts = artifacts_with_stem(stem);
            artifacts.raw_path = Some(raw_path.to_owned());
            let error = artifacts
                .validate_outer()
                .expect_err("raw and its derived records path must not collide");
            assert!(
                error.to_string().contains("duplicate artifact output path"),
                "{error:#}"
            );
        }

        let mut artifacts = artifacts_with_stem(None);
        artifacts.raw_path = Some("raw.jsonl".to_owned());
        artifacts.outputs_path = Some("profile_export.jsonl".to_owned());
        let error = artifacts
            .validate_outer()
            .expect_err("another output must not collide with raw-implied records");
        assert!(
            error.to_string().contains("duplicate artifact output path"),
            "{error:#}"
        );
    }

    #[test]
    fn report_name_is_stem_relative_and_defaults_to_the_native_name() {
        use crate::model::report::export_config::DEFAULT_REPORT_NAME;
        // A run with no `artifacts` section still names the default report.
        assert_eq!(report_artifact_name(None), DEFAULT_REPORT_NAME);
        assert_eq!(
            report_artifact_name(Some(&artifacts_with_stem(None))),
            DEFAULT_REPORT_NAME
        );
        // The report joins the export family's `_`-suffixed group, so an
        // authored stem never yields a bare `<stem>.json` report.
        for (stem, expected) in [
            ("foo", "foo_aiperf-v2.json"),
            ("my bench", "my bench_aiperf-v2.json"),
            (DEFAULT_EXPORT_STEM, "profile_export_aiperf-v2.json"),
        ] {
            let artifacts = artifacts_with_stem(Some(stem));
            assert_eq!(report_artifact_name(Some(&artifacts)), expected);
        }
    }

    #[test]
    fn validate_outer_rejects_hostile_stems() {
        for stem in [
            "", "a/b", "a\\b", "..", "a..b", "a\u{7f}b", "a\nb", "C:foo", "C:", "c:bench",
            "C:\\foo", "foo:bar",
        ] {
            let artifacts = artifacts_with_stem(Some(stem));
            assert!(
                artifacts.validate_outer().is_err(),
                "stem {stem:?} must be rejected"
            );
        }
        for stem in ["foo", "foo-bar_2.0", DEFAULT_EXPORT_STEM] {
            let artifacts = artifacts_with_stem(Some(stem));
            artifacts
                .validate_outer()
                .unwrap_or_else(|error| panic!("stem {stem:?} must be accepted: {error}"));
        }
    }

    /// The CLI's empty `Path('')` stringifies to the stem `.`, which yields
    /// ordinary bare filenames such as `..jsonl`. It is not a parent-directory
    /// component and has no `..`, so the guard accepts exactly that stem while
    /// every `..`-bearing or separator-bearing neighbor stays rejected.
    #[test]
    fn validate_outer_accepts_the_bare_dot_stem_and_still_rejects_parent_like_stems() {
        artifacts_with_stem(Some("."))
            .validate_outer()
            .expect("the exact stem `.` is a bare filename stem");
        for stem in [
            "..", "...", "..a", "a..", "a..b", "./", "./a", ".\\a", "../a", ".:", ".\u{0}",
        ] {
            assert!(
                artifacts_with_stem(Some(stem)).validate_outer().is_err(),
                "stem {stem:?} must stay rejected"
            );
        }
    }

    /// Absence resolves to the native default without serializing the field,
    /// preserving the prior wire bytes; both explicit spellings round-trip.
    #[test]
    fn profile_contract_absence_and_explicit_spellings() {
        let decoded: Artifacts =
            serde_json::from_str(r#"{"trace":false,"inputs_path":"inputs.json"}"#)
                .expect("absent contract decodes");
        assert_eq!(decoded.profile_contract, None);
        let value = serde_json::to_value(&decoded).expect("serialize");
        assert!(
            value
                .as_object()
                .expect("object")
                .get("profile_contract")
                .is_none(),
            "absence must not gain an implicit default field: {value}"
        );

        let decoded: Artifacts = serde_json::from_str(
            r#"{"trace":false,"inputs_path":"inputs.json","profile_contract":"native"}"#,
        )
        .expect("explicit native decodes");
        assert_eq!(
            decoded.profile_contract,
            Some(ProfileArtifactContract::Native)
        );
        assert_eq!(
            serde_json::to_value(&decoded).expect("serialize")["profile_contract"],
            serde_json::json!("native"),
            "explicit native stays explicit in the serialized provenance"
        );

        let decoded: Artifacts = serde_json::from_str(
            r#"{"trace":false,"inputs_path":"inputs.json","profile_contract":"agentx-1.0.12"}"#,
        )
        .expect("selected contract decodes");
        assert_eq!(
            decoded.profile_contract,
            Some(ProfileArtifactContract::AgentX1_0_12)
        );
    }

    /// The contract field is optional-but-non-null: an explicit `null`,
    /// unknown spellings, and non-strings are rejected on the wire.
    #[test]
    fn profile_contract_rejects_null_and_unknown() {
        for member in [
            r#""profile_contract":null"#,
            r#""profile_contract":"bogus""#,
            r#""profile_contract":42"#,
            r#""profile_contract":{}"#,
        ] {
            let document = format!(r#"{{"trace":false,"inputs_path":"inputs.json",{member}}}"#);
            assert!(
                serde_json::from_str::<Artifacts>(&document).is_err(),
                "{document} must be rejected"
            );
        }
    }
}
