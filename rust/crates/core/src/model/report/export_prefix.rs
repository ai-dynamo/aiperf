// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The authored artifact export prefix and its one normalization rule set.
//!
//! An authored `--profile-export-prefix` / `benchmark.artifacts.prefix` names
//! every file of the export family from one stem (`<stem>.json`,
//! `<stem>_raw.jsonl`, `<stem>_server_metrics.jsonl`, `<stem>_aiperf-v2.json`,
//! ...). The stem is
//! normalized once at the authoring boundary, and every later consumer — the
//! archive reader that resolves a run's summary by the recorded prefix, and
//! the runs index that ingests it — must reproduce exactly the same stem from
//! the raw authored value. A reader that applies a different rule set rejects
//! a prefix the runtime accepted, falls back to the default summary name, and
//! loses the run from the index and the archive.
//!
//! This module owns the one rule set. The authoring boundary
//! (`aiperf_workloads::resolve::options::canonical_plan`), the archive reader
//! (`aiperf::kube::roles`), and the runs index
//! (`aiperf_kube::runs_index`) all call it rather than restating the
//! rules. The plan-time re-checks of an *already resolved* stem
//! (`Artifacts::validate_outer`, the exporter's `summary_base`, the operator's
//! `KeyExportNames::from_export_stem`) remain near-copies of these rules rather
//! than callers, because each guards the resolved value at its own boundary.
//! These rules define the export-prefix authoring contract.

/// The known export suffixes an authored prefix may carry.
///
/// Longest match first, so `_server_metrics.parquet` wins over `.parquet`.
/// Mirrors the oracle's `ArtifactsConfig._PREFIX_SUFFIXES_TO_STRIP`, plus the
/// native-only authoritative report suffix `_aiperf-v2.json` (the report has
/// no oracle counterpart), which must precede the bare `.json` entry or an
/// authored `foo_aiperf-v2.json` would strip to `foo_aiperf-v2` and name the
/// report `foo_aiperf-v2_aiperf-v2.json`.
const EXPORT_SUFFIXES: &[&str] = &[
    "_server_metrics.parquet",
    "_server_metrics.jsonl",
    "_server_metrics.json",
    "_server_metrics.csv",
    "_network_latency.jsonl",
    "_gpu_telemetry.jsonl",
    "_aiperf-v2.json",
    "_timeslices.csv",
    "_timeslices.json",
    "_console.txt",
    "_outputs.json",
    "_raw.jsonl",
    ".parquet",
    ".csv",
    ".json",
    ".jsonl",
];

/// Why an authored artifact export prefix was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ExportPrefixError {
    /// Nothing remained after trailing `.`/`/`/`\` trimming.
    #[error("must not be empty")]
    Empty,
    /// The stem was empty, path-bearing, or carried a control character after
    /// suffix stripping.
    #[error("must be a relative file stem")]
    NotARelativeFileStem,
}

/// Normalize an authored artifact export prefix into the bare filename stem
/// every export name of the family is derived from.
///
/// Rules, in order:
/// 1. Trailing `.`, `/`, and `\` are trimmed, so `foo.` and `foo/` both
///    resolve to `foo` exactly as the runtime writes them.
/// 2. The result must be non-empty.
/// 3. One known export suffix is stripped, longest match first, so
///    `--profile-export-prefix foo_raw.jsonl` yields a clean `foo` base.
/// 4. The result must be non-empty and must not contain `/`, `\`, `:`, `..`,
///    or a control character, so a prefix can only ever name a file inside the
///    run directory and never carries a byte that is invalid in a path.
///
/// The `:` rejection closes the Windows drive/volume-prefix escape. Rust's
/// `PathBuf::push` (and therefore `Path::join`) *replaces* the accumulated path
/// when the appended path carries a prefix, even without a root: on Windows
/// `artifact_dir.join("C:foo.json")` yields `C:foo.json`, which resolves against
/// drive `C`'s current directory rather than the artifact directory. A stem is
/// a bare filename, so `:` (also the NTFS alternate-data-stream separator) is
/// never legitimate in one. The same rule is applied by every resolved-input
/// validator and by `export_artifact_path`, so the rejection is platform
/// independent rather than relying on `Path::components` classifying `C:foo`
/// as a prefix only on Windows.
///
/// # Errors
/// [`ExportPrefixError::Empty`] when nothing remains after trimming, and
/// [`ExportPrefixError::NotARelativeFileStem`] when the stem is empty,
/// path-bearing, drive-prefixed, or carries a control character.
pub fn normalize_export_prefix(prefix: &str) -> Result<String, ExportPrefixError> {
    let prefix = prefix.trim_end_matches(['.', '/', '\\']);
    if prefix.is_empty() {
        return Err(ExportPrefixError::Empty);
    }
    let prefix = EXPORT_SUFFIXES
        .iter()
        .find_map(|suffix| prefix.strip_suffix(suffix))
        .unwrap_or(prefix);
    if prefix.is_empty()
        || prefix.contains(['/', '\\', ':'])
        || prefix.contains("..")
        || prefix.chars().any(char::is_control)
    {
        return Err(ExportPrefixError::NotARelativeFileStem);
    }
    Ok(prefix.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_trailing_dots_and_separators() {
        for (authored, stem) in [
            ("foo.", "foo"),
            ("foo/", "foo"),
            ("foo\\", "foo"),
            ("foo...", "foo"),
            ("foo./", "foo"),
        ] {
            assert_eq!(
                normalize_export_prefix(authored).as_deref(),
                Ok(stem),
                "{authored:?}"
            );
        }
    }

    #[test]
    fn accepts_a_space_bearing_stem() {
        // A space is not a path separator, so the runtime writes
        // `my bench.json`; every reader must resolve the same name.
        assert_eq!(
            normalize_export_prefix("my bench").as_deref(),
            Ok("my bench")
        );
    }

    #[test]
    fn strips_one_known_export_suffix_longest_first() {
        for (authored, stem) in [
            ("bench_raw.jsonl", "bench"),
            ("bench_outputs.json", "bench"),
            ("bench_server_metrics.parquet", "bench"),
            ("bench_server_metrics.jsonl", "bench"),
            ("bench_timeslices.csv", "bench"),
            ("bench.json", "bench"),
            ("bench.jsonl", "bench"),
            ("bench.parquet", "bench"),
            ("bench_aiperf-v2.json", "bench"),
        ] {
            assert_eq!(
                normalize_export_prefix(authored).as_deref(),
                Ok(stem),
                "{authored:?}"
            );
        }
    }

    #[test]
    fn rejects_empty_and_path_bearing_stems() {
        for rejected in [
            "", ".", "/", "\\", "//", "..", "...", "a/b", "a\\b", "a..b", "..a",
        ] {
            assert!(
                normalize_export_prefix(rejected).is_err(),
                "{rejected:?} must be rejected"
            );
        }
    }

    /// A Windows drive/volume prefix must be refused even on a Unix host.
    /// `PathBuf::push` replaces the base when the appended path carries a
    /// prefix, so `artifact_dir.join("C:foo.json")` escapes to drive `C`'s
    /// current directory on Windows. `Path::components` only classifies
    /// `C:foo` as a prefix on Windows, so the rule is enforced on the raw
    /// string here and at every resolved-input validator.
    #[test]
    fn rejects_windows_drive_and_volume_prefixes() {
        for rejected in [
            "C:foo",
            "C:foo.json",
            "C:",
            "c:bench",
            "C:\\foo",
            "C:/foo",
            "\\\\?\\C:\\foo",
            "\\\\.\\C:\\foo",
            "foo:bar",
            "bench:stream",
        ] {
            assert!(
                normalize_export_prefix(rejected).is_err(),
                "{rejected:?} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_a_prefix_that_is_only_a_suffix() {
        assert_eq!(
            normalize_export_prefix(".json"),
            Err(ExportPrefixError::NotARelativeFileStem)
        );
    }

    #[test]
    fn rejects_control_characters() {
        // NUL and every other control character are invalid in a path component
        // and are rejected by `Artifacts::validate_outer` and both sibling
        // validators (`KeyExportNames::from_export_stem`, `summary_base`), so
        // the single rule set rejects them too rather than only on the way out.
        for rejected in ["a\0b", "a\nb", "a\tb", "\u{7f}", "\u{1}bench"] {
            assert!(
                normalize_export_prefix(rejected).is_err(),
                "{rejected:?} must be rejected"
            );
        }
    }

    #[test]
    fn empty_after_trimming_is_the_empty_error() {
        assert_eq!(normalize_export_prefix("."), Err(ExportPrefixError::Empty));
        assert_eq!(normalize_export_prefix("/"), Err(ExportPrefixError::Empty));
    }
}
