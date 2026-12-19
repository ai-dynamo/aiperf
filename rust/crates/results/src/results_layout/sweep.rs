// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operator-owned durable sweep archive records.
//!
//! Port of the Python AIPerf operator's sweep archive (the `aggregate.json`,
//! `conditions.json`, and per-child `sweep.json` writers) plus the
//! `children.json` manifest shape the sweep-controller produces and the
//! operator consumes. These helpers only persist already-produced result and
//! lineage records; they do not inspect or resolve benchmark or sweep
//! authoring.

use std::fs;
use std::io;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::results_layout::LayoutError;
use crate::results_layout::layout::sweep_epoch_dir;

/// Maximum bytes of a sweep archive record (`children.json`, `sweep.json`).
///
/// The archive records are written by the sweep controller and read by the
/// operator harvest, the runs index, and the layout helpers. They are not
/// tenant-authored, but they are controller-served input read from a shared
/// results volume, so the read is bounded rather than trusting the file size.
///
/// 64 MiB is deliberately generous: a `children.json` entry is a few hundred
/// bytes, so this admits well over a hundred thousand children — far beyond
/// any supported sweep — while still refusing a record that could exhaust
/// memory. The bound is enforced *while reading* (see
/// [`read_bounded_archive`]), so a file that grows after any metadata check
/// cannot bypass it.
pub const MAX_SWEEP_ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;

/// Read a results-volume artifact, refusing more than
/// [`MAX_SWEEP_ARCHIVE_BYTES`].
///
/// The bound is applied to the read itself (`Read::take`), not to a prior
/// `metadata().len()` check: a file can grow between the check and the read,
/// and a sparse or special file can report a small length while streaming more.
/// A missing file is an [`io::ErrorKind::NotFound`] error for the caller to map
/// (the layout readers map it to absence).
pub fn read_bounded_archive(path: &Path) -> Result<Vec<u8>, LayoutError> {
    read_bounded_archive_with_limit(path, MAX_SWEEP_ARCHIVE_BYTES)
}

/// [`read_bounded_archive`] with an explicit limit, so tests can exercise the
/// refusal without materializing a 64 MiB file.
fn read_bounded_archive_with_limit(path: &Path, limit: u64) -> Result<Vec<u8>, LayoutError> {
    let file = fs::File::open(path)?;
    let mut raw = Vec::new();
    file.take(limit + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > limit {
        return Err(LayoutError::ArchiveTooLarge(path.to_path_buf()));
    }
    Ok(raw)
}

/// Per-child sweep linkage marker name: `sweep.json` in the child's NAME
/// directory (not an epoch directory).
pub const SWEEP_LINKAGE_MARKER_NAME: &str = "sweep.json";
/// Sweep epoch aggregate record name.
pub const SWEEP_AGGREGATE_NAME: &str = "aggregate.json";
/// Sweep epoch conditions record name.
pub const SWEEP_CONDITIONS_NAME: &str = "conditions.json";
/// Sweep epoch children manifest name.
pub const SWEEP_CHILDREN_MANIFEST_NAME: &str = "children.json";

/// The archived child-to-parent sweep linkage (`<base>/<ns>/<child>/sweep.json`).
///
/// Key order and snake_case spellings are the on-disk contract.
/// `variation_label` is a DISPLAY field: the Python writer routes it through
/// the sweep redactor before persisting. That redactor is a separate shared
/// contract owned by the redaction slice; callers of
/// [`write_child_sweep_marker`] must pass the already-redacted label.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ChildSweepMarker {
    /// Parent sweep name.
    pub sweep_name: String,
    /// Zero-based variation index within the sweep.
    pub variation_index: i64,
    /// Human-readable variation label (redacted for display).
    pub variation_label: String,
    /// Zero-based trial index, or null for a non-repeated variation.
    pub trial_index: Option<i64>,
    /// Epoch of the parent sweep run.
    pub sweep_run_epoch: String,
    /// Epoch of this child's own run.
    pub child_run_epoch: String,
    /// Authored swept values as a display string. The marker predates this
    /// field, so older archives omit it; readers fall back to the parent
    /// epoch's `children.json`. Never written when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variation_values: Option<String>,
}

/// One entry of a sweep epoch's `children.json` manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SweepChild {
    /// Namespace the child job ran in.
    pub namespace: String,
    /// Child job name.
    pub name: String,
    /// Zero-based variation index within the sweep.
    pub variation_index: i64,
    /// Human-readable variation label.
    pub variation_label: String,
    /// Authored swept values as a display string.
    pub variation_values: String,
    /// Zero-based trial index, or null for a non-repeated variation.
    pub trial_index: Option<i64>,
    /// Epoch of this child's own run.
    pub child_run_epoch: String,
}

/// The `children.json` manifest of a sweep epoch.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ChildrenManifest {
    /// Epoch of the parent sweep run this manifest belongs to.
    pub sweep_run_epoch: String,
    /// Child lineage entries in variation order.
    pub children: Vec<SweepChild>,
}

/// Atomically persist the operator-owned aggregate and conditions records
/// under `<base>/<ns>/sweeps/<sweep>/<epoch>/`.
///
/// The aggregate document is written verbatim (camelCase CR-status keys and
/// all); `conditions`, when given, is wrapped as `{"conditions": [...]}`.
pub fn write_sweep_aggregate(
    base_dir: &Path,
    namespace: &str,
    sweep_name: &str,
    sweep_run_epoch: &str,
    doc: &serde_json::Value,
    conditions: Option<&[serde_json::Value]>,
) -> Result<(), LayoutError> {
    let target_dir = sweep_epoch_dir(base_dir, namespace, sweep_name, sweep_run_epoch);
    fs::create_dir_all(&target_dir)?;
    atomic_write_json(&target_dir.join(SWEEP_AGGREGATE_NAME), doc)?;
    if let Some(conditions) = conditions {
        atomic_write_json(
            &target_dir.join(SWEEP_CONDITIONS_NAME),
            &serde_json::json!({ "conditions": conditions }),
        )?;
    }
    Ok(())
}

/// Whether `component` is one safe path component: non-empty, not a
/// dot-alias, free of the separator, volume, and NUL characters of every
/// supported platform (`/`, plus Windows' `\` and `:`), free of control
/// characters, and not ending in a dot or a space.
///
/// The trailing-dot and trailing-space rules are **defensive policy**, not a
/// demonstrated escape. Win32 normalization is not a blanket "strip dots and
/// spaces from every component before resolving `..`": Microsoft distinguishes
/// internal-segment processing from trimming the final path, and a trailing
/// separator can preserve a trailing-space directory name. Wine's Windows
/// conformance tests show `c:/test/.. ` normalizing to `c:\test\`, not `c:\`,
/// and `c:/test.. /file` preserving its internal dot-space segment — so the
/// `".. "` spelling has not been shown to escape through the actual Rust
/// filesystem calls. The rejection is kept because honest components are RFC
/// 1123 job names and namespaces, which never end in a dot or a space, so the
/// fence only ever fires on manifest content no honest controller produces,
/// and because a future normalization change must not turn the fence into an
/// escape.
pub fn is_single_safe_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && !component.ends_with('.')
        && !component.ends_with(' ')
        && !component
            .chars()
            .any(|c| matches!(c, '/' | '\\' | ':' | '\0') || c.is_control())
}

/// Atomically persist the archived child-to-parent sweep linkage at
/// `<base>/<ns>/<child>/sweep.json`.
///
/// The marker records the label it is given; apply the sweep display-label
/// redactor before calling (the Python writer applies it internally).
///
/// `namespace` and `child_name` become path components, and the harvest reads
/// both from the controller-served `children.json` — tenant-controlled
/// input — so both are fenced to single safe components here, at the writer,
/// where every caller gets it. A violation is
/// [`LayoutError::UnsafePathComponent`], never a sanitized or redirected
/// write.
pub fn write_child_sweep_marker(
    base_dir: &Path,
    namespace: &str,
    child_name: &str,
    marker: &ChildSweepMarker,
) -> Result<(), LayoutError> {
    if !is_single_safe_component(namespace) {
        return Err(LayoutError::UnsafePathComponent(namespace.to_owned()));
    }
    if !is_single_safe_component(child_name) {
        return Err(LayoutError::UnsafePathComponent(child_name.to_owned()));
    }
    let target_dir = base_dir.join(namespace).join(child_name);
    fs::create_dir_all(&target_dir)?;
    let doc = serde_json::to_value(marker)?;
    atomic_write_json(&target_dir.join(SWEEP_LINKAGE_MARKER_NAME), &doc)
}

/// Read a child's sweep linkage marker, if present and well-formed.
///
/// A missing file is `Ok(None)`; a malformed one is an error (callers that
/// treat linkage as best-effort map that to absence, as `job_union` does).
pub fn read_child_sweep_marker(
    child_name_dir: &Path,
) -> Result<Option<ChildSweepMarker>, LayoutError> {
    let path = child_name_dir.join(SWEEP_LINKAGE_MARKER_NAME);
    let raw = match read_bounded_archive(&path) {
        Ok(raw) => raw,
        Err(LayoutError::Io(error)) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(Some(serde_json::from_slice(&raw)?))
}

/// Atomically persist a sweep epoch's children manifest at
/// `<base>/<ns>/sweeps/<sweep>/<epoch>/children.json`.
///
/// The manifest's recorded `sweep_run_epoch` must name the same generation as
/// the `sweep_run_epoch` path argument. A document that describes a different
/// epoch than the directory holding it is refused with
/// [`LayoutError::ManifestEpochMismatch`] rather than persisted, so a reader
/// that prefers the document field over the directory name can never publish
/// the wrong generation. (The Python owner derives the field from the argument,
/// which makes the mismatch unrepresentable there.)
///
/// Children are written sorted by `variation_index`, then by `trial_index`,
/// reproducing the Python writer's ordering. The sort is **stable**, so
/// children with identical keys retain their input order: the output is
/// deterministic for a given input, not canonical across permutations of it.
/// `None` sorts before an explicit trial only for the documented nonnegative
/// zero-based indices — the key is `trial_index.unwrap_or(-1)`, so `Some(-1)`
/// ties with `None` and `Some(-2)` precedes it. Those values are outside the
/// documented range, so the writer does not claim unconditional `None`-first
/// across every representable `i64`.
pub fn write_children_manifest(
    base_dir: &Path,
    namespace: &str,
    sweep_name: &str,
    sweep_run_epoch: &str,
    manifest: &ChildrenManifest,
) -> Result<(), LayoutError> {
    if manifest.sweep_run_epoch.as_str() != sweep_run_epoch {
        return Err(LayoutError::ManifestEpochMismatch {
            path_epoch: sweep_run_epoch.to_owned(),
            manifest_epoch: manifest.sweep_run_epoch.clone(),
        });
    }
    let target_dir = sweep_epoch_dir(base_dir, namespace, sweep_name, sweep_run_epoch);
    fs::create_dir_all(&target_dir)?;
    let mut children = manifest.children.clone();
    children.sort_by(|a, b| {
        a.variation_index.cmp(&b.variation_index).then_with(|| {
            a.trial_index
                .unwrap_or(-1)
                .cmp(&b.trial_index.unwrap_or(-1))
        })
    });
    let doc = serde_json::to_value(&ChildrenManifest {
        sweep_run_epoch: sweep_run_epoch.to_owned(),
        children,
    })?;
    atomic_write_json(&target_dir.join(SWEEP_CHILDREN_MANIFEST_NAME), &doc)
}

/// Read a sweep epoch's children manifest, if present and well-formed.
pub fn read_children_manifest(epoch_dir: &Path) -> Result<Option<ChildrenManifest>, LayoutError> {
    let path = epoch_dir.join(SWEEP_CHILDREN_MANIFEST_NAME);
    let raw = match read_bounded_archive(&path) {
        Ok(raw) => raw,
        Err(LayoutError::Io(error)) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    Ok(Some(serde_json::from_slice(&raw)?))
}

/// Atomically replace `path` with the two-space-indented JSON document.
///
/// The sweep-archive discipline (`orjson.dumps(..., OPT_INDENT_2)` staged via
/// `tempfile.mkstemp` in the target directory, then `os.replace`): the staged
/// file is private (`0o600`), and is removed on failure. No fsync — parity
/// with the Python owner.
fn atomic_write_json(path: &Path, payload: &serde_json::Value) -> Result<(), LayoutError> {
    let file_name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or_else(|| {
            LayoutError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                "sweep archive path has no file name",
            ))
        })?;
    let encoded = serde_json::to_string_pretty(payload)?;
    let (temporary_name, mut file) =
        aiperf_core::fsio::staging_name::create_staged(file_name, |name| {
            let mut options = fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            options.open(path.with_file_name(name))
        })?;
    let temporary = path.with_file_name(temporary_name);
    let result = (|| -> io::Result<()> {
        io::Write::write_all(&mut file, encoded.as_bytes())?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    fn child_marker() -> ChildSweepMarker {
        ChildSweepMarker {
            sweep_name: "satsweep".to_owned(),
            variation_index: 2,
            variation_label: "concurrency=8".to_owned(),
            trial_index: None,
            sweep_run_epoch: "1714069323".to_owned(),
            child_run_epoch: "1714069500".to_owned(),
            variation_values: None,
        }
    }

    #[test]
    fn child_marker_refuses_path_escaping_components() {
        let dir = tempdir();
        for (namespace, child) in [
            ("../../../../etc", "cron.d"),
            ("..", "child-0"),
            ("bench", ".."),
            ("bench", "."),
            ("bench", "a/b"),
            ("bench", "a\\b"),
            ("bench", "a:b"),
            // Trailing-dot/space spellings are refused as defensive policy:
            // the escape through Win32 normalization is unproven, but honest
            // RFC 1123 components never end in either.
            ("bench", ".. "),
            (".. ", "child-0"),
            ("bench", "child-0."),
            ("", "child-0"),
            ("bench", ""),
        ] {
            let result = write_child_sweep_marker(dir.path(), namespace, child, &child_marker());
            assert!(
                matches!(result, Err(LayoutError::UnsafePathComponent(_))),
                "{namespace}/{child} must be refused, got {result:?}"
            );
        }
        // Every refusal happened before `create_dir_all`: nothing landed.
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn child_sweep_marker_matches_the_reference_byte_shape() {
        let dir = tempdir();
        write_child_sweep_marker(dir.path(), "bench", "child-0", &child_marker()).unwrap();
        // orjson OPT_INDENT_2 shape: two-space indent, no trailing newline.
        assert_eq!(
            fs::read_to_string(dir.path().join("bench/child-0/sweep.json")).unwrap(),
            "{\n  \"sweep_name\": \"satsweep\",\n  \"variation_index\": 2,\n  \"variation_label\": \"concurrency=8\",\n  \"trial_index\": null,\n  \"sweep_run_epoch\": \"1714069323\",\n  \"child_run_epoch\": \"1714069500\"\n}"
        );
    }

    #[test]
    fn child_sweep_marker_round_trips_and_tolerates_missing_linkage() {
        let dir = tempdir();
        let child_dir = dir.path().join("bench/child-0");
        assert_eq!(read_child_sweep_marker(&child_dir).unwrap(), None);
        let marker = ChildSweepMarker {
            trial_index: Some(1),
            ..child_marker()
        };
        write_child_sweep_marker(dir.path(), "bench", "child-0", &marker).unwrap();
        assert_eq!(read_child_sweep_marker(&child_dir).unwrap(), Some(marker));
        // A marker written before variation_values existed still parses.
        fs::write(
            child_dir.join(SWEEP_LINKAGE_MARKER_NAME),
            br#"{"sweep_name":"satsweep","variation_index":2,"variation_label":"concurrency=8","trial_index":null,"sweep_run_epoch":"1714069323","child_run_epoch":"1714069500"}"#,
        )
        .unwrap();
        assert_eq!(
            read_child_sweep_marker(&child_dir).unwrap(),
            Some(child_marker())
        );
    }

    #[test]
    fn sweep_aggregate_writes_both_records_with_indented_json() {
        let dir = tempdir();
        let doc = serde_json::json!({"phase": "Succeeded", "totalVariations": 2});
        write_sweep_aggregate(
            dir.path(),
            "bench",
            "satsweep",
            "1714069323",
            &doc,
            Some(&[serde_json::json!({"type": "Complete"})]),
        )
        .unwrap();
        let epoch_dir = dir.path().join("bench/sweeps/satsweep/1714069323");
        assert_eq!(
            fs::read_to_string(epoch_dir.join(SWEEP_AGGREGATE_NAME)).unwrap(),
            "{\n  \"phase\": \"Succeeded\",\n  \"totalVariations\": 2\n}"
        );
        assert_eq!(
            fs::read_to_string(epoch_dir.join(SWEEP_CONDITIONS_NAME)).unwrap(),
            "{\n  \"conditions\": [\n    {\n      \"type\": \"Complete\"\n    }\n  ]\n}"
        );

        // No conditions argument writes no conditions record.
        let dir2 = tempdir();
        write_sweep_aggregate(dir2.path(), "bench", "satsweep", "1714069323", &doc, None).unwrap();
        assert!(
            !dir2
                .path()
                .join("bench/sweeps/satsweep/1714069323")
                .join(SWEEP_CONDITIONS_NAME)
                .exists()
        );
    }

    /// A manifest whose recorded generation disagrees with the directory it is
    /// written into is refused rather than persisted: a reader that prefers the
    /// document's `sweep_run_epoch` over the directory name would otherwise
    /// publish the wrong generation.
    #[test]
    fn children_manifest_refuses_a_generation_mismatch() {
        let dir = tempdir();
        let manifest = ChildrenManifest {
            sweep_run_epoch: "1714069400".to_owned(),
            children: Vec::new(),
        };
        let error =
            write_children_manifest(dir.path(), "bench", "satsweep", "1714069323", &manifest)
                .expect_err("a manifest naming another generation must be refused");
        assert!(matches!(
            error,
            LayoutError::ManifestEpochMismatch {
                ref path_epoch,
                ref manifest_epoch,
            } if path_epoch == "1714069323" && manifest_epoch == "1714069400"
        ));
        // The refusal precedes `create_dir_all`: nothing landed.
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// Children are written in the Python writer's order: `variation_index`,
    /// then `trial_index` with `None` before a nonnegative explicit trial. The
    /// sort is stable, so equal keys keep input order (deterministic for a
    /// given input, not canonical across permutations); `None`-first holds for
    /// the documented nonnegative indices only, because the key is
    /// `unwrap_or(-1)`.
    #[test]
    fn children_manifest_sorts_by_variation_then_trial_with_null_first() {
        let dir = tempdir();
        let child = |variation_index: i64, trial_index: Option<i64>| SweepChild {
            namespace: "bench".to_owned(),
            name: format!("child-{variation_index}-{trial_index:?}"),
            variation_index,
            variation_label: String::new(),
            variation_values: String::new(),
            trial_index,
            child_run_epoch: "1714069500".to_owned(),
        };
        let manifest = ChildrenManifest {
            sweep_run_epoch: "1714069323".to_owned(),
            children: vec![
                child(1, Some(0)),
                child(0, Some(1)),
                child(0, None),
                child(0, Some(0)),
            ],
        };
        write_children_manifest(dir.path(), "bench", "satsweep", "1714069323", &manifest).unwrap();
        let epoch_dir = sweep_epoch_dir(dir.path(), "bench", "satsweep", "1714069323");
        let written = read_children_manifest(&epoch_dir).unwrap().unwrap();
        let order: Vec<(i64, Option<i64>)> = written
            .children
            .iter()
            .map(|child| (child.variation_index, child.trial_index))
            .collect();
        assert_eq!(
            order,
            vec![(0, None), (0, Some(0)), (0, Some(1)), (1, Some(0))]
        );
    }

    /// The component fence refuses dot-alias spellings, trailing-dot/space
    /// names (defensive policy; the Win32 escape is unproven), and every
    /// control character.
    #[test]
    fn component_fence_refuses_trailing_dot_space_and_control_characters() {
        for rejected in [
            ".. ", "..  ", "..\u{20}", ". ", "foo.", "foo ", "...", "a\nb", "a\tb", "\u{7f}",
        ] {
            assert!(
                !is_single_safe_component(rejected),
                "{rejected:?} must be refused"
            );
        }
        for accepted in ["bench", "child-0", "my bench", "a.b", "a..b", "1714069323"] {
            assert!(
                is_single_safe_component(accepted),
                "{accepted:?} must be accepted"
            );
        }
    }

    #[test]
    fn children_manifest_round_trips() {
        let dir = tempdir();
        let manifest = ChildrenManifest {
            sweep_run_epoch: "1714069323".to_owned(),
            children: vec![SweepChild {
                namespace: "bench".to_owned(),
                name: "child-0".to_owned(),
                variation_index: 0,
                variation_label: "concurrency=8".to_owned(),
                variation_values: "concurrency=8".to_owned(),
                trial_index: Some(0),
                child_run_epoch: "1714069500".to_owned(),
            }],
        };
        let epoch_dir = sweep_epoch_dir(dir.path(), "bench", "satsweep", "1714069323");
        assert_eq!(read_children_manifest(&epoch_dir).unwrap(), None);
        write_children_manifest(dir.path(), "bench", "satsweep", "1714069323", &manifest).unwrap();
        assert_eq!(read_children_manifest(&epoch_dir).unwrap(), Some(manifest));
    }

    /// The archive bound is enforced while reading, and an oversized record is
    /// refused rather than allocated. The file is created sparse with
    /// `set_len`, so the test avoids writing the payload; the bound still caps
    /// the bytes read at `limit + 1`, which is what makes the refusal cheap
    /// even though the buffer for those bytes is allocated.
    #[test]
    fn bounded_archive_read_refuses_an_oversized_record() {
        let dir = tempdir();
        let path = dir.path().join("children.json");
        let file = fs::File::create(&path).unwrap();
        file.set_len(17).unwrap();
        drop(file);
        let error = read_bounded_archive_with_limit(&path, 16)
            .expect_err("a record over the limit must be refused");
        assert!(matches!(error, LayoutError::ArchiveTooLarge(ref p) if p == &path));

        // At the limit exactly is accepted.
        let file = fs::File::create(&path).unwrap();
        file.set_len(16).unwrap();
        drop(file);
        assert_eq!(
            read_bounded_archive_with_limit(&path, 16).unwrap().len(),
            16
        );
    }

    #[test]
    fn artifact_size_diagnostic_is_neutral_and_names_the_path_and_limit() {
        let dir = tempdir();
        let path = dir.path().join("profile_export_aiperf.json");
        let error = LayoutError::ArchiveTooLarge(path.clone());
        assert_eq!(
            error.to_string(),
            format!(
                "results-volume artifact exceeds {} bytes: {}",
                MAX_SWEEP_ARCHIVE_BYTES,
                path.display()
            )
        );
    }

    /// A real archive record over [`MAX_SWEEP_ARCHIVE_BYTES`] is refused by the
    /// public reader, and both layout readers propagate the refusal rather
    /// than returning absence. Sparse again: no 64 MiB buffer is written.
    #[test]
    fn layout_readers_refuse_an_oversized_archive_record() {
        let dir = tempdir();
        let child_dir = dir.path().join("bench/child-0");
        fs::create_dir_all(&child_dir).unwrap();
        let marker = child_dir.join(SWEEP_LINKAGE_MARKER_NAME);
        fs::File::create(&marker)
            .unwrap()
            .set_len(MAX_SWEEP_ARCHIVE_BYTES + 1)
            .unwrap();
        assert!(matches!(
            read_child_sweep_marker(&child_dir),
            Err(LayoutError::ArchiveTooLarge(_))
        ));

        let epoch_dir = sweep_epoch_dir(dir.path(), "bench", "satsweep", "1714069323");
        fs::create_dir_all(&epoch_dir).unwrap();
        let manifest = epoch_dir.join(SWEEP_CHILDREN_MANIFEST_NAME);
        fs::File::create(&manifest)
            .unwrap()
            .set_len(MAX_SWEEP_ARCHIVE_BYTES + 1)
            .unwrap();
        assert!(matches!(
            read_children_manifest(&epoch_dir),
            Err(LayoutError::ArchiveTooLarge(_))
        ));
    }
}
