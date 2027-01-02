// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Confidence-aggregate artifact rendering and atomic pair publication.

#[cfg(any(target_os = "linux", target_os = "macos", target_os = "ios"))]
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::export::crlf_csv_writer;
use aiperf_core::cpython_compat::repr::float_str;
use aiperf_core::cpython_compat::repr::str_list_repr;
use aiperf_core::model::report::aggregate_output::AggregateNumber;
use aiperf_core::model::report::aggregate_output::ConfidenceAggregate;
use aiperf_core::model::report::aggregate_output::ConfidenceMetric;
use aiperf_core::model::report::aggregate_output::FailedTrial;
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};

/// Directory name of the collated confidence aggregate, relative to the
/// artifact root. Exported because the sweep rotation must name the same
/// directory this module publishes write-once.
pub const AGGREGATE_DIRECTORY: &str = "aggregate";
pub(crate) const JSON_FILENAME: &str = "profile_export_aiperf_aggregate.json";
pub(crate) const CSV_FILENAME: &str = "profile_export_aiperf_aggregate.csv";
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Paths atomically published by [`write_confidence_pair`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConfidenceArtifactPaths {
    /// Published aggregate directory.
    pub directory: PathBuf,
    /// Published JSON artifact.
    pub json: PathBuf,
    /// Published CSV artifact.
    pub csv: PathBuf,
    /// Published collated JSON artifact, when one was written with the pair.
    pub collated: Option<PathBuf>,
}

/// Render the aggregate-confidence JSON schema version 1.0.
pub fn render_confidence_json(value: &ConfidenceAggregate) -> Result<Vec<u8>> {
    validate_aggregate(value)?;
    let failed_runs = value
        .failed_runs
        .iter()
        .map(failed_trial_json)
        .collect::<Vec<_>>();
    let mut metadata = Map::new();
    metadata.insert(
        "aggregation_type".to_owned(),
        Value::String("confidence".to_owned()),
    );
    metadata.insert("num_profile_runs".to_owned(), Value::from(value.num_runs));
    metadata.insert(
        "num_successful_runs".to_owned(),
        Value::from(value.num_successful_runs),
    );
    metadata.insert("failed_runs".to_owned(), Value::Array(failed_runs));
    metadata.insert(
        "confidence_level".to_owned(),
        finite_json(value.confidence_level).context("confidence level is non-finite")?,
    );
    metadata.insert(
        "run_labels".to_owned(),
        Value::Array(
            value
                .run_labels
                .iter()
                .cloned()
                .map(Value::String)
                .collect(),
        ),
    );
    if value.single_run {
        metadata.insert("single_run".to_owned(), Value::Bool(true));
    }
    metadata.insert(
        "cooldown_seconds".to_owned(),
        finite_json(value.cooldown_seconds).context("cooldown seconds is non-finite")?,
    );

    if let Some(dataset) = &value.dataset_provenance {
        metadata.insert("dataset".into(), dataset.clone());
    }
    if let Some(submission) = &value.submission {
        let fields = serde_json::to_value(submission)?;
        if let Some(fields) = fields.as_object() {
            metadata.extend(
                fields
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
    }
    let metrics = value
        .metrics
        .iter()
        .map(|(name, metric)| (name.clone(), metric_json(metric)))
        .collect::<Map<_, _>>();
    serde_json::to_vec_pretty(&json!({
        "schema_version": "1.0",
        "aiperf_version": env!("CARGO_PKG_VERSION"),
        "metadata": metadata,
        "metrics": metrics,
    }))
    .map_err(Into::into)
}

/// Render the aggregate-confidence CSV using CRLF records.
pub fn render_confidence_csv(value: &ConfidenceAggregate) -> Result<Vec<u8>> {
    validate_aggregate(value)?;
    let mut output = {
        let mut writer = crlf_csv_writer(Vec::new());
        writer.write_record([
            "metric",
            "mean",
            "std",
            "min",
            "max",
            "cv",
            "se",
            "ci_low",
            "ci_high",
            "t_critical",
            "unit",
        ])?;
        for (name, metric) in &value.metrics {
            writer.write_record([
                name.clone(),
                format_number(metric.mean, 2),
                format_number(metric.std, 2),
                format_number(metric.min, 2),
                format_number(metric.max, 2),
                format_number(metric.cv, 4),
                format_number(metric.se, 4),
                format_number(metric.ci_low, 2),
                format_number(metric.ci_high, 2),
                format_number(metric.t_critical, 4),
                metric.unit.clone(),
            ])?;
        }
        writer.into_inner()?
    };
    output.extend_from_slice(b"\r\n");
    let metadata = {
        let mut writer = crlf_csv_writer(Vec::new());
        writer.write_record(["Aggregation Type", "confidence"])?;
        writer.write_record(["Total Runs", &value.num_runs.to_string()])?;
        writer.write_record(["Successful Runs", &value.num_successful_runs.to_string()])?;
        // The oracle writes each metadata value through Python `str()`, so a
        // float keeps its `.0` (`0.0`, not `0`) and a bool is `True`, not
        // `true`. Rust's `Display` drops the `.0` and lowercases the bool, so
        // route both through the CPython-compatible renderers.
        writer.write_record(["Confidence Level", &float_str(value.confidence_level)])?;
        writer.write_record(["Run Labels", &str_list_repr(&value.run_labels)])?;
        if value.single_run {
            writer.write_record(["Single Run", "True"])?;
        }
        writer.write_record(["Cooldown Seconds", &float_str(value.cooldown_seconds)])?;
        writer.into_inner()?
    };
    output.extend_from_slice(&metadata);
    Ok(output)
}

/// Stage, sync, and atomically publish a complete JSON/CSV aggregate directory.
///
/// The final directory must not already exist. Both files become visible in a
/// single same-filesystem rename; any failure removes the private staging
/// generation and leaves no partial final directory.
pub fn write_confidence_pair(
    artifact_root: &Path,
    value: &ConfidenceAggregate,
) -> Result<ConfidenceArtifactPaths> {
    write_confidence_pair_inner(artifact_root, value, false)
}

/// Stage, sync, and atomically publish a pair at `final_directory` exactly.
///
/// The parent directory must already exist and `final_directory` must not. The
/// private staging generation is created beside the requested destination so
/// publication remains a same-filesystem atomic rename.
#[cfg(any(test, feature = "test-util"))]
pub fn write_confidence_pair_at(
    final_directory: &Path,
    value: &ConfidenceAggregate,
) -> Result<ConfidenceArtifactPaths> {
    write_confidence_pair_at_inner(final_directory, value, false)
}

fn write_confidence_pair_inner(
    artifact_root: &Path,
    value: &ConfidenceAggregate,
    fail_after_json: bool,
) -> Result<ConfidenceArtifactPaths> {
    if !artifact_root.is_dir() {
        bail!(
            "aggregate artifact root is not a directory: {}",
            artifact_root.display()
        );
    }
    write_confidence_pair_at_inner(
        &artifact_root.join(AGGREGATE_DIRECTORY),
        value,
        fail_after_json,
    )
}

fn write_confidence_pair_at_inner(
    final_directory: &Path,
    value: &ConfidenceAggregate,
    fail_after_json: bool,
) -> Result<ConfidenceArtifactPaths> {
    let json = render_confidence_json(value)?;
    let csv = render_confidence_csv(value)?;
    let [json_path, csv_path] = write_atomic_pair_at(
        final_directory,
        [(JSON_FILENAME, &json), (CSV_FILENAME, &csv)],
        fail_after_json,
    )?;
    Ok(ConfidenceArtifactPaths {
        directory: final_directory.to_path_buf(),
        json: json_path,
        csv: csv_path,
        collated: None,
    })
}

pub(crate) fn write_atomic_pair_at(
    final_directory: &Path,
    files: [(&str, &[u8]); 2],
    fail_after_first: bool,
) -> Result<[PathBuf; 2]> {
    let paths = write_atomic_files_at(final_directory, &files, fail_after_first)?;
    let mut paths = paths.into_iter();
    Ok([
        paths.next().context("aggregate pair lost its first path")?,
        paths
            .next()
            .context("aggregate pair lost its second path")?,
    ])
}

/// Stage, sync, and atomically publish any number of files as one directory.
///
/// Returns the published paths in the order the files were supplied. The final
/// directory must not already exist, and the private staging generation is
/// created beside it so publication stays a same-filesystem atomic rename.
pub(crate) fn write_atomic_files_at(
    final_directory: &Path,
    files: &[(&str, &[u8])],
    fail_after_first: bool,
) -> Result<Vec<PathBuf>> {
    let authored_parent = final_directory.parent().with_context(|| {
        format!(
            "aggregate directory has no parent: {}",
            final_directory.display()
        )
    })?;
    #[cfg(windows)]
    let resolved_parent = {
        // Profile artifact roots may be junctions or symlinks. Resolve the
        // existing parent before staging so every create/write/sync/cleanup
        // operation also inherits canonicalize's extended-length long-path form.
        fs::canonicalize(authored_parent).with_context(|| {
            format!(
                "resolve aggregate artifact parent {}",
                authored_parent.display()
            )
        })?
    };
    #[cfg(not(windows))]
    let resolved_parent = authored_parent.to_path_buf();
    let parent = resolved_parent.as_path();
    if !parent.is_dir() {
        bail!(
            "aggregate artifact parent is not a directory: {}",
            authored_parent.display()
        );
    }
    #[cfg(windows)]
    let publication_directory = {
        let name = final_directory.file_name().with_context(|| {
            format!(
                "aggregate directory has no file name: {}",
                final_directory.display()
            )
        })?;
        parent.join(name)
    };
    #[cfg(not(windows))]
    let publication_directory = final_directory.to_path_buf();
    if fs::symlink_metadata(&publication_directory).is_ok() {
        bail!(
            "refuse to replace existing aggregate directory: {}",
            final_directory.display()
        );
    }
    let staging = create_staging_directory(parent)?;
    let mut cleanup = StagingCleanup(Some(staging.clone()));
    for (index, (name, bytes)) in files.iter().enumerate() {
        if fail_after_first && index == 1 {
            bail!("injected aggregate publication failure after first artifact staging");
        }
        write_synced_file(&staging.join(name), bytes)?;
    }
    sync_directory(&staging).context("sync aggregate staging directory")?;
    rename_noreplace(&staging, &publication_directory).with_context(|| {
        format!(
            "atomically publish aggregate directory {}",
            final_directory.display()
        )
    })?;
    // Keep the now-published directory guarded until its parent directory is
    // durable. A sync failure must not leave a generation the caller was told
    // failed to publish.
    cleanup.0 = Some(publication_directory.clone());
    sync_directory(parent).context("sync aggregate artifact parent")?;
    cleanup.0 = None;
    Ok(files
        .iter()
        .map(|(name, _)| final_directory.join(name))
        .collect())
}

fn validate_aggregate(value: &ConfidenceAggregate) -> Result<()> {
    if !value.confidence_level.is_finite() || !(0.0..1.0).contains(&value.confidence_level) {
        bail!("confidence level must be finite and strictly between 0 and 1");
    }
    if !value.cooldown_seconds.is_finite() || value.cooldown_seconds < 0.0 {
        bail!("cooldown seconds must be finite and non-negative");
    }
    if value.num_successful_runs > value.num_runs {
        bail!("successful run count exceeds total run count");
    }
    if value.num_successful_runs == 0 {
        bail!("confidence aggregate requires at least one successful run");
    }
    if value.num_successful_runs + value.failed_runs.len() != value.num_runs {
        bail!("successful and failed run metadata do not account for every attempted run");
    }
    if value.run_labels.len() != value.num_successful_runs {
        bail!("successful run labels do not match successful run count");
    }
    if value.single_run != (value.num_successful_runs == 1) {
        bail!("single-run metadata does not match successful run count");
    }
    Ok(())
}

fn metric_json(metric: &ConfidenceMetric) -> Value {
    json!({
        "mean": number_json(metric.mean),
        "std": number_json(metric.std),
        "min": number_json(metric.min),
        "max": number_json(metric.max),
        "cv": number_json(metric.cv),
        "se": number_json(metric.se),
        "ci_low": number_json(metric.ci_low),
        "ci_high": number_json(metric.ci_high),
        "t_critical": number_json(metric.t_critical),
        "unit": metric.unit,
    })
}

pub(crate) fn failed_trial_json(failed: &FailedTrial) -> Value {
    json!({"label": failed.label, "error": failed.error})
}

pub(crate) fn finite_json(value: f64) -> Option<Value> {
    serde_json::Number::from_f64(value).map(Value::Number)
}

fn number_json(value: AggregateNumber) -> Value {
    match value {
        AggregateNumber::Finite(value) => finite_json(value).unwrap_or(Value::Null),
        AggregateNumber::PositiveInfinity
        | AggregateNumber::NegativeInfinity
        | AggregateNumber::Unavailable => Value::Null,
    }
}

fn format_number(value: AggregateNumber, decimals: usize) -> String {
    match value {
        AggregateNumber::Finite(value) if value.is_finite() => format!("{value:.decimals$}"),
        AggregateNumber::Finite(_) | AggregateNumber::Unavailable => String::new(),
        AggregateNumber::PositiveInfinity => "inf".to_owned(),
        AggregateNumber::NegativeInfinity => "-inf".to_owned(),
    }
}

fn create_staging_directory(root: &Path) -> Result<PathBuf> {
    for _ in 0..32 {
        let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = root.join(format!(
            ".aggregate.staging-{}-{sequence}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error).context("create aggregate staging directory"),
        }
    }
    bail!("could not allocate a unique aggregate staging directory")
}

fn write_synced_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create staged aggregate file {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("write staged aggregate file {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("sync staged aggregate file {}", path.display()))
}

#[cfg(unix)]
fn sync_directory(path: &Path) -> std::io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}

#[cfg(windows)]
fn sync_directory(path: &Path) -> std::io::Result<()> {
    aiperf_core::fsio::windows_nt::open_directory_path(path)?.sync_all()
}

#[cfg(not(any(unix, windows)))]
fn sync_directory(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(target_os = "linux")]
fn rename_noreplace(source: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;

    let source = CString::new(source.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "source path contains NUL")
    })?;
    let target_path = target;
    let target = CString::new(target.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "target path contains NUL")
    })?;
    // SAFETY: both C strings are NUL-terminated, live through the call, and
    // renameat2 does not retain either pointer.
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            source.as_ptr(),
            libc::AT_FDCWD,
            target.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        let error = std::io::Error::last_os_error();
        // The staged generation is a directory, so the `linkat` fallback that
        // serves regular leaves does not apply and the refusal has to be
        // actionable rather than a bare EINVAL.
        if aiperf_core::fsio::artifact_file::is_noreplace_unsupported(&error) {
            return Err(
                aiperf_core::fsio::artifact_file::no_replace_directory_unsupported(
                    target_path,
                    &error,
                ),
            );
        }
        Err(error)
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn rename_noreplace(source: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;

    let source = CString::new(source.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "source path contains NUL")
    })?;
    let target = CString::new(target.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "target path contains NUL")
    })?;
    // SAFETY: both C strings are NUL-terminated, live through the call, and
    // renamex_np does not retain either pointer. RENAME_EXCL makes an
    // existing destination an error rather than replacing it.
    let result = unsafe { libc::renamex_np(source.as_ptr(), target.as_ptr(), libc::RENAME_EXCL) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn rename_noreplace(source: &Path, target: &Path) -> std::io::Result<()> {
    let parent = target.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "aggregate destination has no parent",
        )
    })?;
    let name = target.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "aggregate destination has no file name",
        )
    })?;
    let source_name = source.file_name().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "aggregate staging directory has no file name",
        )
    })?;
    let parent = aiperf_core::fsio::windows_nt::open_directory_path(parent)?;
    // The caller canonicalized this parent before creating the staging entry
    // beside the destination, so neither open resolves an authored alias again.
    let (source, _) = aiperf_core::fsio::windows_nt::open_relative(
        &parent,
        source_name,
        aiperf_core::fsio::windows_nt::directory_access(),
        aiperf_core::fsio::windows_nt::FILE_OPEN,
        aiperf_core::fsio::windows_nt::FILE_DIRECTORY_FILE,
        aiperf_core::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    aiperf_core::fsio::windows_nt::ensure_kind(&source, true)?;
    aiperf_core::fsio::windows_nt::rename_no_replace(&source, &parent, name)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "ios", windows)))]
fn rename_noreplace(_source: &Path, _target: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-replace directory publication is unsupported on this platform",
    ))
}

struct StagingCleanup(Option<PathBuf>);

impl Drop for StagingCleanup {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_dir_all(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aggregate() -> ConfidenceAggregate {
        ConfidenceAggregate {
            dataset_provenance: None,

            submission: None,

            num_runs: 3,
            num_successful_runs: 2,
            failed_runs: vec![FailedTrial {
                label: "run_0002".to_owned(),
                error: Some("connection refused".to_owned()),
            }],
            confidence_level: 0.95,
            run_labels: vec!["run_0001".to_owned(), "run_0003".to_owned()],
            single_run: false,
            cooldown_seconds: 0.5,
            metrics: std::collections::BTreeMap::from([
                (
                    "negative_avg".to_owned(),
                    ConfidenceMetric {
                        mean: AggregateNumber::Finite(-2.0),
                        std: AggregateNumber::Unavailable,
                        min: AggregateNumber::Finite(-2.0),
                        max: AggregateNumber::Finite(-2.0),
                        cv: AggregateNumber::NegativeInfinity,
                        se: AggregateNumber::Unavailable,
                        ci_low: AggregateNumber::Unavailable,
                        ci_high: AggregateNumber::Unavailable,
                        t_critical: AggregateNumber::Unavailable,
                        unit: "ms".to_owned(),
                    },
                ),
                (
                    "request_latency_avg".to_owned(),
                    ConfidenceMetric {
                        mean: AggregateNumber::Finite(2.0),
                        std: AggregateNumber::Finite(1.0),
                        min: AggregateNumber::Finite(1.0),
                        max: AggregateNumber::Finite(3.0),
                        cv: AggregateNumber::PositiveInfinity,
                        se: AggregateNumber::Finite(0.577_350_269),
                        ci_low: AggregateNumber::Finite(-0.484_137_7),
                        ci_high: AggregateNumber::Finite(4.484_137_7),
                        t_critical: AggregateNumber::Finite(4.302_652_73),
                        unit: "ms".to_owned(),
                    },
                ),
            ]),
        }
    }

    #[test]
    fn csv_run_labels_quote_an_apostrophe_the_python_way() {
        // The Run Labels cell is a CPython `repr(list[str])`.
        let labels = vec!["it's".to_owned(), "plain".to_owned()];
        assert_eq!(str_list_repr(&labels), r#"["it's", 'plain']"#);

        let mut aggregate = aggregate();
        aggregate.run_labels = labels;
        let csv = String::from_utf8(render_confidence_csv(&aggregate).unwrap()).unwrap();
        // The cell holds a comma, so the CSV writer quotes it and doubles the
        // inner quotes; assert the escaped form the oracle writes.
        assert!(
            csv.contains(r#""[""it's"", 'plain']""#),
            "Run Labels cell did not use CPython repr: {csv}"
        );
    }

    #[test]
    fn json_preserves_unavailable_and_infinity_as_null() {
        let value: Value =
            serde_json::from_slice(&render_confidence_json(&aggregate()).expect("JSON renders"))
                .expect("valid JSON");
        assert_eq!(value["schema_version"], "1.0");
        assert_eq!(value["aiperf_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(value["metadata"]["num_profile_runs"], 3);
        assert_eq!(value["metrics"]["negative_avg"]["std"], Value::Null);
        assert_eq!(value["metrics"]["request_latency_avg"]["cv"], Value::Null);
    }

    #[test]
    fn csv_distinguishes_unavailable_from_infinity() {
        let csv = String::from_utf8(render_confidence_csv(&aggregate()).expect("CSV renders"))
            .expect("UTF-8");
        assert!(
            csv.starts_with("metric,mean,std,min,max,cv,se,ci_low,ci_high,t_critical,unit\r\n")
        );
        assert!(csv.contains("negative_avg,-2.00,,-2.00,-2.00,-inf,,,,,ms\r\n"));
        assert!(csv.contains(
            "request_latency_avg,2.00,1.00,1.00,3.00,inf,0.5774,-0.48,4.48,4.3027,ms\r\n"
        ));
        assert!(csv.contains("\r\nAggregation Type,confidence\r\n"));
    }

    #[test]
    fn csv_metadata_renders_floats_and_bools_the_python_way() {
        // The oracle writes each metadata value through Python `str()`: a
        // float keeps its trailing `.0` and a bool is `True`. Rust's `Display`
        // would emit `0` and `true`, so the cells must route through the
        // CPython-compatible renderers (probed against CPython 3.12:
        // `csv.writer` renders `0.0` as `0.0` and `True` as `True`).
        let mut aggregate = aggregate();
        aggregate.cooldown_seconds = 0.0;
        aggregate.confidence_level = 0.95;
        aggregate.single_run = true;
        aggregate.num_runs = 2;
        aggregate.num_successful_runs = 1;
        aggregate.run_labels = vec!["run_0001".to_owned()];

        let csv = String::from_utf8(render_confidence_csv(&aggregate).expect("CSV renders"))
            .expect("UTF-8");
        assert!(csv.contains("\r\nConfidence Level,0.95\r\n"), "{csv}");
        assert!(csv.contains("\r\nSingle Run,True\r\n"), "{csv}");
        assert!(csv.contains("\r\nCooldown Seconds,0.0\r\n"), "{csv}");
        assert!(!csv.contains("\r\nCooldown Seconds,0\r\n"), "{csv}");
    }

    #[test]
    fn pair_publication_is_atomic_and_refuses_an_existing_generation() {
        let root = tempfile::tempdir().expect("temporary artifact root");
        let paths = write_confidence_pair(root.path(), &aggregate()).expect("publish pair");
        assert!(paths.json.is_file());
        assert!(paths.csv.is_file());
        let second = write_confidence_pair(root.path(), &aggregate()).expect_err("no overwrite");
        assert!(second.to_string().contains("refuse to replace"));
    }

    #[test]
    fn pair_publication_at_uses_the_exact_requested_directory() {
        let root = tempfile::tempdir().expect("temporary artifact root");
        let parent = root.path().join("aggregate");
        fs::create_dir(&parent).expect("create aggregate parent");
        let final_directory = parent.join("variation-0001");

        let paths = write_confidence_pair_at(&final_directory, &aggregate()).expect("publish pair");

        assert_eq!(paths.directory, final_directory);
        assert!(paths.json.is_file());
        assert!(paths.csv.is_file());
        assert!(!paths.directory.join(AGGREGATE_DIRECTORY).exists());
        let second =
            write_confidence_pair_at(&paths.directory, &aggregate()).expect_err("no overwrite");
        assert!(second.to_string().contains("refuse to replace"));
    }

    #[test]
    fn staging_failure_publishes_neither_file_nor_directory() {
        let root = tempfile::tempdir().expect("temporary artifact root");
        write_confidence_pair_inner(root.path(), &aggregate(), true).expect_err("injected failure");
        assert!(!root.path().join(AGGREGATE_DIRECTORY).exists());
        assert_eq!(fs::read_dir(root.path()).expect("list root").count(), 0);
    }
}
