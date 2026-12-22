// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX artifact layout, validation, and bounded publication.
//!
//! InferenceX owns matrix selection, collection, upload, and publication policy.
//! This module owns the run-local artifact contract that the collector consumes:
//! the required raw profile export, deterministic file ordering, paired
//! `agentic_`/`bmk_agentic_` sibling names, and fail-closed filesystem handling.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// The raw sibling prefix used by the InferenceX artifact collector.
pub const RAW_ARTIFACT_PREFIX: &str = "agentic_";
/// The benchmark-result sibling prefix used by the InferenceX collector.
pub const AGGREGATE_ARTIFACT_PREFIX: &str = "bmk_agentic_";
/// Required per-run raw artifact.
pub const PROFILE_EXPORT_JSONL: &str = "profile_export.jsonl";
/// Per-run aggregate input consumed by the InferenceX result processor.
pub const PROFILE_EXPORT_AIPERF_JSON: &str = "profile_export_aiperf.json";
/// Deliberately excluded from the raw upload, matching InferenceX workflows.
pub const INPUTS_JSON: &str = "inputs.json";
/// Deliberately excluded from the raw upload, matching InferenceX workflows.
pub const PROFILE_EXPORT_RAW_JSONL: &str = "profile_export_raw.jsonl";

static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Bounds applied while reading and publishing one run's artifacts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AgentxArtifactLimits {
    /// Maximum number of regular files in one run.
    pub max_files: usize,
    /// Maximum size of any individual file.
    pub max_file_bytes: u64,
    /// Maximum combined size of all regular files.
    pub max_total_bytes: u64,
}

impl Default for AgentxArtifactLimits {
    fn default() -> Self {
        Self {
            max_files: 16_384,
            max_file_bytes: 512 * 1024 * 1024,
            max_total_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// One deterministic file entry in an AgentX manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AgentxArtifactEntry {
    /// Slash-separated path relative to the run artifact root.
    pub path: String,
    /// Exact byte length observed before publication.
    pub bytes: u64,
    /// SHA-256 digest of the exact bytes.
    pub sha256: String,
}

/// Run-local manifest consumed by the external InferenceX collector.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct AgentxArtifactManifest {
    /// Stable schema identifier for this manifest.
    pub schema_version: String,
    /// Scenario label, normally `agentic-coding`.
    pub scenario_type: String,
    /// Typed run provenance supplied by the runtime/provenance owner.
    pub run_info: Value,
    /// Files intentionally omitted from the raw upload.
    pub omitted_from_raw_upload: Vec<String>,
    /// Sorted, bounded file inventory.
    pub files: Vec<AgentxArtifactEntry>,
}

/// Published sibling directories for one result suffix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedAgentxArtifacts {
    /// Raw artifact directory (`agentic_<suffix>`).
    pub raw_directory: PathBuf,
    /// Aggregate artifact directory (`bmk_agentic_<suffix>`).
    pub aggregate_directory: PathBuf,
    /// Manifest written into the raw directory.
    pub manifest: AgentxArtifactManifest,
}

/// Build and validate a run-local manifest without following links.
pub fn build_manifest(
    artifact_dir: &Path,
    scenario_type: impl Into<String>,
    run_info: Value,
    limits: AgentxArtifactLimits,
) -> Result<AgentxArtifactManifest> {
    ensure_directory(artifact_dir, "AgentX artifact root")?;
    let mut files = Vec::new();
    collect_files(artifact_dir, artifact_dir, &mut files, limits)?;
    files.sort_by(|left, right| left.path.cmp(&right.path));
    ensure!(
        files.iter().any(|entry| entry.path == PROFILE_EXPORT_JSONL),
        "AgentX artifacts require {PROFILE_EXPORT_JSONL}"
    );
    Ok(AgentxArtifactManifest {
        schema_version: "agentx-artifacts.v1".to_owned(),
        scenario_type: scenario_type.into(),
        run_info,
        omitted_from_raw_upload: vec![INPUTS_JSON.to_owned(), PROFILE_EXPORT_RAW_JSONL.to_owned()],
        files,
    })
}

/// Validate an InferenceX-style publication root.
///
/// Every `agentic_<suffix>` raw directory must have exactly one matching
/// `bmk_agentic_<suffix>` directory, and vice versa. Both sets are compared
/// deterministically so missing and unexpected siblings fail closed.
pub fn validate_publication_root(root: &Path, limits: AgentxArtifactLimits) -> Result<()> {
    ensure_directory(root, "AgentX publication root")?;
    let mut raw = BTreeSet::new();
    let mut aggregate = BTreeSet::new();
    for entry in fs::read_dir(root).with_context(|| format!("read {}", root.display()))? {
        let entry = entry?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            !metadata.file_type().is_symlink(),
            "AgentX publication contains a symlink: {}",
            path.display()
        );
        if !metadata.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(suffix) = name.strip_prefix(RAW_ARTIFACT_PREFIX) {
            ensure!(!suffix.is_empty(), "raw AgentX artifact suffix is empty");
            raw.insert(suffix.to_owned());
            let run_info = Value::Null;
            build_manifest(&path, "agentic-coding", run_info, limits)?;
        } else if let Some(suffix) = name.strip_prefix(AGGREGATE_ARTIFACT_PREFIX) {
            ensure!(
                !suffix.is_empty(),
                "aggregate AgentX artifact suffix is empty"
            );
            aggregate.insert(suffix.to_owned());
            validate_aggregate_directory(&path, limits)?;
        }
    }
    ensure!(
        raw == aggregate,
        "AgentX raw/aggregate sibling mismatch: raw={raw:?}, aggregate={aggregate:?}"
    );
    Ok(())
}

/// Publish one run into the paired InferenceX sibling layout.
///
/// The source is read with `O_NOFOLLOW` on Unix, staged in private directories,
/// then each fresh sibling is atomically installed with no-replace semantics.
/// Existing output is never overwritten.
pub fn publish_agentx_artifacts(
    source_dir: &Path,
    destination_root: &Path,
    suffix: &str,
    run_info: Value,
    limits: AgentxArtifactLimits,
) -> Result<PublishedAgentxArtifacts> {
    validate_suffix(suffix)?;
    ensure_directory(destination_root, "AgentX publication root")?;
    let manifest = build_manifest(source_dir, "agentic-coding", run_info, limits)?;
    let source_aggregate = source_dir.join(PROFILE_EXPORT_AIPERF_JSON);
    let aggregate_bytes = read_bounded_regular(&source_aggregate, limits.max_file_bytes)
        .with_context(|| format!("read required {PROFILE_EXPORT_AIPERF_JSON}"))?;

    let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let staging_root =
        destination_root.join(format!(".agentx-staging-{}-{sequence}", std::process::id()));
    create_fresh_directory(&staging_root)?;
    let staging_raw = staging_root.join(format!("{RAW_ARTIFACT_PREFIX}{suffix}"));
    let staging_aggregate = staging_root.join(format!("{AGGREGATE_ARTIFACT_PREFIX}{suffix}"));
    create_fresh_directory(&staging_raw)?;
    create_fresh_directory(&staging_aggregate)?;

    let result = (|| -> Result<()> {
        for entry in &manifest.files {
            if is_omitted_raw_upload_name(&entry.path) {
                continue;
            }
            copy_bounded_nofollow(
                &source_dir.join(&entry.path),
                &staging_raw.join(&entry.path),
                limits.max_file_bytes,
            )?;
        }
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
        write_fresh_file(&staging_raw.join("agentx_manifest.json"), &manifest_bytes)?;
        write_fresh_file(
            &staging_aggregate.join(format!("{suffix}.json")),
            &aggregate_bytes,
        )?;
        sync_tree(&staging_root)?;

        let raw_directory = destination_root.join(format!("{RAW_ARTIFACT_PREFIX}{suffix}"));
        let aggregate_directory =
            destination_root.join(format!("{AGGREGATE_ARTIFACT_PREFIX}{suffix}"));
        ensure!(
            fs::symlink_metadata(&raw_directory).is_err()
                && fs::symlink_metadata(&aggregate_directory).is_err(),
            "AgentX publication already exists for suffix {suffix}"
        );
        rename_noreplace(&staging_raw, &raw_directory)?;
        rename_noreplace(&staging_aggregate, &aggregate_directory)?;
        sync_directory(destination_root)?;
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_dir_all(&staging_root);
    } else {
        let _ = fs::remove_dir(&staging_root);
    }
    result?;
    Ok(PublishedAgentxArtifacts {
        raw_directory: destination_root.join(format!("{RAW_ARTIFACT_PREFIX}{suffix}")),
        aggregate_directory: destination_root.join(format!("{AGGREGATE_ARTIFACT_PREFIX}{suffix}")),
        manifest,
    })
}

fn validate_aggregate_directory(directory: &Path, limits: AgentxArtifactLimits) -> Result<()> {
    let mut json_count = 0usize;
    let mut files = Vec::new();
    collect_files(directory, directory, &mut files, limits)?;
    for entry in files {
        if entry.path.ends_with(".json") {
            let bytes = read_bounded_regular(&directory.join(&entry.path), limits.max_file_bytes)?;
            let _: Value = serde_json::from_slice(&bytes)
                .with_context(|| format!("invalid aggregate JSON {}", entry.path))?;
            json_count += 1;
        }
    }
    ensure!(
        json_count > 0,
        "AgentX aggregate directory has no JSON result: {}",
        directory.display()
    );
    Ok(())
}

fn collect_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<AgentxArtifactEntry>,
    limits: AgentxArtifactLimits,
) -> Result<()> {
    for entry in fs::read_dir(directory).with_context(|| format!("read {}", directory.display()))? {
        let entry = entry?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)?;
        ensure!(
            !metadata.file_type().is_symlink(),
            "AgentX artifact tree contains a symlink: {}",
            path.display()
        );
        if metadata.is_dir() {
            collect_files(root, &path, files, limits)?;
        } else if metadata.is_file() {
            ensure!(
                files.len() < limits.max_files,
                "AgentX artifact file count exceeds {}",
                limits.max_files
            );
            let relative = path
                .strip_prefix(root)
                .context("artifact path escaped its root")?
                .to_string_lossy()
                .replace('\\', "/");
            let bytes = read_bounded_regular(&path, limits.max_file_bytes)?;
            let total = files.iter().map(|entry| entry.bytes).sum::<u64>();
            ensure!(
                total.saturating_add(bytes.len() as u64) <= limits.max_total_bytes,
                "AgentX artifact bytes exceed {}",
                limits.max_total_bytes
            );
            let mut digest = Sha256::new();
            digest.update(&bytes);
            files.push(AgentxArtifactEntry {
                path: relative,
                bytes: bytes.len() as u64,
                sha256: format!("{:x}", digest.finalize()),
            });
        } else {
            bail!(
                "AgentX artifact is not a regular file or directory: {}",
                path.display()
            );
        }
    }
    Ok(())
}

fn read_bounded_regular(path: &Path, limit: u64) -> Result<Vec<u8>> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, limit).map_err(|error| match error {
        BoundedReadError::Open(error) if error.kind() == std::io::ErrorKind::InvalidData => {
            anyhow::anyhow!(
                "AgentX artifact is not a regular non-symlink file: {}",
                path.display()
            )
        }
        BoundedReadError::Open(error) => {
            anyhow::Error::new(error).context(format!("inspect artifact {}", path.display()))
        }
        BoundedReadError::TooLarge { .. } => {
            anyhow::anyhow!("AgentX artifact exceeds {limit} bytes: {}", path.display())
        }
        BoundedReadError::SizeChanged => anyhow::anyhow!(
            "AgentX artifact changed size while being read: {}",
            path.display()
        ),
        BoundedReadError::Metadata(error) | BoundedReadError::Read(error) => error.into(),
    })
}

fn copy_bounded_nofollow(source: &Path, destination: &Path, limit: u64) -> Result<()> {
    let bytes = read_bounded_regular(source, limit)?;
    if let Some(parent) = destination.parent() {
        create_directory_chain(parent)?;
    }
    write_fresh_file(destination, &bytes)
}

fn write_fresh_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_CLOEXEC | libc::O_NOFOLLOW);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn create_directory_chain(path: &Path) -> Result<()> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) => ensure!(
                !metadata.file_type().is_symlink() && metadata.is_dir(),
                "AgentX publication path is not a directory: {}",
                current.display()
            ),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => fs::create_dir(&current)?,
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

fn create_fresh_directory(path: &Path) -> Result<()> {
    ensure!(
        fs::symlink_metadata(path).is_err(),
        "path already exists: {}",
        path.display()
    );
    if let Some(parent) = path.parent() {
        create_directory_chain(parent)?;
    }
    fs::create_dir(path)?;
    Ok(())
}

fn ensure_directory(path: &Path, label: &str) -> Result<()> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspect {label} {}", path.display()))?;
    ensure!(
        !metadata.file_type().is_symlink() && metadata.is_dir(),
        "{label} is not a regular directory: {}",
        path.display()
    );
    Ok(())
}

fn is_omitted_raw_upload_name(path: &str) -> bool {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name == INPUTS_JSON || name == PROFILE_EXPORT_RAW_JSONL)
}

fn validate_suffix(suffix: &str) -> Result<()> {
    ensure!(!suffix.is_empty(), "AgentX artifact suffix is empty");
    ensure!(
        suffix
            .chars()
            .all(|character| character.is_ascii_alphanumeric()
                || matches!(character, '-' | '_' | '.')),
        "AgentX artifact suffix contains unsafe characters"
    );
    Ok(())
}

fn sync_tree(path: &Path) -> Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let metadata = fs::symlink_metadata(entry.path())?;
        if metadata.is_dir() {
            sync_tree(&entry.path())?;
        } else if metadata.is_file() {
            File::open(entry.path())?.sync_all()?;
        }
    }
    sync_directory(path)
}

fn sync_directory(path: &Path) -> Result<()> {
    File::open(path)?.sync_all().map_err(Into::into)
}

#[cfg(target_os = "linux")]
fn rename_noreplace(source: &Path, target: &Path) -> Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::AsRawFd;
    let source_parent = source.parent().context("staging source has no parent")?;
    let target_parent = target
        .parent()
        .context("publication target has no parent")?;
    let source_parent_file = File::open(source_parent)?;
    let target_parent_file = File::open(target_parent)?;
    let source_name = CString::new(
        source
            .file_name()
            .context("staging source has no name")?
            .as_bytes(),
    )?;
    let target_name = CString::new(
        target
            .file_name()
            .context("publication target has no name")?
            .as_bytes(),
    )?;
    let result = unsafe {
        libc::renameat2(
            source_parent_file.as_raw_fd(),
            source_name.as_ptr(),
            target_parent_file.as_raw_fd(),
            target_name.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        let error = std::io::Error::last_os_error();
        // Both published entries are directories, so there is no `linkat`
        // fallback and the refusal has to be actionable rather than a bare
        // EINVAL.
        if aiperf_core::fsio::artifact_file::is_noreplace_unsupported(&error) {
            return Err(
                aiperf_core::fsio::artifact_file::no_replace_directory_unsupported(target, &error)
                    .into(),
            );
        }
        Err(error.into())
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn rename_noreplace(source: &Path, target: &Path) -> Result<()> {
    ensure!(
        fs::symlink_metadata(target).is_err(),
        "publication target exists: {}",
        target.display()
    );
    fs::rename(source, target)?;
    Ok(())
}

#[cfg(not(unix))]
fn rename_noreplace(source: &Path, target: &Path) -> Result<()> {
    ensure!(
        fs::symlink_metadata(target).is_err(),
        "publication target exists: {}",
        target.display()
    );
    fs::rename(source, target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::report::agentx_provenance::{
        AgentxDatasetProvenance, AgentxProvenance, AgentxReplayProvenance, AgentxTimeoutProvenance,
        AgentxTimingProvenance, INFERENCEX_AGENTX_SCENARIO,
    };
    use tempfile::tempdir;

    fn limits() -> AgentxArtifactLimits {
        AgentxArtifactLimits {
            max_files: 16,
            max_file_bytes: 1024,
            max_total_bytes: 4096,
        }
    }

    fn source(root: &Path) {
        fs::write(root.join(PROFILE_EXPORT_JSONL), b"{\"request\":1}\n").unwrap();
        fs::write(
            root.join(PROFILE_EXPORT_AIPERF_JSON),
            br#"{"scenario_type":"agentic-coding"}"#,
        )
        .unwrap();
        fs::write(root.join(INPUTS_JSON), b"secret request payload").unwrap();
        fs::write(root.join(PROFILE_EXPORT_RAW_JSONL), b"raw private rows").unwrap();
        fs::create_dir(root.join("plots")).unwrap();
        fs::write(root.join("plots/latency.json"), b"{}").unwrap();
    }

    #[test]
    fn manifest_is_sorted_and_records_omissions() {
        let dir = tempdir().unwrap();
        source(dir.path());
        let manifest = build_manifest(dir.path(), "agentic-coding", Value::Null, limits()).unwrap();
        let paths: Vec<_> = manifest
            .files
            .iter()
            .map(|entry| entry.path.as_str())
            .collect();
        assert_eq!(
            paths,
            vec![
                "inputs.json",
                "plots/latency.json",
                "profile_export.jsonl",
                "profile_export_aiperf.json",
                "profile_export_raw.jsonl"
            ]
        );
        assert_eq!(
            manifest.omitted_from_raw_upload,
            vec![INPUTS_JSON, PROFILE_EXPORT_RAW_JSONL]
        );
    }

    #[test]
    fn publication_pairs_siblings_and_excludes_private_uploads() {
        let source_dir = tempdir().unwrap();
        source(source_dir.path());
        let destination = tempdir().unwrap();
        let published = publish_agentx_artifacts(
            source_dir.path(),
            destination.path(),
            "smoke-conc4",
            serde_json::json!({"mode":"native"}),
            limits(),
        )
        .unwrap();
        assert!(published.raw_directory.join(PROFILE_EXPORT_JSONL).is_file());
        assert!(!published.raw_directory.join(INPUTS_JSON).exists());
        assert!(
            !published
                .raw_directory
                .join(PROFILE_EXPORT_RAW_JSONL)
                .exists()
        );
        assert!(
            published
                .aggregate_directory
                .join("smoke-conc4.json")
                .is_file()
        );
        validate_publication_root(destination.path(), limits()).unwrap();
    }

    #[test]
    fn publication_refuses_replacement() {
        let source_dir = tempdir().unwrap();
        source(source_dir.path());
        let destination = tempdir().unwrap();
        publish_agentx_artifacts(
            source_dir.path(),
            destination.path(),
            "same",
            Value::Null,
            limits(),
        )
        .unwrap();
        assert!(
            publish_agentx_artifacts(
                source_dir.path(),
                destination.path(),
                "same",
                Value::Null,
                limits()
            )
            .is_err()
        );
    }

    #[test]
    fn published_manifest_round_trips_typed_provenance() {
        let source_dir = tempdir().unwrap();
        source(source_dir.path());
        let provenance = AgentxProvenance::new(
            INFERENCEX_AGENTX_SCENARIO,
            None,
            vec!["coverage_outcome_unavailable".to_owned()],
            AgentxDatasetProvenance {
                source_type: "public".to_owned(),
                alias: Some("semianalysis_cc_traces_weka_062126".to_owned()),
                loader: Some("weka_trace".to_owned()),
                hf_dataset: Some("semianalysisai/cc-traces-weka-062126".to_owned()),
                hf_subset: Some("default".to_owned()),
                hf_split: Some("train".to_owned()),
                hf_revision: Some("pinned-revision".to_owned()),
                variant: Some("full_context".to_owned()),
                entries_requested: Some(393),
                entries_actual: Some(393),
                distinct_traces: Some(393),
                max_context_length: Some(262_144),
                sampling_strategy: Some("sequential".to_owned()),
                sampler: Some("sequential".to_owned()),
                allow_dataset_wrap: Some(false),
                dataset_wrap_used: Some(false),
                filter_identity: Some("max_context_length:262144".to_owned()),
                context_mode: Some("deltas_without_responses".to_owned()),
                tool_shaped_messages: Some(true),
                fork_parent_messages: Some(true),
            },
            AgentxReplayProvenance {
                assistant_response_mode: "recorded".to_owned(),
                execution_variant: "canonical".to_owned(),
                cache_bust_target: Some("first_turn_prefix".to_owned()),
            },
            AgentxTimingProvenance {
                execution_mode: "agentic_replay".to_owned(),
                random_seed: Some(7),
                trajectory_start_min_ratio: Some(0.0),
                trajectory_start_max_ratio: Some(1.0),
                system_idle_gap_cap_seconds: Some(10.0),
                profile_duration_seconds: Some(1800.0),
                agentic_cache_warmup_duration_seconds: Some(30.0),
                warmup_requests_per_lane: Some(10),
                agentic_warmup_grace_period_seconds: Some(5.0),
            },
            AgentxTimeoutProvenance {
                request_timeout_seconds: Some(21_600.0),
                dataset_timeout_seconds: Some(300.0),
                profile_timeout_seconds: Some(1800.0),
                allocation_timeout_seconds: Some(3600.0),
            },
            Some("aiperf profile --scenario inferencex-agentx-mvp".to_owned()),
            "sha256:config".to_owned(),
            Some("B200".to_owned()),
            Some("remote".to_owned()),
            Some("registry/image@sha256:abc".to_owned()),
        )
        .with_identity(
            vec!["model-a".to_owned(), "model-b".to_owned()],
            Some("frontend=remote;tp=2".to_owned()),
            Some(4),
            Some(2),
            Some(8),
        );
        let destination = tempdir().unwrap();
        let published = publish_agentx_artifacts(
            source_dir.path(),
            destination.path(),
            "typed-conc4",
            provenance.to_run_info(),
            limits(),
        )
        .unwrap();
        let manifest_bytes =
            fs::read(published.raw_directory.join("agentx_manifest.json")).unwrap();
        let manifest: AgentxArtifactManifest = serde_json::from_slice(&manifest_bytes).unwrap();
        let decoded = AgentxProvenance::from_run_info(&manifest.run_info).unwrap();
        assert_eq!(decoded, provenance);
        assert_eq!(decoded.dataset.entries_actual, Some(393));
        assert_eq!(decoded.dataset.dataset_wrap_used, Some(false));
        assert_eq!(decoded.replay.execution_variant, "canonical");
        assert_eq!(
            decoded.native_submission_invalid_reasons,
            vec!["coverage_outcome_unavailable"]
        );
        assert_eq!(decoded.models, vec!["model-a", "model-b"]);
        assert_eq!(decoded.topology.as_deref(), Some("frontend=remote;tp=2"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_is_rejected_before_publication() {
        use std::os::unix::fs::symlink;
        let source_dir = tempdir().unwrap();
        source(source_dir.path());
        let outside = tempdir().unwrap();
        fs::write(outside.path().join("secret"), b"secret").unwrap();
        symlink(
            outside.path().join("secret"),
            source_dir.path().join("linked.json"),
        )
        .unwrap();
        let destination = tempdir().unwrap();
        assert!(
            publish_agentx_artifacts(
                source_dir.path(),
                destination.path(),
                "symlink",
                Value::Null,
                limits()
            )
            .is_err()
        );
    }

    #[test]
    fn bounds_are_enforced() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join(PROFILE_EXPORT_JSONL), vec![b'x'; 32]).unwrap();
        fs::write(dir.path().join(PROFILE_EXPORT_AIPERF_JSON), b"{}").unwrap();
        let tight = AgentxArtifactLimits {
            max_file_bytes: 8,
            ..limits()
        };
        assert!(build_manifest(dir.path(), "agentic-coding", Value::Null, tight).is_err());
    }
}
