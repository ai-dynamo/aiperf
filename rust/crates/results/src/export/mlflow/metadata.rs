// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Atomic metadata handoff between live streaming, final export, and plot upload.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::export::mlflow::MlflowRunIdentity;

pub(crate) const METADATA_FILE_NAME: &str = "mlflow_export.json";

/// Persisted identity and final export facts for one native MLflow run.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct MlflowExportMetadata {
    pub(crate) tracking_uri: String,
    pub(crate) experiment: String,
    pub(crate) run_id: String,
    pub(crate) run_name: String,
    pub(crate) benchmark_id: Option<String>,
    pub(crate) parent_run_id: Option<String>,
    pub(crate) artifact_uri: String,
    pub(crate) live_streaming: bool,
    pub(crate) stream_started_at_ns: Option<u64>,
    pub(crate) exported_at_ns: Option<u64>,
    #[serde(default)]
    pub(crate) metric_keys: Vec<String>,
    #[serde(default)]
    pub(crate) param_keys: Vec<String>,
    #[serde(default)]
    pub(crate) tag_keys: Vec<String>,
    #[serde(default)]
    pub(crate) uploaded_artifacts: Vec<String>,
    #[serde(default)]
    pub(crate) reused_live_run: bool,
}

impl MlflowExportMetadata {
    pub(crate) fn live(
        tracking_uri: &str,
        benchmark_id: Option<String>,
        identity: &MlflowRunIdentity,
        stream_started_at_ns: u64,
    ) -> Self {
        Self {
            tracking_uri: redact_tracking_uri(tracking_uri),
            experiment: identity.experiment.clone(),
            run_id: identity.run_id.clone(),
            run_name: identity.run_name.clone(),
            benchmark_id,
            parent_run_id: identity.parent_run_id.clone(),
            artifact_uri: redact_tracking_uri(&identity.artifact_uri),
            live_streaming: true,
            stream_started_at_ns: Some(stream_started_at_ns),
            exported_at_ns: None,
            metric_keys: Vec::new(),
            param_keys: Vec::new(),
            tag_keys: Vec::new(),
            uploaded_artifacts: Vec::new(),
            reused_live_run: false,
        }
    }

    pub(crate) fn is_compatible(
        &self,
        tracking_uri: &str,
        experiment: &str,
        benchmark_id: Option<&str>,
    ) -> bool {
        self.live_streaming
            && !self.run_id.is_empty()
            && self.experiment == experiment
            && self.benchmark_id.as_deref() == benchmark_id
            && normalize_tracking_uri(&self.tracking_uri)
                == normalize_tracking_uri(&redact_tracking_uri(tracking_uri))
    }

    pub(crate) fn identity(&self) -> MlflowRunIdentity {
        MlflowRunIdentity {
            experiment: self.experiment.clone(),
            run_id: self.run_id.clone(),
            run_name: self.run_name.clone(),
            parent_run_id: self.parent_run_id.clone(),
            artifact_uri: self.artifact_uri.clone(),
        }
    }
}

pub(crate) fn metadata_path(artifact_dir: &Path) -> PathBuf {
    artifact_dir.join(METADATA_FILE_NAME)
}

pub(crate) fn load(artifact_dir: &Path) -> Option<MlflowExportMetadata> {
    let path = metadata_path(artifact_dir);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
        Err(error) => {
            tracing::warn!(path = %path.display(), "failed to read MLflow metadata: {error}");
            return None;
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(metadata) => Some(metadata),
        Err(error) => {
            tracing::warn!(path = %path.display(), "ignoring malformed MLflow metadata: {error}");
            None
        }
    }
}

pub(crate) fn write_atomic(
    artifact_dir: &Path,
    metadata: &MlflowExportMetadata,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(artifact_dir)?;
    let path = metadata_path(artifact_dir);
    let bytes = serde_json::to_vec_pretty(metadata)?;
    let (temporary_name, file) =
        aiperf_core::fsio::staging_name::create_staged(METADATA_FILE_NAME, |name| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(artifact_dir.join(name))
        })?;
    let temporary = artifact_dir.join(temporary_name);
    let result = (|| -> anyhow::Result<()> {
        use std::io::Write as _;

        // Moved in so the handle closes before the failure cleanup unlinks it.
        let mut file = file;
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        std::fs::rename(&temporary, &path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Redact tracking and artifact URIs with the canonical URL owner, including
/// scheme-less userinfo and encoded sensitive query-parameter names.
///
/// A local FileStore location (`is_local_filesystem_location`) carries
/// no userinfo credential and keeps its path bytes stable, as core's
/// `redact_dataset_path` keeps local paths: its `@` is a path character, and
/// the scheme-less userinfo heuristic would otherwise replace the path prefix
/// with the redaction marker. A `file:` URI still has its query credentials
/// redacted, including the single-slash form with no `://` authority marker.
pub(crate) fn redact_tracking_uri(tracking_uri: &str) -> String {
    if is_local_filesystem_location(tracking_uri) {
        if tracking_uri
            .get(..5)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("file:"))
            && let Some((path, query)) = tracking_uri.split_once('?')
        {
            return format!(
                "{path}?{}",
                aiperf_core::model::exchange::redact::redact_query_string(query)
            );
        }
        return tracking_uri.to_owned();
    }
    aiperf_core::model::exchange::redact::redact_url(tracking_uri)
}

/// Whether `uri` is provably a local filesystem location rather than a URL.
///
/// Only a value without `://` qualifies, so every scheme-qualified URI,
/// `file://` included, still passes through the canonical URL redactor. The
/// recognised forms are a rooted path (`/`, `\`), a dot- or home-relative path
/// (`./`, `../`, `~/` and their backslash spellings), a drive-letter path
/// (`C:/`, `C:\`) and a `file:` URI. Any other scheme-less value keeps the
/// bare `user:password@host` pass, so a credential URL whose scheme was
/// omitted still fails closed.
fn is_local_filesystem_location(uri: &str) -> bool {
    if uri.contains("://") {
        return false;
    }
    let bytes = uri.as_bytes();
    let has_drive_prefix = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\');
    has_drive_prefix
        || uri
            .get(..5)
            .is_some_and(|scheme| scheme.eq_ignore_ascii_case("file:"))
        || ["/", "\\", "./", "../", ".\\", "..\\", "~/", "~\\"]
            .iter()
            .any(|prefix| uri.starts_with(*prefix))
}

/// Match backend artifact identity while excluding credential values that
/// metadata cannot retain.
pub(crate) fn artifact_uri_matches(left: &str, right: &str) -> bool {
    redact_tracking_uri(left) == redact_tracking_uri(right)
}

fn normalize_tracking_uri(tracking_uri: &str) -> String {
    let Ok(mut parsed) = url::Url::parse(tracking_uri) else {
        return tracking_uri.trim_end_matches('/').to_string();
    };
    let path = parsed.path().trim_end_matches('/').to_string();
    parsed.set_path(if path.is_empty() { "/" } else { &path });
    parsed.to_string().trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::fsio::staging_name::{
        MAX_STAGING_ATTEMPTS, force_ordinals_from, is_staging_name, staging_name,
    };
    #[cfg(unix)]
    use std::sync::{Arc, Barrier};

    fn metadata(run_id: &str) -> MlflowExportMetadata {
        MlflowExportMetadata::live(
            "http://tracking.invalid",
            None,
            &MlflowRunIdentity {
                experiment: "experiment".to_owned(),
                run_id: run_id.to_owned(),
                run_name: "run".to_owned(),
                parent_run_id: None,
                artifact_uri: "mlflow-artifacts:/1/run".to_owned(),
            },
            1,
        )
    }

    fn staged_names(directory: &Path) -> Vec<String> {
        std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| is_staging_name(name, METADATA_FILE_NAME))
            .collect()
    }

    #[test]
    fn tracking_uri_redaction_uses_core_for_bare_userinfo_and_query_parameters() {
        let bare = redact_tracking_uri("user:pass@host:5000");
        assert_eq!(bare, "<redacted>@host:5000");
        assert!(!bare.contains("pass"), "bare password leaked: {bare}");

        let with_query =
            redact_tracking_uri("user:pass@host:5000?api_key=query-canary&view=full#fragment");
        assert_eq!(
            with_query,
            "<redacted>@host:5000?api_key=<redacted>&view=full#fragment"
        );
        assert!(
            !with_query.contains("query-canary"),
            "query credential leaked: {with_query}"
        );
        for (uri, expected) in [
            (
                "file:/tmp/store?api_key=query-canary&view=full#fragment",
                "file:/tmp/store?api_key=<redacted>&view=full#fragment",
            ),
            (
                "file:///tmp/store?api_key=query-canary&view=full#fragment",
                "file:///tmp/store?api_key=<redacted>&view=full#fragment",
            ),
        ] {
            let redacted = redact_tracking_uri(uri);
            assert_eq!(redacted, expected);
            assert!(!redacted.contains("query-canary"));
        }
    }

    /// A FileStore location whose path contains `:` before `@` is not bare
    /// userinfo: rooted, relative, drive-letter and `file:` locations keep
    /// their bytes, while a scheme-less credential URL still redacts.
    #[test]
    fn local_filestore_locations_keep_their_path_bytes() {
        for location in [
            "/tmp/a:b/alice@corp.com/store/0/run/artifacts",
            "./mlruns/a:b/alice@corp.com/0/run/artifacts",
            "~/mlruns/a:b/alice@corp.com",
            "C:/Users/a:b/alice@corp.com/mlruns/0/run/artifacts",
            "C:\\Users\\alice@corp.com\\mlruns\\0\\run\\artifacts",
            "\\\\server\\share\\a:b\\alice@corp.com\\mlruns",
            "file:/tmp/a:b/alice@corp.com/store",
            "file:///tmp/a:b/alice@corp.com/store",
        ] {
            assert_eq!(redact_tracking_uri(location), location, "{location}");
        }
        assert_eq!(
            redact_tracking_uri("user:pass@host:5000"),
            "<redacted>@host:5000"
        );
        assert_eq!(
            redact_tracking_uri("file://user:pass@host/store"),
            "file://<redacted>@host/store"
        );
    }

    #[test]
    fn write_atomic_skips_foreign_staged_names_without_touching_them() {
        const START: u64 = 7_000;
        const COLLISIONS: u64 = 3;
        let directory = tempfile::tempdir().unwrap();
        for ordinal in START..START + COLLISIONS {
            std::fs::write(
                directory.path().join(staging_name(
                    METADATA_FILE_NAME,
                    std::process::id(),
                    ordinal,
                )),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(START);
        write_atomic(directory.path(), &metadata("run-1")).unwrap();
        // Three occupied candidates were tried, then one free name was claimed.
        assert_eq!(forced.next_ordinal(), START + COLLISIONS + 1);
        drop(forced);
        assert_eq!(load(directory.path()).unwrap().run_id, "run-1");
        let mut staged = staged_names(directory.path());
        staged.sort();
        assert_eq!(
            staged.len() as u64,
            COLLISIONS,
            "the winner was renamed away"
        );
        for name in staged {
            assert_eq!(
                std::fs::read(directory.path().join(name)).unwrap(),
                b"foreign"
            );
        }
    }

    #[test]
    fn write_atomic_reports_exhaustion_and_leaves_no_document() {
        let directory = tempfile::tempdir().unwrap();
        let start = 9_000;
        for ordinal in start..start + u64::from(MAX_STAGING_ATTEMPTS) {
            std::fs::write(
                directory.path().join(staging_name(
                    METADATA_FILE_NAME,
                    std::process::id(),
                    ordinal,
                )),
                b"foreign",
            )
            .unwrap();
        }
        let _forced = force_ordinals_from(start);
        let error = write_atomic(directory.path(), &metadata("run-1")).unwrap_err();
        assert!(
            error.to_string().contains("no free staging name"),
            "{error}"
        );
        assert!(load(directory.path()).is_none());
        assert_eq!(
            staged_names(directory.path()).len() as u32,
            MAX_STAGING_ATTEMPTS
        );
    }

    // Concurrent renames onto one target are only specified on Unix; Windows
    // can refuse a rename over a file another handle is replacing.
    #[cfg(unix)]
    #[test]
    fn concurrent_writers_leave_one_complete_document_and_no_staged_files() {
        const WRITERS: usize = 8;
        let directory = tempfile::tempdir().unwrap();
        let barrier = Arc::new(Barrier::new(WRITERS));
        std::thread::scope(|scope| {
            for writer in 0..WRITERS {
                let barrier = Arc::clone(&barrier);
                let path = directory.path();
                scope.spawn(move || {
                    barrier.wait();
                    for round in 0..16 {
                        write_atomic(path, &metadata(&format!("run-{writer}-{round}"))).unwrap();
                    }
                });
            }
        });
        assert!(load(directory.path()).unwrap().run_id.starts_with("run-"));
        assert!(staged_names(directory.path()).is_empty());
    }
}
