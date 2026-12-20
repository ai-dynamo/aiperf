// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, create-new report bundles; evidence is opaque and never a measurement.

use std::path::{Path, PathBuf};

use super::{ArtifactPublication, EmbedError, EngineEvidence};

// A bundle has at most three artifacts. Refuse before publication rather than
// silently truncating a report or the host's opaque evidence.
const MAX_BUNDLE_BYTES: usize = 16 * 1024 * 1024;

fn refused(reason: &'static str) -> EmbedError {
    EmbedError::Execution(Box::new(std::io::Error::other(reason)))
}

/// Refuse with the caller's static reason while keeping the underlying
/// failure's own message, so an `fsio` staged-directory or install failure is
/// not reduced to one opaque string.
///
/// This does **not** preserve an `io::ErrorKind`: the error it wraps is not an
/// `io::Error`. Use [`refused_io`] where the kind is available.
fn refused_with(reason: &'static str, error: impl std::fmt::Display) -> EmbedError {
    EmbedError::Execution(Box::new(std::io::Error::other(format!(
        "{reason}: {error}"
    ))))
}

/// Refuse while preserving an `io::Error`'s kind and message, so "no space
/// left", "permission denied" and "already exists" stay distinguishable.
fn refused_io(reason: &'static str, error: std::io::Error) -> EmbedError {
    EmbedError::Execution(Box::new(std::io::Error::new(
        error.kind(),
        format!("{reason}: {error}"),
    )))
}

/// Keep the original publication failure and the rollback refusal together.
#[derive(Debug)]
struct ArtifactCleanupError {
    primary: EmbedError,
    rollback: aiperf_core::fsio::staged_dir::RollbackError,
    file_cleanup_failed: bool,
}

impl std::fmt::Display for ArtifactCleanupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use aiperf_core::fsio::staged_dir::RollbackError;
        let warning = match &self.rollback {
            RollbackError::NotInstalled if self.file_cleanup_failed => {
                "artifact cleanup failed; private staging may remain"
            }
            RollbackError::NotInstalled => {
                "artifact staging cleanup deferred; private staging may remain; inspect manually"
            }
            RollbackError::Replaced => {
                "artifact destination was substituted; successor was not removed"
            }
            RollbackError::Cleanup(_) | RollbackError::UnverifiableRemoval => {
                "artifact rollback failed; destination may hold an incomplete bundle and private staging may remain; inspect manually or use a fresh destination"
            }
        };
        let primary = std::error::Error::source(&self.primary).unwrap_or(&self.primary);
        write!(
            formatter,
            "{warning}; original failure: {primary}; rollback cause: {}",
            self.rollback
        )?;
        if self.file_cleanup_failed {
            write!(formatter, "; artifact file cleanup also failed")?;
        }
        Ok(())
    }
}

impl std::error::Error for ArtifactCleanupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.primary)
    }
}

pub(super) fn publish(
    dir: &Path,
    failed: bool,
    report: serde_json::Value,
    text: String,
    evidence: Option<&EngineEvidence>,
) -> Result<ArtifactPublication, EmbedError> {
    let prefix = if failed { "failed-" } else { "" };
    let mut remaining = MAX_BUNDLE_BYTES;
    let mut files = Vec::with_capacity(3);
    let encoded = aiperf_core::fsio::raw_json::bounded_json(&report, true, remaining)
        .map_err(|_| refused("report artifact exceeds the 16 MiB bundle limit"))?;
    remaining -= encoded.len();
    files.push((format!("{prefix}report.json"), encoded.into_bytes()));
    if text.len() > remaining {
        return Err(refused("text artifact exceeds the 16 MiB bundle limit"));
    }
    remaining -= text.len();
    files.push((format!("{prefix}report.txt"), text.into_bytes()));
    if let Some(evidence) = evidence {
        // Carry the complete stamp into the separate evidence artifact, but no
        // benchmark records or measurements. Never inspect or merge its body.
        let envelope = serde_json::json!({
            "simulated": true,
            "host": report["host"],
            "stamp": report["stamp"],
            "verdict": report["verdict"],
            "Engine evidence (not benchmark)": {
                "format": evidence.format,
                "body": evidence.body,
            },
        });
        let encoded = aiperf_core::fsio::raw_json::bounded_json(&envelope, true, remaining)
            .map_err(|_| refused("engine evidence exceeds the 16 MiB bundle limit"))?;
        files.push((
            format!("{prefix}engine-evidence.json"),
            encoded.into_bytes(),
        ));
    }
    // Reject symlinks in the supplied path, including ancestor components. The
    // staging owner retains directory custody for all writes and installation.
    if aiperf_core::fsio::path::first_symlink_component(dir).is_some() {
        return Err(refused("artifact path contains a symlink"));
    }
    let mut staged =
        aiperf_core::fsio::staged_dir::StagedDirectory::stage_for(dir).map_err(|error| {
            refused_with("cannot stage report artifacts (parent must exist)", error)
        })?;
    let mut created = Vec::with_capacity(files.len());
    let result = (|| {
        for (name, bytes) in &files {
            let mut file = create_file(staged.held(), name)?;
            let written =
                std::io::Write::write_all(&mut file, bytes).and_then(|()| file.sync_all());
            // Retain the original handle even on a write failure; a fallible
            // clone must not leave a newly-created file outside cleanup custody.
            created.push((name.as_str(), file));
            written.map_err(|error| refused_io("cannot write report artifact", error))?;
        }
        let cleanup_deferred = install(&mut staged, dir)?;
        Ok(ArtifactPublication {
            paths: files.iter().map(|(name, _)| dir.join(name)).collect(),
            cleanup_deferred,
        })
    })();
    match result {
        Ok(paths) => Ok(paths),
        Err(error) => {
            let mut file_cleanup_failed = false;
            for (name, file) in &created {
                file_cleanup_failed |= remove_file(staged.held(), name, file).is_err();
            }
            // Windows applies delete dispositions when the last handle closes.
            drop(created);
            use aiperf_core::fsio::staged_dir::RollbackError;
            // install may fail before OR after the rename; only the custody
            // owner knows which effect happened. Never remove dir by path here.
            match staged.rollback_install() {
                Ok(()) => Err(error),
                Err(RollbackError::NotInstalled) if !file_cleanup_failed && cfg!(not(unix)) => {
                    Err(error)
                }
                Err(rollback) => Err(EmbedError::Execution(Box::new(ArtifactCleanupError {
                    primary: error,
                    rollback,
                    file_cleanup_failed,
                }))),
            }
        }
    }
}

fn install(
    staged: &mut aiperf_core::fsio::staged_dir::StagedDirectory,
    _dir: &Path,
) -> Result<Vec<PathBuf>, EmbedError> {
    let published = staged.install().map_err(|error| {
        refused_with(
            "cannot install report artifacts (destination must be absent)",
            error,
        )
    })?;
    let cleanup_deferred = match published.staging_cleanup {
        aiperf_core::fsio::staged_dir::StagingCleanup::Deferred { observed_path } => {
            vec![observed_path]
        }
        aiperf_core::fsio::staged_dir::StagingCleanup::HandleDeleteRequested => Vec::new(),
    };
    drop(published.directory);
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::unwrap_used,
        reason = "test-util fault injection: a failed obstruction must fail the test loudly"
    )]
    if let Some(fault) = INSTALL_FAULT.take() {
        match fault {
            InstallFault::Error => {}
            InstallFault::ObstructCleanup => {
                let mut file = create_file(staged.held(), "cleanup-obstruction")?;
                std::io::Write::write_all(&mut file, b"force nonempty rollback").unwrap();
            }
            InstallFault::ReplaceDestination => {
                std::fs::rename(_dir, _dir.with_extension("displaced")).unwrap();
                std::fs::create_dir(_dir).unwrap();
                std::fs::write(_dir.join("successor"), b"not ours").unwrap();
            }
        }
        return Err(refused("forced post-install failure"));
    }
    Ok(cleanup_deferred)
}

#[cfg(any(test, feature = "test-util"))]
#[derive(Clone, Copy)]
pub enum InstallFault {
    Error,
    ObstructCleanup,
    ReplaceDestination,
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static INSTALL_FAULT: std::cell::Cell<Option<InstallFault>> = const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-util"))]
pub struct InstallFaultGuard;

#[cfg(any(test, feature = "test-util"))]
impl Drop for InstallFaultGuard {
    fn drop(&mut self) {
        INSTALL_FAULT.set(None);
    }
}

#[cfg(any(test, feature = "test-util"))]
pub fn inject_install_failure(fault: InstallFault) -> InstallFaultGuard {
    INSTALL_FAULT.set(Some(fault));
    InstallFaultGuard
}

#[cfg(unix)]
fn create_file(directory: &std::fs::File, name: &str) -> Result<std::fs::File, EmbedError> {
    aiperf_core::fsio::artifact_file::create_new_file_at(directory, name)
        .map_err(|error| refused_with("cannot create report artifact", error))
}

#[cfg(windows)]
fn create_file(directory: &std::fs::File, name: &str) -> Result<std::fs::File, EmbedError> {
    use aiperf_core::fsio::windows_nt as nt;
    let (file, _) = nt::open_relative(
        directory,
        std::ffi::OsStr::new(name),
        nt::writable_file_access(),
        nt::FILE_CREATE,
        nt::FILE_NON_DIRECTORY_FILE,
        nt::FILE_ATTRIBUTE_NORMAL,
    )
    .map_err(|error| refused_with("cannot create report artifact", error))?;
    nt::ensure_kind(&file, false).map_err(|_| refused("artifact is not a regular file"))?;
    Ok(file)
}

#[cfg(not(any(unix, windows)))]
fn create_file(_: &std::fs::File, _: &str) -> Result<std::fs::File, EmbedError> {
    Err(refused("artifact custody is unavailable on this platform"))
}

#[cfg(unix)]
fn remove_file(directory: &std::fs::File, name: &str, _: &std::fs::File) -> Result<(), EmbedError> {
    aiperf_core::fsio::artifact_file::remove_file_at(directory, name)
        .map_err(|_| refused("cannot clean up artifact file"))
}

#[cfg(windows)]
fn remove_file(_: &std::fs::File, _: &str, file: &std::fs::File) -> Result<(), EmbedError> {
    aiperf_core::fsio::windows_nt::delete(file)
        .map_err(|_| refused("cannot clean up artifact file"))
}

#[cfg(not(any(unix, windows)))]
fn remove_file(_: &std::fs::File, _: &str, _: &std::fs::File) -> Result<(), EmbedError> {
    Err(refused("artifact custody is unavailable on this platform"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::ErrorKind;

    #[test]
    fn cleanup_failure_keeps_both_the_primary_and_rollback_causes() {
        let failure = ArtifactCleanupError {
            primary: refused_io(
                "cannot write report artifact",
                std::io::Error::from(ErrorKind::StorageFull),
            ),
            rollback: aiperf_core::fsio::staged_dir::RollbackError::UnverifiableRemoval,
            file_cleanup_failed: true,
        };
        let text = failure.to_string();
        assert!(text.contains("cannot write report artifact"), "{text}");
        assert!(
            text.contains("inode-conditional removal is unavailable"),
            "{text}"
        );
        assert!(text.contains("file cleanup also failed"), "{text}");
        let primary = std::error::Error::source(&failure).unwrap();
        let io = primary
            .source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap();
        assert_eq!(io.kind(), ErrorKind::StorageFull);
        assert!(matches!(
            failure.rollback,
            aiperf_core::fsio::staged_dir::RollbackError::UnverifiableRemoval
        ));
    }

    #[test]
    fn an_io_refusal_keeps_the_underlying_kind() {
        let error = refused_io(
            "cannot write report artifact",
            std::io::Error::from(ErrorKind::PermissionDenied),
        );
        let EmbedError::Execution(inner) = error else {
            panic!("expected an execution error");
        };
        let io = inner
            .downcast_ref::<std::io::Error>()
            .expect("the refusal wraps the io error");
        assert_eq!(io.kind(), ErrorKind::PermissionDenied);
        assert!(
            io.to_string().contains("cannot write report artifact"),
            "the refusal must still name what failed: {io}"
        );
    }

    #[test]
    fn a_non_io_refusal_keeps_the_underlying_message() {
        let error = refused_with(
            "cannot install report artifacts (destination must be absent)",
            "destination already exists",
        );
        let EmbedError::Execution(inner) = error else {
            panic!("expected an execution error");
        };
        let text = inner.to_string();
        assert!(text.contains("destination must be absent"), "{text}");
        assert!(text.contains("destination already exists"), "{text}");
    }
}
