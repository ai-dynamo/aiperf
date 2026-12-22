// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protected preparation receipts separate from the byte-stable image/2 ledger.
//! Receipts are durable before append; an append failure can leave an orphan.
//! Consumers join on the ledger entry digest, never treat directory presence as admission.

use super::*;
use crate::execution::task::image::platform::base_references;
use sha2::{Digest as _, Sha256};
use std::io::{Read as _, Write as _};
use std::path::Path;

/// Observed local base identity after a build, not an attestation of its inputs.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BaseImageProvenance {
    /// Authored, simple FROM reference (dynamic and stage-only instructions are not inferred).
    pub reference: String,
    /// Immutable local ID when inspection succeeded.
    pub image_id: Option<String>,
    /// Registry digests observed on that local reference, absent when unavailable.
    pub repo_digests: Option<Vec<String>>,
}

/// Caller-supplied no-sharing logical base-size hint with recorded provenance.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImageSizeHint {
    /// Logical bytes, never compressed transfer bytes; zero is an invalid hint.
    pub logical_base_bytes_hint: u64,
    /// E.g. exact_historical_size or conservative_extrapolated_no_sharing_estimate.
    pub kind: String,
}

/// Calibrated sharing-aware logical estimate for an exact unprepared package set.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SharingAwareSizeHint {
    /// Full normalized package digests, not mutable tags or task-name prefixes.
    pub packages: BTreeSet<String>,
    /// Estimated unpacked union bytes; never compressed transfer bytes.
    pub logical_image_bytes_hint: u64,
    /// Caller-recorded calibration/provenance label.
    pub kind: String,
}

/// An estimated admission cost with its explicit basis.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImageSizeEstimate {
    /// Task name from the locked selection.
    pub task: String,
    /// Full normalized package digest binding caller sharing hints to this selection.
    pub package_digest: String,
    /// Logical image bytes plus wrapper allowance; not physical bytes.
    pub bytes: u64,
    /// Logical base bytes before wrapper allowances.
    pub logical_base_bytes: u64,
    /// Base bytes proven resident on the daemon: they are shared with the
    /// build, never a new allocation, and are excluded from up-front
    /// requirements (wrapper allowances and per-worker scratch still
    /// count). Zero when no complete local inspection exists.
    pub resident_base_bytes: u64,
    /// caller_hint, local_resident or uncalibrated_fallback.
    pub basis: &'static str,
    /// Caller hint provenance when it supplied this estimate.
    pub hint_kind: Option<String>,
}

/// Daemon observation and selected unprepared image sizing; safe to obtain before job writes.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ImagesPreflight {
    /// Actual daemon storage observation; None means verified reuse-only, with
    /// no allocation requirement (including offline runs). The storage probe's
    /// helper-acquire step can still run to stage its pinned helper, but no
    /// measurement feeds the capacity decision.
    pub storage: Option<crate::execution::contracts::execution::DockerImageStorage>,
    /// Unprepared members only: verified cache hits need no new image allocation.
    pub estimates: Vec<ImageSizeEstimate>,
    /// Admission threshold: exact-set sharing or complete known logical sizing;
    /// without complete sizing evidence only the actual watermark gates upfront.
    pub required_bytes: u64,
    /// No-sharing estimate plus watermark and worker scratch; not measured usage.
    pub strict_required_bytes: u64,
    /// Explicit warning when sharing-aware admission permits a stricter estimate overrun.
    pub capacity_warning: Option<String>,
    /// Human-readable limitation on the capacity arithmetic.
    pub capacity_label: &'static str,
    /// Every selected task's effective platform (`TaskPlatform::effective`),
    /// in task order.
    pub platforms: Vec<TaskPlatform>,
    /// Pure group validation from the held ledger snapshot, not daemon image reuse proof.
    #[serde(skip)]
    pub(super) program_matches: Vec<bool>,
}

pub(super) fn estimate(
    task: &BoundHarborTask,
    options: &ImagesOptions,
    runtime: &dyn DockerRuntime,
) -> ImageSizeEstimate {
    let hint = options
        .image_size_hints
        .get(&task.manifest.name)
        .filter(|hint| hint.logical_base_bytes_hint != 0 && !hint.kind.trim().is_empty());
    let refs = base_references(task);
    let sizes: Option<Vec<_>> = (!refs.is_empty())
        .then(|| {
            refs.iter()
                .map(|reference| {
                    runtime
                        .inspect_image_facts(reference, IMAGE_INSPECTION_TIMEOUT)
                        .ok()
                        .map(|facts| facts.size_bytes())
                })
                .collect()
        })
        .flatten();
    let (base, basis, hint_kind) = if let Some(sizes) = sizes {
        (
            sizes.into_iter().fold(0u64, u64::saturating_add),
            "local_resident",
            None,
        )
    } else if let Some(hint) = hint {
        (
            hint.logical_base_bytes_hint,
            "caller_hint",
            Some(hint.kind.clone()),
        )
    } else {
        (options.estimated_image_bytes, "uncalibrated_fallback", None)
    };
    // Private checker sizing is independent of the agent Dockerfile/hints.
    // Until independently calibrated, include a labelled estimate rather than
    // treating a known agent base as complete sizing for the whole image set.
    let verifier_bytes = if task.verifier.is_some() {
        options
            .estimated_image_bytes
            .saturating_add(options.wrapper_bytes)
    } else {
        0
    };
    ImageSizeEstimate {
        task: task.manifest.name.clone(),
        package_digest: task.manifest.normalized_package_digest.as_str().to_owned(),
        bytes: base
            .saturating_add(options.wrapper_bytes)
            .saturating_add(verifier_bytes),
        logical_base_bytes: base
            .saturating_add(verifier_bytes.saturating_sub(options.wrapper_bytes)),
        // A completely inspected base is already on the daemon: the build
        // shares it, so only wrapper allowances are new allocation.
        resident_base_bytes: if basis == "local_resident" { base } else { 0 },
        basis: if verifier_bytes != 0 {
            "uncalibrated_fallback"
        } else {
            basis
        },
        hint_kind,
    }
}

pub(crate) fn base_images(
    task: &BoundHarborTask,
    runtime: &dyn DockerRuntime,
) -> Vec<BaseImageProvenance> {
    base_references(task)
        .into_iter()
        .map(|reference| BaseImageProvenance {
            image_id: runtime
                .inspect_local_image(&reference, IMAGE_INSPECTION_TIMEOUT)
                .ok()
                .map(|identity| identity.image_id().to_owned()),
            repo_digests: runtime
                .image_repo_digests(&reference, IMAGE_INSPECTION_TIMEOUT)
                .ok(),
            reference,
        })
        .collect()
}

pub(super) fn write_receipt(
    path: &Path,
    entry: &ImageLedgerEntry,
    bases: &[BaseImageProvenance],
) -> Result<(), ImagesPoolError> {
    let digest = ledger::entry_digest(entry).map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let name = path
        .file_name()
        .ok_or_else(|| ImagesPoolError::Worker("ledger filename is absent".into()))?
        .to_string_lossy();
    let receipt = path.with_file_name(format!("{name}.provenance-{digest}.json"));
    let mut receipt_body = serde_json::json!({
        "schema": "aiperf.eval.image-provenance/1",
        "entry_sha256": digest,
        "image_id": entry.image_id,
        "base_images": bases,
        "observation": "literal FROM references from a bounded best-effort Dockerfile parser, observed locally after build; dynamic references are not inferred; not a build-input attestation",
    });
    if entry.verifier.is_some() {
        receipt_body["base_images_scope"] =
            "agent environment only; verifier image facts are in the source-bound ledger records"
                .into();
    }
    let bytes =
        serde_json::to_vec(&receipt_body).map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    match options.open(&receipt) {
        Ok(mut file) => {
            file.write_all(&bytes)
                .and_then(|()| file.sync_all())
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
            if let Some(parent) = receipt.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::File::open(parent)
                    .and_then(|file| file.sync_all())
                    .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
            }
            Ok(())
        }
        // The digest identity's first observation is immutable, even if a
        // mutable base tag subsequently moves. Existing receipts are not replaced.
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let mut options = std::fs::OpenOptions::new();
            options.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
            }
            let file = options
                .open(&receipt)
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
            if !file
                .metadata()
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?
                .is_file()
            {
                return Err(ImagesPoolError::Worker(
                    "provenance receipt is not a regular file".into(),
                ));
            }
            let mut existing = Vec::new();
            file.take(64 * 1024 + 1)
                .read_to_end(&mut existing)
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
            if existing.len() > 64 * 1024 {
                return Err(ImagesPoolError::Worker(
                    "provenance receipt exceeds its bound".into(),
                ));
            }
            let value: serde_json::Value = serde_json::from_slice(&existing)
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
            if value["schema"] != "aiperf.eval.image-provenance/1"
                || value["entry_sha256"] != digest
                || value["image_id"] != entry.image_id
            {
                return Err(ImagesPoolError::Worker(
                    "provenance receipt identity disagrees with the ledger entry".into(),
                ));
            }
            Ok(())
        }
        Err(error) => Err(ImagesPoolError::Worker(error.to_string())),
    }
}

/// The private no-follow artifact that retains one failed task's bounded
/// redacted build evidence beside the ledger.
///
/// The eager image pool is the real consumer of the classified build failure;
/// without this write the promise that the diagnostic is retained has no
/// artifact behind it. The final file never replaces retained evidence. Unix
/// creation is owner-only and no-follow; retained opens reject direct symlinks
/// on every platform, although the non-Unix pre-open check is not atomic. The
/// returned leaf name is the only thing the public outcome carries; the content
/// never enters the shared log or the summary. Bytes are staged and synced in a
/// pending sibling, then hard-linked no-replace into the final leaf, so an
/// incomplete write never becomes a final artifact.
///
/// The ledger is resumable and a failed task is retried on the next run, so a
/// repeat failure finds the first attempt's evidence already present. That
/// evidence is retained unchanged and its leaf name is returned again after the
/// file is verified to be a nonempty regular bounded no-follow artifact, with
/// owner-only permissions also verified on Unix; a content-bearing file is
/// never overwritten and an impostor is refused.
pub(super) fn write_failure_diagnostic(
    ledger_path: &Path,
    task: &BoundHarborTask,
    diagnostic: &crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic,
) -> Result<String, ImagesPoolError> {
    write_failure_diagnostic_with(ledger_path, task, diagnostic, |file, bytes| {
        file.write_all(bytes).and_then(|()| file.sync_all())
    })
}

/// Writes and syncs a pending sibling before publishing the final leaf with a
/// no-replace hard link. A write fault can therefore leave only a pending file,
/// never a partial final artifact that a later run could mistake for evidence.
fn write_failure_diagnostic_with(
    ledger_path: &Path,
    task: &BoundHarborTask,
    diagnostic: &crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic,
    write_and_sync: impl FnOnce(&mut std::fs::File, &[u8]) -> std::io::Result<()>,
) -> Result<String, ImagesPoolError> {
    let digest = failure_diagnostic_digest(task);
    let name = ledger_path
        .file_name()
        .ok_or_else(|| ImagesPoolError::Worker("ledger filename is absent".into()))?
        .to_string_lossy();
    let leaf = format!("{name}.failure-diagnostic-{digest}.txt");
    let path = ledger_path.with_file_name(&leaf);
    match std::fs::symlink_metadata(&path) {
        Ok(_) => {
            retained_failure_diagnostic(&path)?;
            return Ok(leaf);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(ImagesPoolError::Worker(error.to_string())),
    }

    let pending_path = ledger_path.with_file_name(format!(".{leaf}.pending"));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options
        .open(&pending_path)
        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let result = (|| {
        write_and_sync(&mut file, diagnostic.as_str().as_bytes())
            .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
        drop(file);
        match std::fs::hard_link(&pending_path, &path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Another attempt completed publication first. Its complete
                // retained evidence wins; this attempt's pending file is removed.
                retained_failure_diagnostic(&path)?;
            }
            Err(error) => return Err(ImagesPoolError::Worker(error.to_string())),
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::File::open(parent)
                .and_then(|file| file.sync_all())
                .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_file(&pending_path);
    match (result, cleanup) {
        (Ok(()), Ok(())) => Ok(leaf),
        (Ok(()), Err(error)) => Err(ImagesPoolError::Worker(format!(
            "could not remove the pending failure diagnostic: {error}"
        ))),
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(cleanup)) => Err(ImagesPoolError::Worker(format!(
            "{error}; could not remove the pending failure diagnostic: {cleanup}"
        ))),
    }
}

/// Bound on the retained evidence file this module reads back for verification.
const MAX_RETAINED_FAILURE_DIAGNOSTIC_BYTES: u64 = 64 * 1024;

/// Verify that an already-present failure diagnostic is a nonempty regular
/// bounded no-follow file, with owner-only permissions on Unix, without reading
/// its content into the caller's context.
fn retained_failure_diagnostic(path: &Path) -> Result<(), ImagesPoolError> {
    let file = aiperf_core::fsio::artifact_file::open_no_follow(path)
        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    let metadata = file
        .metadata()
        .map_err(|e| ImagesPoolError::Worker(e.to_string()))?;
    if !metadata.is_file() {
        return Err(ImagesPoolError::Worker(
            "retained failure diagnostic is not a regular file".into(),
        ));
    }
    if metadata.len() == 0 {
        return Err(ImagesPoolError::Worker(
            "retained failure diagnostic is empty".into(),
        ));
    }
    if metadata.len() > MAX_RETAINED_FAILURE_DIAGNOSTIC_BYTES {
        return Err(ImagesPoolError::Worker(
            "retained failure diagnostic exceeds its bound".into(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(ImagesPoolError::Worker(
                "retained failure diagnostic is not owner-only".into(),
            ));
        }
    }
    Ok(())
}

/// Stable identity for one task's failure-diagnostic leaf, so a rerun of the
/// same selection cannot collide with or overwrite another task's evidence.
fn failure_diagnostic_digest(task: &BoundHarborTask) -> String {
    let mut hash = Sha256::new();
    hash.update(b"aiperf:eval-image-failure-diagnostic-v1\0");
    hash.update(task.manifest.name.as_bytes());
    hash.update(b"\0");
    hash.update(task.manifest.lock_sha256.as_bytes());
    hash.update(b"\0");
    hash.update(task.manifest.normalized_package_digest.as_str().as_bytes());
    format!("{:x}", hash.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evidence(text: &str) -> crate::runs::trial::provision_diagnostic::TaskPrivateDiagnostic {
        crate::runs::trial::provision_diagnostic::classified_task_private_diagnostic(
            &crate::model::wire::execution_error::EvalExecutionError::ClassifiedTrial(
                crate::model::wire::execution_error::ClassifiedTrialFailure::new(
                    crate::model::report::vocabulary::CauseCode::EnvironmentBuildFailed,
                    "build failed",
                )
                .with_task_private_diagnostic(text),
            ),
        )
        .expect("classified diagnostic")
    }

    #[test]
    fn failure_evidence_is_written_private_no_follow_and_create_new() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let diagnostic = evidence("Dockerfile line 7 failed");
        let leaf = write_failure_diagnostic(&ledger, &task, &diagnostic).unwrap();
        assert!(
            leaf.starts_with("images.jsonl.failure-diagnostic-"),
            "{leaf}"
        );
        assert!(leaf.ends_with(".txt"), "{leaf}");
        let path = directory.path().join(&leaf);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "Dockerfile line 7 failed"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        // create-new: retained evidence is never replaced. A resumed run that
        // fails the same task again is told where the retained evidence is
        // instead of being handed a nameless outcome.
        assert_eq!(
            write_failure_diagnostic(&ledger, &task, &evidence("later attempt"))
                .expect("a resumed failure names the retained evidence"),
            leaf
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "Dockerfile line 7 failed",
            "the first attempt's evidence is retained, not replaced"
        );
    }

    #[test]
    fn failure_evidence_write_fault_leaves_no_final_artifact() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let result = write_failure_diagnostic_with(
            &ledger,
            &task,
            &evidence("Dockerfile line 7 failed"),
            |file, bytes| {
                file.write_all(&bytes[..5])?;
                Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "injected write fault",
                ))
            },
        );
        assert!(result.is_err(), "the write fault must be reported");
        let digest = failure_diagnostic_digest(&task);
        let leaf = format!("images.jsonl.failure-diagnostic-{digest}.txt");
        for path in [
            directory.path().join(&leaf),
            directory.path().join(format!(".{leaf}.pending")),
        ] {
            assert_eq!(
                std::fs::symlink_metadata(&path)
                    .expect_err("no complete or pending artifact may survive")
                    .kind(),
                std::io::ErrorKind::NotFound
            );
        }
    }

    #[test]
    fn failure_evidence_refuses_an_empty_retained_leaf() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let digest = failure_diagnostic_digest(&task);
        std::fs::write(
            directory
                .path()
                .join(format!("images.jsonl.failure-diagnostic-{digest}.txt")),
            "",
        )
        .unwrap();
        assert!(write_failure_diagnostic(&ledger, &task, &evidence("evidence")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn failure_evidence_refuses_a_group_readable_retained_leaf() {
        use std::os::unix::fs::PermissionsExt;

        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let digest = failure_diagnostic_digest(&task);
        let path = directory
            .path()
            .join(format!("images.jsonl.failure-diagnostic-{digest}.txt"));
        std::fs::write(&path, "retained evidence").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        assert!(write_failure_diagnostic(&ledger, &task, &evidence("evidence")).is_err());
    }

    #[test]
    fn failure_evidence_refuses_a_non_regular_retained_leaf() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let digest = failure_diagnostic_digest(&task);
        std::fs::create_dir(
            directory
                .path()
                .join(format!("images.jsonl.failure-diagnostic-{digest}.txt")),
        )
        .unwrap();
        assert!(write_failure_diagnostic(&ledger, &task, &evidence("evidence")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn failure_evidence_refuses_a_symlink_leaf() {
        let task = crate::runs::trial::images::gate_tests::task("alpha");
        let directory = tempfile::tempdir().unwrap();
        let ledger = directory.path().join("images.jsonl");
        let digest = failure_diagnostic_digest(&task);
        let leaf = format!("images.jsonl.failure-diagnostic-{digest}.txt");
        let victim = directory.path().join("victim.txt");
        std::fs::write(&victim, "untouched").unwrap();
        std::os::unix::fs::symlink(&victim, directory.path().join(&leaf)).unwrap();
        assert!(write_failure_diagnostic(&ledger, &task, &evidence("evidence")).is_err());
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "untouched");
    }
}
