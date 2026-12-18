// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streamed original Oracle evidence, separate from the bounded eligibility document.
//! References are descriptive byte identities; held files never become serialized authority.

use std::collections::BTreeMap;
use std::fs::File;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
#[cfg(unix)]
use sha2::{Digest as _, Sha256};

#[cfg(unix)]
const DIRECTORY: &str = "eligibility-programs";

/// Identity of one complete original program's descriptive evidence stream.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramEvidenceReference {
    /// Exact SHA-256 of the closed original stream.
    pub sha256: String,
    /// Exact observed byte length, not a report or workload size cap.
    pub length: u64,
}

impl ProgramEvidenceReference {
    /// Checks the content-addressed leaf before any filesystem operation.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.length > 0 && crate::model::wire::image::is_sha256_hex(&self.sha256),
            "invalid original program evidence reference"
        );
        Ok(())
    }

    #[cfg(unix)]
    fn filename(&self) -> String {
        format!("{}.jsonl", self.sha256)
    }
}

/// Read-only original evidence files retained through document-only application handoffs.
/// This state is not serialized; a decoded document must reacquire and verify its companions.
#[derive(Clone, Default)]
pub struct ProgramEvidenceFiles {
    files: BTreeMap<String, Arc<File>>,
}

impl std::fmt::Debug for ProgramEvidenceFiles {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProgramEvidenceFiles")
            .field("files", &self.files.len())
            .finish()
    }
}

#[cfg(unix)]
impl ProgramEvidenceFiles {
    /// Retains a completed original stream beneath its held publication directory.
    pub fn retain(
        &mut self,
        directory: &File,
        name: &str,
    ) -> anyhow::Result<ProgramEvidenceReference> {
        let file = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)?;
        let length = file.metadata()?.len();
        let sha256 = stream_file(&file, length, None)?;
        let reference = ProgramEvidenceReference { sha256, length };
        reference.validate()?;
        verify_named_file(directory, name, &file, &reference)?;
        self.files.insert(reference.sha256.clone(), Arc::new(file));
        Ok(reference)
    }

    /// Reacquires exact companions from the operator-selected document parent.
    pub fn reacquire(
        parent: &File,
        references: &[&ProgramEvidenceReference],
    ) -> anyhow::Result<Self> {
        if references.is_empty() {
            return Ok(Self::default());
        }
        let directory = aiperf_core::fsio::artifact_file::open_directory_at(parent, DIRECTORY)?;
        let mut files = Self::default();
        for reference in references {
            reference.validate()?;
            let file = aiperf_core::fsio::artifact_file::open_regular_file_at(
                &directory,
                reference.filename(),
            )?;
            verify_named_file(&directory, &reference.filename(), &file, reference)?;
            files.files.insert(reference.sha256.clone(), Arc::new(file));
        }
        let named_directory =
            aiperf_core::fsio::artifact_file::open_directory_at(parent, DIRECTORY)?;
        ensure_same_file(&directory, &named_directory)?;
        Ok(files)
    }

    /// Borrows actual retained bytes; a reference alone does not authorize pathname fallback.
    pub(crate) fn file(&self, reference: &ProgramEvidenceReference) -> anyhow::Result<&File> {
        reference.validate()?;
        self.files
            .get(&reference.sha256)
            .map(Arc::as_ref)
            .ok_or_else(|| anyhow::anyhow!("original program evidence custody is unavailable"))
    }

    /// Copies all selected exact streams beneath the held destination before its document.
    pub(crate) fn copy_to(
        &self,
        parent: &File,
        references: &[&ProgramEvidenceReference],
    ) -> anyhow::Result<()> {
        if references.is_empty() {
            return Ok(());
        }
        let directory = open_companion_directory_with(parent, |_| Ok(()))?;
        let mut published = Vec::with_capacity(references.len());
        for reference in references {
            let source = self.file(reference)?;
            let file = publish_stream_at(
                &directory,
                reference,
                |destination| stream_file(source, reference.length, Some(destination)),
                |_, _| Ok(()),
            )?;
            published.push(file);
        }
        directory.sync_all()?;
        parent.sync_all()?;
        for (reference, file) in references.iter().zip(&published) {
            verify_named_file(&directory, &reference.filename(), file, reference)?;
        }
        let named_directory =
            aiperf_core::fsio::artifact_file::open_directory_at(parent, DIRECTORY)?;
        ensure_same_file(&directory, &named_directory)?;
        Ok(())
    }
}

#[cfg(unix)]
fn open_companion_directory_with(
    parent: &File,
    before_create: impl FnOnce(&File) -> anyhow::Result<()>,
) -> anyhow::Result<File> {
    match aiperf_core::fsio::artifact_file::open_directory_at(parent, DIRECTORY) {
        Ok(directory) => return Ok(directory),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {}
        Err(error) => return Err(error),
    }
    before_create(parent)?;
    match aiperf_core::fsio::artifact_file::create_private_directory_at(parent, DIRECTORY) {
        Ok(directory) => Ok(directory),
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::AlreadyExists) =>
        {
            aiperf_core::fsio::artifact_file::open_directory_at(parent, DIRECTORY)
        }
        Err(error) => Err(error),
    }
}

#[cfg(unix)]
fn publish_stream_at(
    directory: &File,
    reference: &ProgramEvidenceReference,
    stream: impl FnOnce(&mut File) -> anyhow::Result<String>,
    before_ack: impl FnOnce(&File, &str) -> anyhow::Result<()>,
) -> anyhow::Result<File> {
    reference.validate()?;
    let name = reference.filename();
    match aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &name) {
        Ok(existing) => {
            existing.sync_all()?;
            directory.sync_all()?;
            before_ack(directory, &name)?;
            verify_named_file(directory, &name, &existing, reference)?;
            return Ok(existing);
        }
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) => {}
        Err(error) => return Err(error),
    }
    let (temporary, mut staged) = stage_file(directory, "program")?;
    let result = (|| {
        anyhow::ensure!(
            stream(&mut staged)? == reference.sha256,
            "original program evidence changed during transfer"
        );
        staged.sync_all()?;
        let staged_read =
            aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &temporary)?;
        ensure_same_file(&staged, &staged_read)?;
        verify_named_file(directory, &temporary, &staged_read, reference)?;
        let published = if link_no_replace_at(directory, &temporary, &name)? {
            staged_read
        } else {
            let existing =
                aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &name)?;
            existing.sync_all()?;
            existing
        };
        directory.sync_all()?;
        before_ack(directory, &name)?;
        verify_named_file(directory, &name, &published, reference)?;
        Ok(published)
    })();
    // Only the unique staging entry is eligible for cleanup. Never remove or
    // repair a final entry, even when its contents or identity fail validation.
    let cleanup = remove_own_stage(directory, &temporary, &staged);
    match (result, cleanup) {
        (Ok(file), Ok(())) => Ok(file),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup)) => {
            Err(error.context(format!("staging cleanup failed: {cleanup}")))
        }
    }
}

/// Creates one private staging file under a collision-checked staging name.
/// The exclusive create decides collisions; a taken name is never adopted.
#[cfg(unix)]
pub(super) fn stage_file(directory: &File, stem: &str) -> anyhow::Result<(String, File)> {
    Ok(aiperf_core::fsio::staging_name::create_staged(
        stem,
        |name| {
            aiperf_core::fsio::artifact_file::create_new_file_at(directory, name).map_err(|error| {
                error
                    .downcast::<std::io::Error>()
                    .unwrap_or_else(std::io::Error::other)
            })
        },
    )?)
}

/// Hard-links `from` to `to` beneath one held directory without ever replacing
/// `to`. `Ok(true)` means this call created the destination entry; `Ok(false)`
/// means a different entry already occupies it and was left untouched.
#[cfg(unix)]
fn link_no_replace_at(directory: &File, from: &str, to: &str) -> anyhow::Result<bool> {
    use std::os::fd::AsRawFd as _;
    let from = std::ffi::CString::new(from)?;
    let to = std::ffi::CString::new(to)?;
    // SAFETY: checked single-component names and a live held directory. linkat
    // never replaces a destination; callers verify the linked inode before ACK.
    let linked = unsafe {
        libc::linkat(
            directory.as_raw_fd(),
            from.as_ptr(),
            directory.as_raw_fd(),
            to.as_ptr(),
            0,
        )
    };
    if linked == 0 {
        return Ok(true);
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::AlreadyExists {
        Ok(false)
    } else {
        Err(error.into())
    }
}

/// Publishes a completed physical original stream under its content-addressed
/// name, `{prefix}-{sha256}.jsonl`, and removes the private staging entry.
///
/// The stream's name is its digest, so concurrent or repeated publication of
/// the same bytes converges on one entry, and a different entry at that name is
/// refused after verification instead of being replaced or trusted.
#[cfg(unix)]
pub(super) fn publish_physical_stream(
    directory: &File,
    prefix: &str,
    write: impl FnOnce(&File) -> anyhow::Result<()>,
) -> anyhow::Result<String> {
    let (stage_name, staged) = stage_file(directory, prefix)?;
    let staged = &staged;
    let stage_name = stage_name.as_str();
    let result = (|| {
        write(staged)?;
        link_content_addressed(directory, prefix, stage_name, staged)
    })();
    let cleanup = remove_own_stage(directory, stage_name, staged);
    match (result, cleanup) {
        (Ok(name), Ok(())) => Ok(name),
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
        (Err(error), Err(cleanup)) => {
            Err(error.context(format!("staging cleanup failed: {cleanup}")))
        }
    }
}

#[cfg(unix)]
fn link_content_addressed(
    directory: &File,
    prefix: &str,
    stage_name: &str,
    staged: &File,
) -> anyhow::Result<String> {
    staged.sync_all()?;
    // The writer handle is write-only; hash through a read-only reopen of the
    // same staged inode, never through a pathname that could name a successor.
    let staged_read =
        aiperf_core::fsio::artifact_file::open_regular_file_at(directory, stage_name)?;
    ensure_same_file(staged, &staged_read)?;
    let length = staged_read.metadata()?.len();
    let reference = ProgramEvidenceReference {
        sha256: stream_file(&staged_read, length, None)?,
        length,
    };
    reference.validate()?;
    let name = format!("{prefix}-{}.jsonl", reference.sha256);
    if !link_no_replace_at(directory, stage_name, &name)? {
        let existing = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &name)?;
        verify_file(&existing, &reference)?;
    }
    directory.sync_all()?;
    let named = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, &name)?;
    verify_file(&named, &reference)?;
    Ok(name)
}

#[cfg(unix)]
pub(super) fn remove_own_stage(directory: &File, name: &str, staged: &File) -> anyhow::Result<()> {
    use std::os::fd::AsRawFd as _;
    let named = match aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name) {
        Ok(named) => named,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    ensure_same_file(staged, &named)?;
    let name = std::ffi::CString::new(name)?;
    // SAFETY: this single staging component still identifies our held inode.
    // This detects replacement, not exclusion of concurrent same-UID mutation.
    if unsafe { libc::unlinkat(directory.as_raw_fd(), name.as_ptr(), 0) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    directory.sync_all()?;
    Ok(())
}

#[cfg(unix)]
pub(super) fn ensure_same_file(expected: &File, actual: &File) -> anyhow::Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    let expected = expected.metadata()?;
    let actual = actual.metadata()?;
    anyhow::ensure!(
        expected.dev() == actual.dev() && expected.ino() == actual.ino(),
        "original program evidence entry was replaced"
    );
    Ok(())
}

#[cfg(unix)]
fn verify_named_file(
    directory: &File,
    name: &str,
    held: &File,
    reference: &ProgramEvidenceReference,
) -> anyhow::Result<()> {
    let actual = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)?;
    ensure_same_file(held, &actual)?;
    verify_file(&actual, reference)?;
    let after = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)?;
    ensure_same_file(&actual, &after)?;
    Ok(())
}

#[cfg(unix)]
fn verify_file(file: &File, reference: &ProgramEvidenceReference) -> anyhow::Result<()> {
    reference.validate()?;
    anyhow::ensure!(
        file.metadata()?.len() == reference.length,
        "original program evidence length differs"
    );
    anyhow::ensure!(
        stream_file(file, reference.length, None)? == reference.sha256,
        "original program evidence digest differs"
    );
    Ok(())
}

#[cfg(unix)]
pub(super) fn stream_file(
    file: &File,
    length: u64,
    mut destination: Option<&mut File>,
) -> anyhow::Result<String> {
    use std::io::Write as _;
    use std::os::unix::fs::FileExt as _;
    let mut hash = Sha256::new();
    let mut offset = 0;
    let mut buffer = [0_u8; 64 * 1024];
    while offset < length {
        let bound = usize::try_from((length - offset).min(buffer.len() as u64))?;
        let count = file.read_at(&mut buffer[..bound], offset)?;
        anyhow::ensure!(count > 0, "original program evidence was truncated");
        hash.update(&buffer[..count]);
        if let Some(output) = destination.as_mut() {
            output.write_all(&buffer[..count])?;
        }
        offset = offset
            .checked_add(count as u64)
            .ok_or_else(|| anyhow::anyhow!("original program evidence length overflow"))?;
    }
    anyhow::ensure!(
        file.read_at(&mut buffer[..1], length)? == 0,
        "original program evidence grew"
    );
    Ok(format!("{:x}", hash.finalize()))
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn interleaved_first_companion_directory_creation_reopens_actual_directory() {
        let destination = tempfile::tempdir().unwrap();
        let parent =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let actual = open_companion_directory_with(&parent, |parent| {
            let winner =
                aiperf_core::fsio::artifact_file::create_private_directory_at(parent, DIRECTORY)?;
            aiperf_core::fsio::artifact_file::write_create_new_at(
                &winner,
                "other-publisher",
                b"untouched",
            )
        })
        .unwrap();
        let named =
            aiperf_core::fsio::artifact_file::open_directory_at(&parent, DIRECTORY).unwrap();
        ensure_same_file(&actual, &named).unwrap();
        assert_eq!(
            std::fs::read(destination.path().join(DIRECTORY).join("other-publisher")).unwrap(),
            b"untouched"
        );
        let redirected = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let redirected_parent =
            aiperf_core::fsio::artifact_file::open_run_directory(redirected.path()).unwrap();
        assert!(
            open_companion_directory_with(&redirected_parent, |_| {
                std::os::unix::fs::symlink(outside.path(), redirected.path().join(DIRECTORY))?;
                Ok(())
            })
            .is_err()
        );
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
    }

    #[test]
    fn interrupted_companion_transfer_retries_original_exact_bytes() {
        let destination = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let bytes = b"complete original evidence\n";
        let reference = ProgramEvidenceReference {
            sha256: format!("{:x}", Sha256::digest(bytes)),
            length: bytes.len() as u64,
        };
        let error = publish_stream_at(
            &directory,
            &reference,
            |staged| {
                staged.write_all(&bytes[..5])?;
                anyhow::bail!("injected interrupted transfer")
            },
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(error.to_string().contains("interrupted transfer"));
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 0);
        let published = publish_stream_at(
            &directory,
            &reference,
            |staged| {
                staged.write_all(bytes)?;
                Ok(reference.sha256.clone())
            },
            |_, _| Ok(()),
        )
        .unwrap();
        verify_named_file(&directory, &reference.filename(), &published, &reference).unwrap();
        assert_eq!(
            std::fs::read(destination.path().join(reference.filename())).unwrap(),
            bytes
        );
    }

    #[test]
    fn physical_stream_is_named_by_its_bytes_and_contention_converges() {
        let destination = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let bytes = b"one physical original stream\n";
        let digest = format!("{:x}", Sha256::digest(bytes));
        let names: std::collections::BTreeSet<String> = std::thread::scope(|scope| {
            (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        publish_physical_stream(&directory, "program", |mut staged| {
                            staged.write_all(bytes)?;
                            Ok(())
                        })
                        .unwrap()
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(names, [format!("program-{digest}.jsonl")].into());
        let listing: Vec<_> = std::fs::read_dir(destination.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(listing, [format!("program-{digest}.jsonl")]);
        assert_eq!(
            std::fs::read(destination.path().join(&listing[0])).unwrap(),
            bytes
        );
    }

    #[test]
    fn physical_stream_staging_skips_occupied_names_and_preserves_them() {
        let destination = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let pid = std::process::id();
        let occupied: Vec<_> = (8_000..8_003)
            .map(|ordinal| {
                destination
                    .path()
                    .join(format!(".program.{pid}-{ordinal}.tmp"))
            })
            .collect();
        for path in &occupied {
            std::fs::write(path, b"foreign").unwrap();
        }
        let bytes = b"stream after real collisions\n";
        let forced = aiperf_core::fsio::staging_name::force_ordinals_from(8_000);
        let name = publish_physical_stream(&directory, "program", |mut staged| {
            staged.write_all(bytes)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(forced.next_ordinal(), 8_004);
        assert_eq!(
            std::fs::read(destination.path().join(&name)).unwrap(),
            bytes
        );
        for path in &occupied {
            assert_eq!(std::fs::read(path).unwrap(), b"foreign");
        }
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 4);
    }

    #[test]
    fn physical_stream_refuses_a_foreign_entry_at_its_content_name_and_cleans_its_stage() {
        let destination = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let bytes = b"genuine bytes\n";
        let foreign = destination
            .path()
            .join(format!("inputs-{:x}.jsonl", Sha256::digest(bytes)));
        std::fs::write(&foreign, b"foreign bytes\n").unwrap();
        let error = publish_physical_stream(&directory, "inputs", |mut staged| {
            staged.write_all(bytes)?;
            Ok(())
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("length differs")
                || error.to_string().contains("digest differs"),
            "{error:#}"
        );
        assert_eq!(std::fs::read(&foreign).unwrap(), b"foreign bytes\n");
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 1);

        let failure = publish_physical_stream(&directory, "program", |mut staged| {
            staged.write_all(b"partial")?;
            anyhow::bail!("injected write failure")
        })
        .unwrap_err();
        assert!(failure.to_string().contains("injected write failure"));
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 1);
    }

    #[test]
    fn companion_publication_rejects_identical_entry_replacement_before_ack() {
        for reuse in [false, true] {
            let destination = tempfile::tempdir().unwrap();
            let directory =
                aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
            let bytes = b"original\n";
            let reference = ProgramEvidenceReference {
                sha256: format!("{:x}", Sha256::digest(bytes)),
                length: bytes.len() as u64,
            };
            if reuse {
                aiperf_core::fsio::artifact_file::write_create_new_at(
                    &directory,
                    &reference.filename(),
                    bytes,
                )
                .unwrap();
            }
            let error = publish_stream_at(
                &directory,
                &reference,
                |staged| {
                    assert!(!reuse, "existing evidence must not be recopied");
                    staged.write_all(bytes)?;
                    Ok(reference.sha256.clone())
                },
                |directory, name| {
                    std::fs::rename(
                        destination.path().join(name),
                        destination.path().join("detached"),
                    )?;
                    aiperf_core::fsio::artifact_file::write_create_new_at(directory, name, bytes)
                },
            )
            .unwrap_err();
            assert!(error.to_string().contains("entry was replaced"));
            assert_eq!(
                std::fs::read(destination.path().join(reference.filename())).unwrap(),
                bytes
            );
            assert_eq!(
                std::fs::read(destination.path().join("detached")).unwrap(),
                bytes
            );
            assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 2);
        }
    }

    #[test]
    fn companion_publication_preserves_foreign_conflicting_entry() {
        let destination = tempfile::tempdir().unwrap();
        let directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let bytes = b"original\n";
        let reference = ProgramEvidenceReference {
            sha256: format!("{:x}", Sha256::digest(bytes)),
            length: bytes.len() as u64,
        };
        assert!(
            publish_stream_at(
                &directory,
                &reference,
                |staged| {
                    staged.write_all(bytes)?;
                    aiperf_core::fsio::artifact_file::write_create_new_at(
                        &directory,
                        &reference.filename(),
                        b"foreign",
                    )?;
                    Ok(reference.sha256.clone())
                },
                |_, _| Ok(()),
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read(destination.path().join(reference.filename())).unwrap(),
            b"foreign"
        );
        assert_eq!(std::fs::read_dir(destination.path()).unwrap().count(), 1);
    }

    #[test]
    fn companion_transfer_rejects_redirected_directory_without_touching_other_files() {
        use std::os::unix::fs::symlink;
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let source_directory =
            aiperf_core::fsio::artifact_file::open_run_directory(source.path()).unwrap();
        let destination_directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        aiperf_core::fsio::artifact_file::write_create_new_at(
            &source_directory,
            "original.jsonl",
            b"original\n",
        )
        .unwrap();
        let mut held = ProgramEvidenceFiles::default();
        let reference = held.retain(&source_directory, "original.jsonl").unwrap();
        symlink(outside.path(), destination.path().join(DIRECTORY)).unwrap();
        assert!(held.copy_to(&destination_directory, &[&reference]).is_err());
        assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 0);
    }

    #[test]
    fn program_companion_transfer_streams_past_the_document_bound() {
        let source = tempfile::tempdir().unwrap();
        let destination = tempfile::tempdir().unwrap();
        let source_directory =
            aiperf_core::fsio::artifact_file::open_run_directory(source.path()).unwrap();
        let destination_directory =
            aiperf_core::fsio::artifact_file::open_run_directory(destination.path()).unwrap();
        let mut original = aiperf_core::fsio::artifact_file::create_new_file_at(
            &source_directory,
            "original.jsonl",
        )
        .unwrap();
        std::io::copy(
            &mut std::io::Read::take(std::io::repeat(0), super::super::MAX_DOCUMENT_BYTES + 1),
            &mut original,
        )
        .unwrap();
        original.flush().unwrap();
        original.sync_all().unwrap();
        drop(original);
        let mut held = ProgramEvidenceFiles::default();
        let reference = held.retain(&source_directory, "original.jsonl").unwrap();
        assert!(reference.length > super::super::MAX_DOCUMENT_BYTES);
        held.copy_to(&destination_directory, &[&reference]).unwrap();
        let copied =
            ProgramEvidenceFiles::reacquire(&destination_directory, &[&reference]).unwrap();
        verify_file(copied.file(&reference).unwrap(), &reference).unwrap();
        let mut wrong = reference.clone();
        wrong.length -= 1;
        assert!(ProgramEvidenceFiles::reacquire(&destination_directory, &[&wrong]).is_err());
    }
}
