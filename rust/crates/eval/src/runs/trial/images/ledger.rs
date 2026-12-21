// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Protected `images.jsonl` image ledger: package-wide `aiperf.eval.image/2`
//! rows and explicit authored-step `aiperf.eval.image/3` rows hold image ids
//! and private task ids.
//!
//! `aiperf eval images` appends one line per prepared task image and fsyncs
//! it before preparing the next, so an interrupted preparation resumes where
//! it stopped. The file is append-only: a re-prepared task appends a newer
//! line, and readers take the **last** line for each effective key: executable
//! lock digest, normalized package digest and optional authored-step ordinal.
//! An absent ordinal differs from explicit ordinal zero; explicit program rows
//! require complete source-bound coverage, not fallback to an ordinal-less row.
//! Every line is decoded strictly; a torn final line (an unsynced write a
//! crash interrupted) is dropped by the appending writer and refused by
//! readers, exactly as the suite journal treats one.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read as _, Seek as _, Write as _};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::execution::task::image::{ImageEmulation, PreparedImage};

/// The schema tag every ledger line carries.
pub const IMAGE_LEDGER_SCHEMA: &str = "aiperf.eval.image/2";
/// Explicit source-bound authored-program rows; singleton output remains image/2.
pub const PROGRAM_IMAGE_LEDGER_SCHEMA: &str = "aiperf.eval.image/3";
/// The largest ledger file read.
const MAX_LEDGER_BYTES: u64 = 64 * 1024 * 1024;
/// The largest single ledger line.
const MAX_LINE_BYTES: usize = 64 * 1024;

/// One prepared task image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageLedgerEntry {
    /// Package-wide [`IMAGE_LEDGER_SCHEMA`] or explicit [`PROGRAM_IMAGE_LEDGER_SCHEMA`].
    pub schema: String,
    /// The lock member name.
    pub task: String,
    /// The member's registry ordinal.
    pub ordinal: u32,
    /// The executable lock's digest the task was bound from.
    pub lock_sha256: String,
    /// The member's normalized package digest (from the lock).
    pub normalized_package_digest: String,
    /// The image `docker build` produced from the member's `environment/`.
    pub built_image_id: String,
    /// The unmodified built image trials run, exactly [`Self::built_image_id`].
    pub image_id: String,
    /// The image's inspected operating system.
    pub os: String,
    /// The image's inspected architecture. x86_64 is the measured
    /// platform; any other architecture is recorded here as its label.
    pub architecture: String,
    /// The uv executable found in the image (the uv version check).
    pub uv: UvRecord,
    /// The built image's size in bytes, as the daemon reports it.
    pub built_size_bytes: u64,
    /// The run image's size in bytes (equal to the built size).
    pub size_bytes: u64,
    /// The emulation the daemon runs this image under (`amd64_on_arm64`, or
    /// `<os>/<architecture>_on_<os>/<architecture>` for an override of any
    /// other platform). Absent when the image's platform is the daemon's, so
    /// native lines, their digests and comparability keys are unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emulation: Option<ImageEmulation>,
    /// Complete selected Separate verifier record, including an explicit root fallback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifier: Option<VerifierImageLedgerEntry>,
    /// Original authored step; package-wide rows omit this extension.
    /// Presence at zero is distinct from a package-wide record.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_step_ordinal: Option<usize>,
    /// Actual Agent command directory when explicitly observed for a program.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_workdir: Option<String>,
}

/// Prepared bytes and observed facts for one private verifier image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifierImageLedgerEntry {
    /// Exact normalized private context identity, not an image-script hash.
    pub source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest,
    /// Unmodified built/resolved image, identical to image_id.
    pub built_image_id: String,
    /// Immutable local image ID.
    pub image_id: String,
    /// Qualified actual Docker selection; absent on unqualified records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_selection: Option<crate::execution::contracts::execution::DockerImageSelection>,
    /// Independent Compose preparation observation; absence is unrecorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compose_cache_observation:
        Option<crate::execution::contracts::execution::ComposeCacheObservation>,
    /// Exact authored or pinned-image command directory.
    pub workdir: String,
    /// Inspected operating system.
    pub os: String,
    /// Inspected architecture.
    pub architecture: String,
    /// Verifier image's own uv observation.
    pub uv: UvRecord,
    /// Inspected unmodified image size.
    pub built_size_bytes: u64,
    /// Run image size, equal to the built size.
    pub size_bytes: u64,
    /// This image's observed emulation, independently of the agent image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emulation: Option<ImageEmulation>,
}

impl VerifierImageLedgerEntry {
    /// Bind this image to the complete task ledger entry that contains it.
    pub fn prepared_image(
        &self,
        entry_sha256: String,
    ) -> crate::execution::task::image::PreparedVerifierImage {
        crate::execution::task::image::PreparedVerifierImage {
            source_digest: self.source_digest.clone(),
            image_id: self.image_id.clone(),
            image_selection: self.image_selection.clone(),
            compose_cache_observation: self.compose_cache_observation,
            workdir: self.workdir.clone(),
            entry_sha256,
            uv_is_proven: self.uv.is_proven,
            emulation: self.emulation.clone(),
        }
    }
}

impl ImageLedgerEntry {
    /// Whether every prepared agent/verifier uv observation is reviewed or absent.
    pub fn uv_is_proven(&self) -> bool {
        self.uv.is_proven && self.verifier.iter().all(|image| image.uv.is_proven)
    }

    /// Whether the selected Separate definition has exactly its original source-bound record.
    pub fn matches_verifier(&self, task: &crate::execution::task::harbor::BoundHarborTask) -> bool {
        let verifier = task
            .verifier
            .as_ref()
            .map(crate::execution::task::selection::SeparateVerifierMetadata::from_bound);
        self.matches_verifier_metadata(verifier.as_ref())
    }

    /// Matches pure original verifier metadata before task materialization.
    pub fn matches_verifier_metadata(
        &self,
        verifier: Option<&crate::execution::task::selection::SeparateVerifierMetadata>,
    ) -> bool {
        match (verifier, &self.verifier) {
            (Some(binding), Some(image)) => {
                image.source_digest == binding.source_digest
                    && binding
                        .workdir
                        .as_ref()
                        .is_none_or(|workdir| workdir == &image.workdir)
            }
            (None, None) => true,
            _ => false,
        }
    }

    /// The prepared image this entry records: its image ID, its
    /// [`entry_digest`], whether its uv version is a proven one and the
    /// emulation the daemon runs it under.
    pub fn prepared_image(&self) -> Result<PreparedImage, serde_json::Error> {
        Ok(PreparedImage {
            image_id: self.image_id.clone(),
            entry_sha256: entry_digest(self)?,
            uv_is_proven: self.uv.is_proven,
            emulation: self.emulation.clone(),
        })
    }
}

/// The uv executable found in a task image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UvRecord {
    /// The `uv --version` version token, when a uv executable was found.
    pub version: Option<String>,
    /// Where it was found.
    pub path: Option<String>,
    /// Whether the version is a reviewed one
    /// ([`super::PROVEN_UV_VERSIONS`]). `false` for a found, unreviewed
    /// version; `true` when no uv was found (nothing to flag).
    pub is_proven: bool,
}

/// A ledger read or write failure.
#[derive(Debug, thiserror::Error)]
pub enum ImageLedgerError {
    /// The ledger file could not be opened, read or written.
    #[error("image ledger {path}: {source}")]
    Io {
        /// The ledger path.
        path: PathBuf,
        /// The I/O failure.
        source: std::io::Error,
    },
    /// The ledger content is malformed.
    #[error("image ledger {path} line {line}: {reason}")]
    Corrupt {
        /// The ledger path.
        path: PathBuf,
        /// The 1-based line (0 for whole-file defects).
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// Another writer holds the ledger.
    #[error(
        "image ledger {path} is being written by another `aiperf eval images`; a ledger has \
         one writer at a time"
    )]
    Busy {
        /// The ledger path.
        path: PathBuf,
    },
}

/// A decoded ledger: the effective (last) entry per task identity.
#[derive(Clone, Debug, Default)]
pub struct ImageLedger {
    entries: BTreeMap<(String, String, Option<usize>), ImageLedgerEntry>,
}

impl ImageLedger {
    /// Reads `path` strictly (bounded, no-follow). A missing file is an
    /// empty ledger only when `is_missing_empty`; a torn final line refuses.
    pub fn read(path: &Path, is_missing_empty: bool) -> Result<Self, ImageLedgerError> {
        match read_lines(path) {
            Ok(ReadLines {
                entries,
                complete_len: valid_len,
                len,
                complete_lines,
            }) => {
                if valid_len != len {
                    return Err(ImageLedgerError::Corrupt {
                        path: path.to_owned(),
                        line: complete_lines + 1,
                        reason: "torn final line (re-run `aiperf eval images` to repair it)"
                            .to_owned(),
                    });
                }
                Ok(Self::from_entries(entries))
            }
            Err(ImageLedgerError::Io { source, .. })
                if is_missing_empty && source.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(Self::default())
            }
            Err(error) => Err(error),
        }
    }

    fn from_entries(entries: Vec<ImageLedgerEntry>) -> Self {
        let mut ledger = Self::default();
        for entry in entries {
            ledger.insert(entry);
        }
        ledger
    }

    fn insert(&mut self, entry: ImageLedgerEntry) {
        self.entries.insert(
            (
                entry.lock_sha256.clone(),
                entry.normalized_package_digest.clone(),
                entry.authored_step_ordinal,
            ),
            entry,
        );
    }

    /// The effective last entry for an original lock/package identity.
    pub fn entry_for(
        &self,
        lock_sha256: &str,
        normalized_package_digest: &aiperf_core::digest::artifact_digest::ArtifactDigest,
        authored_step_ordinal: Option<usize>,
    ) -> Option<&ImageLedgerEntry> {
        self.entries.get(&(
            lock_sha256.to_owned(),
            normalized_package_digest.as_str().to_owned(),
            authored_step_ordinal,
        ))
    }

    /// Select an exact explicit row, or the effective package-wide row only
    /// when no explicit preparation exists. Verifier facts are checked by the caller.
    pub fn selected_entry_for(
        &self,
        lock_sha256: &str,
        package: &aiperf_core::digest::artifact_digest::ArtifactDigest,
        ordinal: Option<usize>,
    ) -> Option<&ImageLedgerEntry> {
        let has_steps = self.step_entries(lock_sha256, package).next().is_some();
        self.entry_for(
            lock_sha256,
            package,
            if has_steps {
                Some(ordinal.unwrap_or(0))
            } else {
                None
            },
        )
    }

    /// Effective explicit rows in original ordinal order; package-wide rows are separate.
    pub fn step_entries<'a>(
        &'a self,
        lock_sha256: &'a str,
        normalized_package_digest: &'a aiperf_core::digest::artifact_digest::ArtifactDigest,
    ) -> impl Iterator<Item = &'a ImageLedgerEntry> {
        let key = |ordinal| {
            (
                lock_sha256.to_owned(),
                normalized_package_digest.as_str().to_owned(),
                Some(ordinal),
            )
        };
        self.entries
            .range(key(0)..=key(usize::MAX))
            .map(|(_, entry)| entry)
    }

    /// Validates each dense original source/member group once for this ledger snapshot.
    pub(crate) fn matching_program_bindings(
        &self,
        tasks: &[&crate::execution::task::harbor::BoundHarborTask],
    ) -> Vec<bool> {
        map_program_groups(tasks, |task| self.matches_program(task))
    }

    /// Complete original source/ordinal coverage and one consistent immutable Agent.
    /// Effective package-wide rows are sufficient only when every selected
    /// verifier genuinely has the recorded source and effective directory.
    pub fn matches_program(&self, task: &crate::execution::task::harbor::BoundHarborTask) -> bool {
        let manifest = &task.manifest;
        let rows: Vec<_> = self
            .step_entries(&manifest.lock_sha256, &manifest.normalized_package_digest)
            .collect();
        if rows.is_empty()
            && !crate::execution::task::selection::has_equivalent_program_verifier_sources(task)
        {
            return false;
        }
        let count = task.imported().map_or(1, |imported| {
            imported.package.execution_plan().steps().len()
        });
        if !rows.is_empty()
            && (rows.len() != count
                || rows
                    .iter()
                    .enumerate()
                    .any(|(ordinal, row)| row.authored_step_ordinal != Some(ordinal)))
        {
            return false;
        }
        if rows
            .windows(2)
            .any(|pair| !Self::same_agent(pair[0], pair[1]))
        {
            return false;
        }
        let Some(imported) = task.imported() else {
            return self
                .selected_entry_for(
                    &manifest.lock_sha256,
                    &manifest.normalized_package_digest,
                    None,
                )
                .is_some_and(|entry| entry.matches_verifier(task));
        };
        imported
            .package
            .execution_plan()
            .steps()
            .iter()
            .enumerate()
            .all(|(ordinal, step)| {
                let Ok(metadata) = crate::execution::task::selection::selected_verifier_metadata(
                    &imported.package,
                    step.verifier(),
                ) else {
                    return false;
                };
                self.selected_entry_for(
                    &manifest.lock_sha256,
                    &manifest.normalized_package_digest,
                    Some(ordinal),
                )
                .is_some_and(|entry| entry.matches_verifier_metadata(metadata.as_ref()))
            })
    }

    /// Exact Agent observations, excluding the selected verifier and row identity.
    pub fn same_agent(left: &ImageLedgerEntry, right: &ImageLedgerEntry) -> bool {
        left.built_image_id == right.built_image_id
            && left.image_id == right.image_id
            && left.os == right.os
            && left.architecture == right.architecture
            && left.uv == right.uv
            && left.built_size_bytes == right.built_size_bytes
            && left.size_bytes == right.size_bytes
            && left.emulation == right.emulation
            && left.agent_workdir == right.agent_workdir
    }
}

fn map_program_groups(
    tasks: &[&crate::execution::task::harbor::BoundHarborTask],
    mut validate: impl FnMut(&crate::execution::task::harbor::BoundHarborTask) -> bool,
) -> Vec<bool> {
    if !crate::execution::task::selection::has_complete_image_binding_order(tasks) {
        return vec![false; tasks.len()];
    }
    let mut matched = Vec::with_capacity(tasks.len());
    while let Some(first) = tasks.get(matched.len()) {
        let count = first.imported().map_or(1, |imported| {
            imported.package.execution_plan().steps().len()
        });
        matched.extend(std::iter::repeat_n(validate(first), count));
    }
    matched
}

/// One entry's digest: SHA-256 over a domain tag and its canonical
/// serialization.
pub fn entry_digest(entry: &ImageLedgerEntry) -> Result<String, serde_json::Error> {
    let mut hash = Sha256::new();
    hash.update(if entry.schema == PROGRAM_IMAGE_LEDGER_SCHEMA {
        b"aiperf:eval-image-ledger-entry-v3\0"
    } else {
        b"aiperf:eval-image-ledger-entry-v2\0"
    });
    hash.update(serde_json::to_vec(entry)?);
    Ok(format!("{:x}", hash.finalize()))
}

/// The ledger digest over the entries a run uses, in the run's task order:
/// SHA-256 over a domain tag and each entry's [`entry_digest`]. It enters the
/// comparability key and the eligibility key.
pub fn ledger_digest<'a>(entry_digests: impl IntoIterator<Item = &'a str>) -> String {
    let mut hash = Sha256::new();
    hash.update(b"aiperf:eval-image-ledger-v2\0");
    for digest in entry_digests {
        hash.update(digest.as_bytes());
        hash.update(b"\n");
    }
    format!("{:x}", hash.finalize())
}

/// The append side of a ledger: opens (or creates, 0600, no-follow) the file,
/// takes an exclusive advisory lock on it for the writer's lifetime (a
/// second concurrent writer is refused rather than interleaving or
/// truncating lines), drops a torn final line, and fsyncs every appended
/// line. Loading and appending refuse a pathname that no longer identifies
/// the locked file. These identity checks are point-in-time observations,
/// not pathname pinning: the advisory lock does not serialize later renames
/// by third parties.
pub struct ImageLedgerWriter {
    path: PathBuf,
    file: File,
    ledger: ImageLedger,
}

impl Drop for ImageLedgerWriter {
    fn drop(&mut self) {
        // Close-on-exec does not prevent a concurrent fork from retaining this
        // open file description until exec. Closing our fd alone can therefore
        // leave a dropped writer's lock held by an unrelated child. Unlock the
        // shared description at the ownership boundary instead.
        if let Err(error) = self.file.unlock() {
            tracing::warn!(%error, "failed to release image-ledger lock; closing its descriptor");
        }
    }
}

impl ImageLedgerWriter {
    /// Opens `path` for appending, creating it when absent, and locks it;
    /// the existing lines are read under the lock.
    pub fn open(path: &Path) -> Result<Self, ImageLedgerError> {
        let io = |source| ImageLedgerError::Io {
            path: path.to_owned(),
            source,
        };
        let file = match open_append(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                let file = create_new(path).map_err(io)?;
                sync_parent(path).map_err(io)?;
                file
            }
            Err(error) => return Err(io(error)),
        };
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(ImageLedgerError::Busy {
                    path: path.to_owned(),
                });
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(io(error)),
        }
        Self::load_locked(path, file)
    }

    /// Loads and repairs a file whose exclusive lock the caller already owns.
    fn load_locked(path: &Path, file: File) -> Result<Self, ImageLedgerError> {
        let io = |source| ImageLedgerError::Io {
            path: path.to_owned(),
            source,
        };
        // Own the locked file before any fallible loading or repair so errors
        // also release the shared description through Drop.
        let mut writer = Self {
            path: path.to_owned(),
            file,
            ledger: ImageLedger::default(),
        };
        ensure_path_identity(path, &writer.file)?;
        let ReadLines {
            entries,
            complete_len: valid_len,
            len,
            ..
        } = read_lines_from(path, writer.file.try_clone().map_err(io)?)?;
        if valid_len != len {
            tracing::warn!(
                ledger = %path.display(),
                torn_bytes = len - valid_len,
                "dropping the image ledger's torn final line"
            );
            writer
                .file
                .set_len(valid_len)
                .and_then(|()| writer.file.sync_all())
                .map_err(io)?;
        }
        writer.ledger = ImageLedger::from_entries(entries);
        Ok(writer)
    }

    /// The entries read at open plus every appended one.
    pub fn ledger(&self) -> &ImageLedger {
        &self.ledger
    }

    /// Appends one entry and fsyncs it before returning.
    pub fn append(&mut self, entry: ImageLedgerEntry) -> Result<(), ImageLedgerError> {
        validate_entry(&entry).map_err(|reason| ImageLedgerError::Corrupt {
            path: self.path.clone(),
            line: 0,
            reason,
        })?;
        let mut line = serde_json::to_vec(&entry).map_err(|error| ImageLedgerError::Corrupt {
            path: self.path.clone(),
            line: 0,
            reason: error.to_string(),
        })?;
        if line.len() > MAX_LINE_BYTES {
            return Err(ImageLedgerError::Corrupt {
                path: self.path.clone(),
                line: 0,
                reason: "entry exceeds the line bound".to_owned(),
            });
        }
        line.push(b'\n');
        ensure_path_identity(&self.path, &self.file)?;
        self.file
            .write_all(&line)
            .and_then(|()| self.file.sync_data())
            .map_err(|source| ImageLedgerError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.ledger.insert(entry);
        Ok(())
    }
}

/// A ledger file's decoded complete lines.
struct ReadLines {
    /// Every complete, non-empty line decoded.
    entries: Vec<ImageLedgerEntry>,
    /// The length of the newline-terminated prefix.
    complete_len: u64,
    /// The file length.
    len: u64,
    /// The number of newline-terminated lines (empty ones included).
    complete_lines: usize,
}

fn read_lines(path: &Path) -> Result<ReadLines, ImageLedgerError> {
    let io = |source| ImageLedgerError::Io {
        path: path.to_owned(),
        source,
    };
    let file = open_read(path).map_err(io)?;
    read_lines_from(path, file)
}

fn read_lines_from(path: &Path, mut file: File) -> Result<ReadLines, ImageLedgerError> {
    let io = |source| ImageLedgerError::Io {
        path: path.to_owned(),
        source,
    };
    file.rewind().map_err(io)?;
    let mut bytes = Vec::new();
    file.take(MAX_LEDGER_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > MAX_LEDGER_BYTES {
        return Err(ImageLedgerError::Corrupt {
            path: path.to_owned(),
            line: 0,
            reason: "the ledger exceeds its size bound".to_owned(),
        });
    }
    let complete_len = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    let mut entries = Vec::new();
    for (index, line) in bytes[..complete_len]
        .split(|byte| *byte == b'\n')
        .enumerate()
    {
        if line.is_empty() {
            continue;
        }
        let corrupt = |reason: String| ImageLedgerError::Corrupt {
            path: path.to_owned(),
            line: index + 1,
            reason,
        };
        if line.len() > MAX_LINE_BYTES {
            return Err(corrupt("line exceeds the line bound".to_owned()));
        }
        let entry: ImageLedgerEntry =
            serde_json::from_slice(line).map_err(|error| corrupt(error.to_string()))?;
        validate_entry(&entry).map_err(corrupt)?;
        entries.push(entry);
    }
    Ok(ReadLines {
        entries,
        complete_len: complete_len as u64,
        len: bytes.len() as u64,
        complete_lines: bytes[..complete_len]
            .iter()
            .filter(|byte| **byte == b'\n')
            .count(),
    })
}

fn ensure_path_identity(path: &Path, file: &File) -> Result<(), ImageLedgerError> {
    let io = |source| ImageLedgerError::Io {
        path: path.to_owned(),
        source,
    };
    let named = open_read(path).map_err(io)?;
    if same_identity(file, &named).map_err(io)? {
        return Ok(());
    }
    Err(io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "the ledger path no longer names the locked file",
    )))
}

#[cfg(unix)]
fn same_identity(left: &File, right: &File) -> std::io::Result<bool> {
    use std::os::unix::fs::MetadataExt as _;
    let left = left.metadata()?;
    let right = right.metadata()?;
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(windows)]
fn same_identity(left: &File, right: &File) -> std::io::Result<bool> {
    Ok(aiperf_core::fsio::windows_nt::file_identity(left)?
        == aiperf_core::fsio::windows_nt::file_identity(right)?)
}

#[cfg(not(any(unix, windows)))]
fn same_identity(_left: &File, _right: &File) -> std::io::Result<bool> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "image-ledger identity verification is unsupported on this platform",
    ))
}

/// Accepts only the current schema and unmodified built images.
pub fn validate_entry(entry: &ImageLedgerEntry) -> Result<(), String> {
    if !matches!(
        (entry.schema.as_str(), entry.authored_step_ordinal),
        (IMAGE_LEDGER_SCHEMA, None) | (PROGRAM_IMAGE_LEDGER_SCHEMA, Some(_))
    ) {
        return Err("schema and authored step presence differ".into());
    }
    if entry.image_id != entry.built_image_id {
        return Err("the run image is not the built image".to_owned());
    }
    if let Some(workdir) = &entry.agent_workdir
        && !crate::execution::task::image::workdir::validate(workdir.clone())
            .is_ok_and(|canonical| canonical == *workdir)
    {
        return Err("invalid Agent command directory".into());
    }
    if let Some(image) = &entry.verifier {
        if let Some(selection) = &image.image_selection {
            selection
                .validate()
                .map_err(|_| "invalid verifier image selection".to_owned())?;
            if selection.image_id() != image.image_id
                || (selection.observed_platform().is_none()
                    && !matches!(image.emulation, Some(ImageEmulation::Unrecorded)))
            {
                return Err(
                    "verifier selection identity or unrecorded platform state differs".into(),
                );
            }
        } else if matches!(image.emulation, Some(ImageEmulation::Unrecorded)) {
            return Err("unrecorded qualified platform requires its image selection".into());
        }
    }
    if entry.verifier.as_ref().is_some_and(|image| {
        image.image_id != image.built_image_id
            || !image.workdir.starts_with('/')
            || image.workdir.contains('\0')
            || image
                .workdir
                .split('/')
                .any(|part| matches!(part, "." | ".."))
    }) {
        return Err(
            "a verifier record modifies its built image or has an invalid workdir".to_owned(),
        );
    }
    Ok(())
}

#[cfg(unix)]
fn create_new(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_APPEND)
        .mode(0o600)
        .open(path)
}

#[cfg(windows)]
fn open_windows_no_follow(
    options: &mut std::fs::OpenOptions,
    path: &Path,
) -> std::io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let file = options
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    aiperf_core::fsio::windows_nt::ensure_kind(&file, false)?;
    Ok(file)
}

#[cfg(windows)]
fn create_new(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).append(true).create_new(true);
    open_windows_no_follow(&mut options, path)
}

#[cfg(not(any(unix, windows)))]
fn create_new(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(true)
        .open(path)
}

#[cfg(unix)]
fn open_append(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_APPEND)
        .open(path)
}

#[cfg(windows)]
fn open_append(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).append(true);
    open_windows_no_follow(&mut options, path)
}

#[cfg(not(any(unix, windows)))]
fn open_append(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)
}

#[cfg(unix)]
fn open_read(path: &Path) -> std::io::Result<File> {
    aiperf_core::fsio::artifact_file::open_no_follow(path)
}

#[cfg(windows)]
fn open_read(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    open_windows_no_follow(&mut options, path)
}

#[cfg(not(any(unix, windows)))]
fn open_read(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Fsyncs the directory holding `path` on Unix, so a new file's entry is
/// durable. Windows stdlib has no supported directory flush; file sync and
/// identity checks remain, but directory durability is not claimed.
fn sync_parent(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        match path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            Some(parent) => File::open(parent)?.sync_all(),
            None => Ok(()),
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(task: &str) -> ImageLedgerEntry {
        ImageLedgerEntry {
            agent_workdir: None,
            authored_step_ordinal: None,
            schema: IMAGE_LEDGER_SCHEMA.to_owned(),
            task: task.to_owned(),
            ordinal: 0,
            lock_sha256: "lock".to_owned(),
            normalized_package_digest: format!("blake3:{task}"),
            built_image_id: "sha256:built".to_owned(),
            image_id: "sha256:built".to_owned(),
            os: "linux".to_owned(),
            architecture: "amd64".to_owned(),
            uv: UvRecord {
                version: None,
                path: None,
                is_proven: true,
            },
            built_size_bytes: 1000,
            size_bytes: 1000,
            emulation: None,
            verifier: None,
        }
    }

    #[test]
    fn agent_workdir_uses_original_task_validation_without_rewriting_ledger_bytes() {
        let mut row = entry("workdir");
        validate_entry(&row).unwrap();
        for workdir in ["/", "/test bed/深い", "/testbed//", "/name.."] {
            row.agent_workdir = Some(workdir.to_owned());
            assert_eq!(
                crate::execution::task::image::workdir::validate(workdir.to_owned()).unwrap(),
                workdir
            );
            validate_entry(&row).unwrap();
            assert_eq!(row.agent_workdir.as_deref(), Some(workdir));
        }
        assert_eq!(
            crate::execution::task::image::workdir::validate(String::new()).unwrap(),
            "/"
        );
        for workdir in ["", "relative", "/./", "/testbed/..", "/test\0bed"] {
            row.agent_workdir = Some(workdir.to_owned());
            assert!(validate_entry(&row).is_err(), "{workdir:?}");
            assert_eq!(row.agent_workdir.as_deref(), Some(workdir));
        }
    }

    #[test]
    fn stable_snapshot_validation_count_tracks_original_groups_not_bindings() {
        let first = crate::runs::trial::images::program_tests::bindings(&[None; 64]);
        let second = crate::runs::trial::images::program_tests::bindings(&[None; 64]);
        let tasks = first.iter().chain(&second).collect::<Vec<_>>();
        let mut ledger = ImageLedger::default();
        for task in &tasks {
            let mut row = entry("group");
            row.lock_sha256 = task.manifest.lock_sha256.clone();
            row.normalized_package_digest =
                task.manifest.normalized_package_digest.as_str().to_owned();
            row.schema = PROGRAM_IMAGE_LEDGER_SCHEMA.to_owned();
            row.authored_step_ordinal = Some(task.original_step().ordinal());
            row.agent_workdir = Some(task.manifest.workdir.clone());
            ledger.insert(row);
        }
        let mut validations = 0;
        let matches = map_program_groups(&tasks, |task| {
            validations += 1;
            ledger.matches_program(task)
        });
        assert_eq!(tasks.len(), 128);
        assert_eq!(validations, 2);
        assert!(matches.iter().all(|matched| *matched));
        ledger.entries.remove(&(
            first[0].manifest.lock_sha256.clone(),
            first[0]
                .manifest
                .normalized_package_digest
                .as_str()
                .to_owned(),
            Some(63),
        ));
        validations = 0;
        let matches = map_program_groups(&tasks, |task| {
            validations += 1;
            ledger.matches_program(task)
        });
        assert_eq!(validations, 2);
        assert!(matches[..64].iter().all(|matched| !matched));
    }

    #[test]
    fn explicit_row_range_is_confined_to_exact_lock_package_and_present_ordinals() {
        let package = aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"selected");
        let mut ledger = ImageLedger::default();
        for lock in ["before", "selected", "selected-after"] {
            for digest in [
                package.clone(),
                aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"foreign"),
            ] {
                for ordinal in [None, Some(0), Some(3), Some(usize::MAX)] {
                    let mut row = entry("range");
                    row.lock_sha256 = lock.to_owned();
                    row.normalized_package_digest = digest.as_str().to_owned();
                    row.authored_step_ordinal = ordinal;
                    ledger.insert(row);
                }
            }
        }
        assert_eq!(
            ledger
                .step_entries("selected", &package)
                .map(|row| row.authored_step_ordinal)
                .collect::<Vec<_>>(),
            [Some(0), Some(3), Some(usize::MAX)]
        );
        assert!(ledger.step_entries("absent", &package).next().is_none());
    }

    #[test]
    fn qualified_unknown_verifier_keeps_inspection_facts_and_explicit_unrecorded_state() {
        let id = format!("sha256:{}", "c".repeat(64));
        let mut row = entry("qualified-verifier");
        row.verifier = Some(VerifierImageLedgerEntry {
            source_digest: aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(
                b"checker",
            ),
            built_image_id: id.clone(),
            image_id: id.clone(),
            image_selection: None,
            compose_cache_observation: None,
            workdir: "/authored-checker".into(),
            os: "linux".into(),
            architecture: "amd64".into(),
            uv: row.uv.clone(),
            built_size_bytes: 1000,
            size_bytes: 1000,
            emulation: None,
        });
        let older_shape = serde_json::to_value(&row).unwrap();
        assert!(older_shape["verifier"].get("image_selection").is_none());
        assert!(older_shape["verifier"].get("emulation").is_none());
        assert!(
            older_shape["verifier"]
                .get("compose_cache_observation")
                .is_none()
        );
        let decoded: ImageLedgerEntry = serde_json::from_value(older_shape.clone()).unwrap();
        assert_eq!(serde_json::to_value(&decoded).unwrap(), older_shape);
        let older_shape_digest = entry_digest(&row).unwrap();
        let verifier = row.verifier.as_mut().unwrap();
        verifier.image_selection = Some(
            crate::execution::contracts::execution::DockerImageSelection::new(
                id,
                "linux/arm64/v8".into(),
                "/image-native-checker".into(),
                None,
                None,
            )
            .unwrap(),
        );
        verifier.emulation = Some(ImageEmulation::Unrecorded);
        verifier.compose_cache_observation = Some(crate::execution::contracts::execution::ComposeCacheObservation::PhysicalExistenceFallbackUnproven);
        validate_entry(&row).unwrap();
        let encoded = serde_json::to_value(&row).unwrap();
        assert_eq!(encoded["verifier"]["os"], "linux");
        assert_eq!(
            encoded["verifier"]["architecture"], "amd64",
            "unqualified inspection facts are not rewritten into selected facts"
        );
        assert_eq!(encoded["verifier"]["emulation"], "unrecorded");
        assert!(encoded["verifier"]["image_selection"]["observed_platform"].is_null());
        assert_eq!(encoded["verifier"]["workdir"], "/authored-checker");
        assert_eq!(
            encoded["verifier"]["image_selection"]["working_directory"],
            "/image-native-checker"
        );
        assert_ne!(entry_digest(&row).unwrap(), older_shape_digest);
        let decoded: ImageLedgerEntry = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, row);
        let prepared = decoded
            .verifier
            .as_ref()
            .unwrap()
            .prepared_image(entry_digest(&decoded).unwrap());
        assert_eq!(prepared.emulation, Some(ImageEmulation::Unrecorded));
        assert_eq!(prepared.compose_cache_observation, Some(crate::execution::contracts::execution::ComposeCacheObservation::PhysicalExistenceFallbackUnproven));
        assert!(
            prepared
                .image_selection
                .unwrap()
                .observed_platform()
                .is_none()
        );
        row.verifier.as_mut().unwrap().emulation = None;
        assert!(
            validate_entry(&row).is_err(),
            "unknown selected platform cannot be relabelled native"
        );
    }

    fn reopen(path: &Path) -> ImageLedgerWriter {
        ImageLedgerWriter::open(path)
            .expect("the ledger reopens immediately after its writer drops")
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn writer_drop_releases_lock_while_a_child_holds_the_open_file_description() {
        struct Holder(std::process::Child);
        impl Drop for Holder {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        writer.append(entry("a")).unwrap();
        // Preserve the same OFD across exec without changing parent CLOEXEC
        // flags, deterministically extending the sibling-fork/pre-exec window.
        let mut holder = Holder(
            std::process::Command::new("/bin/sleep")
                .arg("30")
                .stdin(writer.file.try_clone().unwrap())
                .spawn()
                .unwrap(),
        );
        assert_eq!(
            std::fs::read_link(format!("/proc/{}/fd/0", holder.0.id())).unwrap(),
            path.canonicalize().unwrap()
        );
        assert!(matches!(
            ImageLedgerWriter::open(&path),
            Err(ImageLedgerError::Busy { .. })
        ));
        drop(writer);
        assert!(holder.0.try_wait().unwrap().is_none());
        let mut next = reopen(&path);
        assert_eq!(next.ledger().entries.len(), 1);
        next.append(entry("b")).unwrap();
        assert!(holder.0.try_wait().unwrap().is_none());
        // Closing the old inheritor must not release the new writer's OFD.
        drop(holder);
        assert!(matches!(
            ImageLedgerWriter::open(&path),
            Err(ImageLedgerError::Busy { .. })
        ));
        drop(next);
        assert_eq!(reopen(&path).ledger().entries.len(), 2);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn failed_load_releases_lock_while_a_child_holds_the_open_file_description() {
        struct Holder(std::process::Child);
        impl Drop for Holder {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }

        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        std::fs::write(&path, b"{}\n").unwrap();
        let file = open_append(&path).unwrap();
        file.try_lock().unwrap();
        // Exercise open's post-lock constructor with a deterministic inheritor;
        // a plain close on its error path cannot release this shared OFD.
        let mut holder = Holder(
            std::process::Command::new("/bin/sleep")
                .arg("30")
                .stdin(file.try_clone().unwrap())
                .spawn()
                .unwrap(),
        );
        assert_eq!(
            std::fs::read_link(format!("/proc/{}/fd/0", holder.0.id())).unwrap(),
            path.canonicalize().unwrap()
        );
        let error = ImageLedgerWriter::load_locked(&path, file)
            .err()
            .expect("the invalid entry refuses construction");
        assert!(matches!(error, ImageLedgerError::Corrupt { .. }), "{error}");
        assert!(holder.0.try_wait().unwrap().is_none());
        std::fs::write(&path, b"").unwrap();
        let mut next = reopen(&path);
        next.append(entry("a")).unwrap();
        assert!(holder.0.try_wait().unwrap().is_none());
        drop(holder);
        assert!(matches!(
            ImageLedgerWriter::open(&path),
            Err(ImageLedgerError::Busy { .. })
        ));
        drop(next);
        assert_eq!(reopen(&path).ledger().entries.len(), 1);
    }

    #[test]
    fn appended_entries_read_back_and_the_last_line_per_task_wins() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        writer.append(entry("a")).unwrap();
        writer.append(entry("b")).unwrap();
        let mut latest = entry("a");
        latest.uv.path = Some("/updated/uv".to_owned());
        writer.append(latest).unwrap();
        let ledger = ImageLedger::read(&path, false).unwrap();
        assert_eq!(ledger.entries.len(), 2);
        let a = &ledger.entries[&("lock".to_owned(), "blake3:a".to_owned(), None)];
        assert_eq!(
            a.uv.path.as_deref(),
            Some("/updated/uv"),
            "the later line wins"
        );
        // A second writer is refused while the first holds the ledger.
        let busy = ImageLedgerWriter::open(&path).err().expect("refused");
        assert!(matches!(busy, ImageLedgerError::Busy { .. }), "{busy}");
        drop(writer);
        // Reopening keeps the entries and appends after them.
        let reopened = reopen(&path);
        assert_eq!(reopened.ledger().entries.len(), 2);
    }

    #[cfg(windows)]
    #[test]
    fn windows_writer_reopens_a_nonempty_ledger_for_append() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        writer.append(entry("a")).unwrap();
        drop(writer);

        let mut writer = reopen(&path);
        assert_eq!(writer.ledger().entries.len(), 1);
        writer.append(entry("b")).unwrap();
        drop(writer);
        assert_eq!(ImageLedger::read(&path, false).unwrap().entries.len(), 2);
    }

    #[test]
    fn a_torn_final_line_is_dropped_by_the_writer_and_refused_by_readers() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        writer.append(entry("a")).unwrap();
        drop(writer);
        let mut file = open_append(&path).unwrap();
        // A hand-inserted empty line still counts toward the reported line.
        file.write_all(b"\n{\"schema\":").unwrap();
        drop(file);
        let error = ImageLedger::read(&path, false).unwrap_err();
        assert!(error.to_string().contains("torn final line"), "{error}");
        assert!(error.to_string().contains("line 3:"), "{error}");
        let writer = reopen(&path);
        assert_eq!(writer.ledger().entries.len(), 1);
        ImageLedger::read(&path, false).expect("the writer repaired the torn line");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn loading_refuses_a_replaced_path_without_repairing_the_locked_inode() {
        let mut valid_replacement = serde_json::to_vec(&entry("replacement")).unwrap();
        valid_replacement.push(b'\n');
        for replacement in [valid_replacement, b"{\"schema\":".to_vec()] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("images.jsonl");
            let moved = root.path().join("original.jsonl");
            let mut original = serde_json::to_vec(&entry("original")).unwrap();
            original.push(b'\n');
            std::fs::write(&path, &original).unwrap();
            let file = open_append(&path).unwrap();
            file.try_lock().unwrap();
            std::fs::rename(&path, &moved).unwrap();
            std::fs::write(&path, &replacement).unwrap();

            let error = ImageLedgerWriter::load_locked(&path, file)
                .err()
                .expect("a replacement cannot be loaded through the original lock");
            assert!(
                error
                    .to_string()
                    .contains("no longer names the locked file"),
                "{error}"
            );
            assert_eq!(std::fs::read(&moved).unwrap(), original);
            assert_eq!(std::fs::read(&path).unwrap(), replacement);
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn append_refuses_a_path_replaced_after_the_writer_opened() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let moved = root.path().join("original.jsonl");
        let mut original = serde_json::to_vec(&entry("original")).unwrap();
        original.push(b'\n');
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        writer.append(entry("original")).unwrap();
        std::fs::rename(&path, &moved).unwrap();
        let mut replacement = serde_json::to_vec(&entry("replacement")).unwrap();
        replacement.push(b'\n');
        std::fs::write(&path, &replacement).unwrap();

        let error = writer.append(entry("new")).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no longer names the locked file"),
            "{error}"
        );
        assert_eq!(writer.ledger().entries.len(), 1);
        drop(writer);
        assert_eq!(std::fs::read(&path).unwrap(), replacement);
        assert_eq!(std::fs::read(&moved).unwrap(), original);
    }

    #[cfg(unix)]
    #[test]
    fn append_refuses_a_fifo_replacement_without_blocking() {
        const CHILD_ENV: &str = "AIPERF_IMAGE_LEDGER_FIFO_REPLACEMENT_CHILD";
        let test_name = concat!(
            module_path!(),
            "::append_refuses_a_fifo_replacement_without_blocking"
        );
        if std::env::var_os(CHILD_ENV).is_some() {
            use std::os::unix::{ffi::OsStrExt as _, fs::FileTypeExt as _};
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("images.jsonl");
            let moved = root.path().join("original.jsonl");
            let mut writer = ImageLedgerWriter::open(&path).unwrap();
            writer.append(entry("original")).unwrap();
            let original = std::fs::read(&path).unwrap();
            std::fs::rename(&path, &moved).unwrap();
            let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
            // SAFETY: `name` is NUL-terminated and this fresh path does not exist.
            assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);

            writer.append(entry("new")).unwrap_err();
            assert_eq!(writer.ledger().entries.len(), 1);
            assert_eq!(std::fs::read(&moved).unwrap(), original);
            assert!(
                std::fs::symlink_metadata(&path)
                    .unwrap()
                    .file_type()
                    .is_fifo()
            );
            return;
        }

        use std::process::{Command, Stdio};
        use std::time::Duration;
        use wait_timeout::ChildExt as _;
        let name = test_name.split_once("::").unwrap().1;
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let stdout_reader = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut stdout, &mut bytes).unwrap();
            bytes
        });
        let stderr_reader = std::thread::spawn(move || {
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut stderr, &mut bytes).unwrap();
            bytes
        });
        let status = match child.wait_timeout(Duration::from_secs(120)).unwrap() {
            Some(status) => status,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                let stdout = stdout_reader.join().unwrap();
                let stderr = stderr_reader.join().unwrap();
                let stdout = String::from_utf8_lossy(&stdout);
                let stderr = String::from_utf8_lossy(&stderr);
                panic!("FIFO append blocked for 120 seconds: {stdout}{stderr}");
            }
        };
        let stdout = stdout_reader.join().unwrap();
        let stderr = stderr_reader.join().unwrap();
        let stdout = String::from_utf8_lossy(&stdout);
        let stderr = String::from_utf8_lossy(&stderr);
        assert!(
            status.success() && stdout.contains("test result: ok. 1 passed;"),
            "FIFO replacement child must execute one passing test: {stdout}{stderr}"
        );
    }

    #[test]
    fn inconsistent_entries_are_refused() {
        let mut other_image = entry("a");
        other_image.image_id = "sha256:other".to_owned();
        let mut prior_schema = entry("a");
        prior_schema.schema = "aiperf.eval.image/1".to_owned();
        for (bad, reason) in [
            (other_image, "not the built image"),
            (prior_schema, "schema"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("images.jsonl");
            let mut line = serde_json::to_vec(&bad).unwrap();
            line.push(b'\n');
            std::fs::write(&path, line).unwrap();
            let error = ImageLedger::read(&path, false).unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
        }
    }

    #[test]
    fn inconsistent_entries_cannot_be_appended_or_enter_the_live_ledger() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut writer = ImageLedgerWriter::open(&path).unwrap();
        let mut modified = entry("a");
        modified.image_id = "sha256:other".to_owned();
        assert!(writer.append(modified).is_err());
        let mut previous = entry("a");
        previous.schema = "aiperf.eval.image/1".to_owned();
        assert!(writer.append(previous).is_err());
        assert!(writer.ledger().entries.is_empty());
        assert!(std::fs::read(&path).unwrap().is_empty());
    }

    #[test]
    fn unknown_fields_and_symlinks_are_refused() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("images.jsonl");
        let mut value = serde_json::to_value(entry("a")).unwrap();
        value["extra"] = serde_json::Value::Bool(true);
        std::fs::write(&path, format!("{value}\n")).unwrap();
        assert!(ImageLedger::read(&path, false).is_err());
        #[cfg(unix)]
        {
            let link = root.path().join("link.jsonl");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(ImageLedger::read(&link, false).is_err());
            assert!(ImageLedgerWriter::open(&link).is_err());
        }
        let missing = root.path().join("missing.jsonl");
        assert!(ImageLedger::read(&missing, false).is_err());
        assert!(ImageLedger::read(&missing, true).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn windows_symlinks_are_refused_without_touching_their_targets() {
        use std::os::windows::fs::symlink_file;
        fn assert_invalid_input(error: ImageLedgerError) {
            match error {
                ImageLedgerError::Io { source, .. } => {
                    assert_eq!(source.kind(), std::io::ErrorKind::InvalidInput);
                }
                other => panic!("expected an InvalidInput I/O error, got {other}"),
            }
        }

        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("target.jsonl");
        let link = root.path().join("images.jsonl");
        let mut bytes = serde_json::to_vec(&entry("a")).unwrap();
        bytes.push(b'\n');
        std::fs::write(&target, &bytes).unwrap();
        assert_eq!(ImageLedger::read(&target, false).unwrap().entries.len(), 1);
        drop(open_read(&target).unwrap());
        drop(open_append(&target).unwrap());
        symlink_file(&target, &link).unwrap();

        assert_eq!(
            open_read(&link).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_eq!(
            open_append(&link).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        assert_invalid_input(ImageLedger::read(&link, false).unwrap_err());
        assert_invalid_input(
            ImageLedgerWriter::open(&link)
                .err()
                .expect("the writer refuses the link"),
        );
        assert_eq!(std::fs::read(&target).unwrap(), bytes);

        bytes.extend_from_slice(b"{\"schema\":");
        std::fs::write(&target, &bytes).unwrap();
        assert_invalid_input(
            ImageLedgerWriter::open(&link)
                .err()
                .expect("the writer refuses the link"),
        );
        assert_eq!(
            std::fs::read(&target).unwrap(),
            bytes,
            "a refused writer must not repair the link target"
        );
    }

    #[test]
    fn the_digest_covers_entry_content_and_order() {
        let a = entry_digest(&entry("a")).unwrap();
        let b = entry_digest(&entry("b")).unwrap();
        let ab = ledger_digest([a.as_str(), b.as_str()]);
        assert_ne!(ab, ledger_digest([b.as_str(), a.as_str()]));
        let mut changed = entry("a");
        changed.image_id = "sha256:other".to_owned();
        let changed = entry_digest(&changed).unwrap();
        assert_ne!(ab, ledger_digest([changed.as_str(), b.as_str()]));
        assert_eq!(ab, ledger_digest([a.as_str(), b.as_str()]));
    }

    #[test]
    fn historical_singleton_canonical_bytes_and_digest_are_unchanged() {
        const ORIGINAL: &str = r#"{"schema":"aiperf.eval.image/2","task":"a","ordinal":0,"lock_sha256":"lock","normalized_package_digest":"blake3:a","built_image_id":"sha256:built","image_id":"sha256:built","os":"linux","architecture":"amd64","uv":{"version":null,"path":null,"is_proven":true},"built_size_bytes":1000,"size_bytes":1000}"#;
        let row = entry("a");
        assert_eq!(serde_json::to_string(&row).unwrap(), ORIGINAL);
        assert_eq!(
            entry_digest(&row).unwrap(),
            "7a8e264e8cee9e5b1f9ec7aeb92e1981d9ad7ad50de7d547bd46755efd47bddd"
        );
        let decoded: ImageLedgerEntry = serde_json::from_str(ORIGINAL).unwrap();
        assert_eq!(decoded, row);
        assert_eq!(entry_digest(&decoded).unwrap(), entry_digest(&row).unwrap());
    }

    #[test]
    fn emulation_is_recorded_only_when_the_daemon_emulates_the_image() {
        let native = entry("a");
        let line = serde_json::to_string(&native).unwrap();
        assert!(
            !line.contains("emulation"),
            "a native line keeps its pre-emulation bytes: {line}"
        );
        assert!(
            !line.contains("\"verifier\""),
            "agent-only ledger bytes omit the extension"
        );
        assert_eq!(native.prepared_image().unwrap().emulation, None);

        let mut emulated = entry("a");
        emulated.emulation = Some(ImageEmulation::Amd64OnArm64);
        let line = serde_json::to_string(&emulated).unwrap();
        assert!(line.contains(r#""emulation":"amd64_on_arm64""#), "{line}");
        let decoded: ImageLedgerEntry = serde_json::from_str(&line).unwrap();
        assert_eq!(decoded, emulated);
        assert_eq!(
            decoded.prepared_image().unwrap().emulation,
            Some(ImageEmulation::Amd64OnArm64)
        );
        // The emulated row binds a different identity than the native one, so
        // the ledger digest keeps emulated runs out of native comparability.
        assert_ne!(
            entry_digest(&native).unwrap(),
            entry_digest(&emulated).unwrap()
        );
        assert!(
            serde_json::from_str::<ImageLedgerEntry>(
                &line.replace("amd64_on_arm64", "arm64_on_amd64")
            )
            .is_err(),
            "an unknown emulation label is refused, never trusted"
        );

        // Any other platform pair records both platforms, and only the exact
        // label `between` produces decodes.
        let mut cross = entry("a");
        cross.emulation = ImageEmulation::between(("linux", "386"), ("linux", "amd64")).unwrap();
        let line = serde_json::to_string(&cross).unwrap();
        assert!(
            line.contains(r#""emulation":"linux/386_on_linux/amd64""#),
            "{line}"
        );
        assert_eq!(
            serde_json::from_str::<ImageLedgerEntry>(&line).unwrap(),
            cross
        );
        for corrupt in [
            "linux/amd64_on_linux/arm64",
            "linux/amd64_on_linux/amd64",
            "linux/386_on_linux/x86_64",
            "linux/386_on_Linux/amd64",
        ] {
            assert!(
                serde_json::from_str::<ImageLedgerEntry>(
                    &line.replace("linux/386_on_linux/amd64", corrupt)
                )
                .is_err(),
                "{corrupt} is not a canonical label"
            );
        }
    }
}
