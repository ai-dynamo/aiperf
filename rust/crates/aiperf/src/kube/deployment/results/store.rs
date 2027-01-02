// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Results-service storage for pushed public eval report generations.
//!
//! The store is digest-verified and no-replace: a manifest fixes the complete
//! allowlisted member digest/length membership first, and member bytes are
//! accepted only when they exactly match that fixed identity. Identical re-
//! uploads are idempotent holds; contradictory bytes are permanent conflicts.
//! Writes use unique temporary files, fsync and no-replace hard links beneath
//! the eval results root; reads are bounded and refuse symlinks. Nothing here
//! establishes result or release authority: a stored generation is provisional
//! until a validated result receipt binds its manifest digest (see [`crate::kube::deployment::results::seal`]).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use aiperf_eval::model::report::generation::{PublicBlob, PublicMember, ReportGeneration};
use sha2::{Digest, Sha256};

use crate::kube::deployment::results::key::GenerationKey;
use crate::kube::deployment::results::paths::{
    open_strict, read_strict, snapshot_file, verify_file,
};

/// Serialized manifest bound, matching the publisher's own limit.
pub const MAX_MANIFEST_BYTES: u64 = 1 << 20;

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// SHA-256 of exact bytes as bare lowercase hex, matching the report vocabulary.
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Store operation failure; diagnostics never echo stored or uploaded content.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// Stored immutable bytes disagree with an uploaded re-publication.
    #[error("stored immutable eval generation bytes disagree with the upload")]
    Conflict,
    /// A member was offered before its binding manifest was stored.
    #[error("eval public generation manifest must be stored before its members")]
    ManifestMissing,
    /// Offered bytes are not the manifest-bound member identity.
    #[error("eval public member bytes do not match the stored manifest identity")]
    MemberMismatch,
    /// Existing storage fails integrity; retryable service fault, not bad input.
    #[error("stored eval public generation fails integrity")]
    RawCorruption,
    /// Uploaded bytes failed structural validation.
    #[error("invalid eval public generation at {path}: {reason}")]
    Invalid {
        /// Storage path that failed validation.
        path: String,
        /// Content-free rejection reason.
        reason: String,
    },
    /// Filesystem failure beneath the eval results root.
    #[error("eval results store {operation} failed at {path}: {source}")]
    Io {
        /// Operation in progress.
        operation: &'static str,
        /// Storage path involved.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
}

impl StoreError {
    fn io(operation: &'static str, path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            operation,
            path: path.display().to_string(),
            source,
        }
    }

    fn invalid(path: &Path, reason: impl Into<String>) -> Self {
        Self::Invalid {
            path: path.display().to_string(),
            reason: reason.into(),
        }
    }
}

/// Outcome of an idempotent manifest upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestStored {
    /// SHA-256 of the exact stored manifest bytes.
    pub manifest_sha256: String,
    /// True when identical bytes were already held and nothing was re-stored.
    pub held: bool,
}

/// Outcome of an idempotent member upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberStored {
    /// Manifest-bound SHA-256 of the member bytes.
    pub sha256: String,
    /// True when identical bytes were already held and nothing was re-stored.
    pub held: bool,
}

/// Per-member held state for one stored generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldMember {
    /// Manifest-declared exact byte count.
    pub bytes: u64,
    /// Manifest-declared SHA-256.
    pub sha256: String,
    /// Whether the exact blob is currently held.
    pub held: bool,
}

/// Held state of one stored generation; completeness is derived, not trusted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldGeneration {
    /// SHA-256 of the exact stored manifest bytes.
    pub manifest_sha256: String,
    /// Every allowlisted member's declared identity and held state.
    pub members: BTreeMap<PublicMember, HeldMember>,
}

impl HeldGeneration {
    /// Whether every manifest-declared member blob is currently held.
    pub fn is_complete(&self) -> bool {
        self.members.values().all(|member| member.held)
    }
}

/// Digest-addressed, no-replace store for one results-service eval subtree.
#[derive(Clone, Debug)]
pub struct EvalResultsStore {
    root: PathBuf,
}

pub(crate) fn open_no_follow(path: &Path) -> std::io::Result<File> {
    // Reject special files before open; on Unix NONBLOCK also closes the
    // check/open FIFO-swap hang. Regular artifact reads remain blocking.
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)?;
        if !file.metadata()?.is_file() {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(file)
    }
    #[cfg(not(unix))]
    {
        OpenOptions::new().read(true).open(path)
    }
}

pub(crate) fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, StoreError> {
    let file = open_no_follow(path).map_err(|error| StoreError::io("opening", path, error))?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| StoreError::io("reading", path, error))?;
    if bytes.len() as u64 > limit {
        return Err(StoreError::invalid(path, "stored bytes exceed their bound"));
    }
    Ok(bytes)
}

fn sync_directory(path: &Path) -> Result<(), StoreError> {
    File::open(path)
        .and_then(|file| file.sync_all())
        .map_err(|error| StoreError::io("syncing", path, error))
}

fn directory(path: &Path) -> Result<(), StoreError> {
    let builder = fs::DirBuilder::new();
    #[cfg(unix)]
    let mut builder = builder;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(StoreError::io("creating", path, error)),
    }
    if !fs::symlink_metadata(path)
        .map_err(|error| StoreError::io("checking", path, error))?
        .is_dir()
    {
        return Err(StoreError::invalid(
            path,
            "store segment is not a real directory",
        ));
    }
    sync_directory(path)?;
    if let Some(parent) = path.parent() {
        sync_directory(parent)?;
    }
    Ok(())
}

/// Writes `bytes` no-replace at `path`, returning whether identical bytes were
/// already held. A same-path hard-link loser re-verifies against the stored
/// winner rather than trusting the create race outcome.
fn immutable(path: &Path, bytes: &[u8]) -> Result<bool, StoreError> {
    if fs::symlink_metadata(path).is_ok() {
        if read_bounded(path, bytes.len() as u64)
            .map_err(|error| StoreError::io("reading", path, std::io::Error::other(error)))?
            != bytes
        {
            return Err(StoreError::Conflict);
        }
        // A previous trial may have linked this inode but failed before
        // syncing its directory. Re-establish durability before reporting held.
        open_no_follow(path)
            .and_then(|file| file.sync_all())
            .map_err(|error| StoreError::io("syncing", path, error))?;
        if let Some(parent) = path.parent() {
            sync_directory(parent)?;
        }
        return Ok(true);
    }
    let temporary = path.with_extension(format!(
        "pending-{}-{}",
        std::process::id(),
        TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let written = (|| {
        let mut file = options
            .open(&temporary)
            .map_err(|error| StoreError::io("creating", &temporary, error))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| StoreError::io("writing", &temporary, error))?;
        // Link is no-replace: stored generation bytes are never overwritten.
        match fs::hard_link(&temporary, path) {
            Ok(()) => Ok(false),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if read_bounded(path, bytes.len() as u64).map_err(|error| {
                    StoreError::io("reading", path, std::io::Error::other(error))
                })? != bytes
                {
                    return Err(StoreError::Conflict);
                }
                Ok(true)
            }
            Err(error) => Err(StoreError::io("publishing", path, error)),
        }
    })();
    let removal = fs::remove_file(&temporary);
    let held = written?;
    removal.map_err(|error| StoreError::io("removing", &temporary, error))?;
    sync_directory(
        path.parent()
            .ok_or_else(|| StoreError::invalid(path, "store path has no parent directory"))?,
    )?;
    Ok(held)
}

impl EvalResultsStore {
    /// A store rooted at the results service's eval subtree, created on write.
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    fn run_segments<'a>(&self, key: &'a GenerationKey) -> [&'a str; 3] {
        [
            key.eval.namespace.as_str(),
            key.eval.name.as_str(),
            key.eval.uid.as_str(),
        ]
    }

    fn run_dir(&self, key: &GenerationKey) -> PathBuf {
        self.root
            .join(&key.eval.namespace)
            .join(&key.eval.name)
            .join(&key.eval.uid)
    }

    /// Reads the stored manifest beneath the root, refusing any symlinked
    /// component; `Ok(None)` means nothing is held for this run/generation.
    fn read_manifest(&self, key: &GenerationKey) -> Result<Option<Vec<u8>>, StoreError> {
        let path = self.manifest_path(key);
        let name = format!("{}.json", key.generation);
        let mut components: Vec<&str> = self.run_segments(key).to_vec();
        components.extend(["generations", name.as_str()]);
        match read_strict(&self.root, &components, MAX_MANIFEST_BYTES) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(StoreError::io("reading", &path, error)),
        }
    }

    /// Opens a stored blob beneath the root without following any link.
    fn open_blob(&self, key: &GenerationKey, sha256: &str) -> Result<Option<File>, StoreError> {
        let path = self.blob_path(key, sha256);
        let mut components: Vec<&str> = self.run_segments(key).to_vec();
        components.extend(["blobs", sha256]);
        match open_strict(&self.root, &components) {
            Ok(file) => Ok(Some(file)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(StoreError::io("opening", &path, error)),
        }
    }

    fn manifest_path(&self, key: &GenerationKey) -> PathBuf {
        self.run_dir(key)
            .join("generations")
            .join(format!("{}.json", key.generation))
    }

    fn blob_path(&self, key: &GenerationKey, sha256: &str) -> PathBuf {
        self.run_dir(key).join("blobs").join(sha256)
    }

    fn prepare(&self, key: &GenerationKey) -> Result<(), StoreError> {
        // Create and sync each level beneath the store root; the root's own
        // parent (the provisioned results directory) must already exist.
        let mut current = self.root.clone();
        directory(&current)?;
        for segment in [&key.eval.namespace, &key.eval.name, &key.eval.uid] {
            current.push(segment);
            directory(&current)?;
        }
        directory(&current.join("generations"))?;
        directory(&current.join("blobs"))
    }

    /// Stores a serialized manifest no-replace after full strict validation.
    /// The manifest fixes the complete allowlisted member digest/length
    /// membership; a later manifest with different bytes conflicts permanently.
    pub fn put_manifest(
        &self,
        key: &GenerationKey,
        bytes: &[u8],
    ) -> Result<ManifestStored, StoreError> {
        if bytes.is_empty() || bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(StoreError::invalid(
                &self.manifest_path(key),
                "manifest bytes exceed their bound",
            ));
        }
        let manifest: ReportGeneration = serde_json::from_slice(bytes).map_err(|_| {
            StoreError::invalid(&self.manifest_path(key), "invalid manifest encoding")
        })?;
        manifest
            .validate()
            .map_err(|reason| StoreError::invalid(&self.manifest_path(key), reason))?;
        if manifest.generation != key.generation {
            return Err(StoreError::invalid(
                &self.manifest_path(key),
                "manifest ordinal does not match its route generation",
            ));
        }
        let path = self.manifest_path(key);
        self.prepare(key)?;
        let held = immutable(&path, bytes)?;
        Ok(ManifestStored {
            manifest_sha256: digest(bytes),
            held,
        })
    }

    /// Reads and validates the stored manifest, verifying its exact bytes.
    pub fn manifest(
        &self,
        key: &GenerationKey,
    ) -> Result<Option<(Vec<u8>, ReportGeneration)>, StoreError> {
        let Some(bytes) = self.read_manifest(key)? else {
            return Ok(None);
        };
        let manifest: ReportGeneration =
            serde_json::from_slice(&bytes).map_err(|_| StoreError::RawCorruption)?;
        manifest.validate().map_err(|_| StoreError::RawCorruption)?;
        if manifest.generation != key.generation {
            return Err(StoreError::RawCorruption);
        }
        Ok(Some((bytes, manifest)))
    }

    /// Streams a member into private staging and publishes only its exact
    /// manifest-bound length and digest. No member-sized allocation is retained.
    pub fn put_member(
        &self,
        key: &GenerationKey,
        member: PublicMember,
        mut input: impl Read,
    ) -> Result<MemberStored, StoreError> {
        let Some((_, manifest)) = self.manifest(key)? else {
            return Err(StoreError::ManifestMissing);
        };
        let expected = &manifest.projection.members[&member];
        self.prepare(key)?;
        let path = self.blob_path(key, &expected.sha256);
        let parent = path
            .parent()
            .ok_or_else(|| StoreError::invalid(&path, "missing parent"))?;
        let mut staged = tempfile::NamedTempFile::new_in(parent)
            .map_err(|error| StoreError::io("staging", &path, error))?;
        let mut remaining = expected.bytes;
        let mut hash = Sha256::new();
        let mut buffer = [0; 64 * 1024];
        while remaining != 0 {
            let limit = remaining.min(buffer.len() as u64) as usize;
            let count = input
                .read(&mut buffer[..limit])
                .map_err(|error| StoreError::io("reading upload", &path, error))?;
            if count == 0 {
                return Err(StoreError::MemberMismatch);
            }
            staged
                .write_all(&buffer[..count])
                .map_err(|error| StoreError::io("staging", &path, error))?;
            hash.update(&buffer[..count]);
            remaining -= count as u64;
        }
        if input
            .read(&mut buffer[..1])
            .map_err(|error| StoreError::io("reading upload", &path, error))?
            != 0
            || format!("{:x}", hash.finalize()) != expected.sha256
        {
            return Err(StoreError::MemberMismatch);
        }
        staged
            .as_file()
            .sync_all()
            .map_err(|error| StoreError::io("syncing", &path, error))?;
        let held = match fs::hard_link(staged.path(), &path) {
            Ok(()) => false,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let mut stored = self
                    .open_blob(key, &expected.sha256)?
                    .ok_or(StoreError::Conflict)?;
                if !verify_file(&mut stored, expected)
                    .map_err(|error| StoreError::io("reading", &path, error))?
                {
                    return Err(StoreError::Conflict);
                }
                stored
                    .sync_all()
                    .map_err(|error| StoreError::io("syncing", &path, error))?;
                true
            }
            Err(error) => return Err(StoreError::io("publishing", &path, error)),
        };
        staged
            .close()
            .map_err(|error| StoreError::io("removing staging", &path, error))?;
        sync_directory(parent)?;
        Ok(MemberStored {
            sha256: expected.sha256.clone(),
            held,
        })
    }

    /// Returns a verified, rewound private snapshot, never reopening its source
    /// after verification. A source mutation cannot alter an in-flight GET.
    pub fn member(
        &self,
        key: &GenerationKey,
        member: PublicMember,
    ) -> Result<Option<(File, PublicBlob)>, StoreError> {
        let Some((_, manifest)) = self.manifest(key)? else {
            return Ok(None);
        };
        let expected = manifest.projection.members[&member].clone();
        let Some(file) = self.open_blob(key, &expected.sha256)? else {
            return Ok(None);
        };
        let path = self.blob_path(key, &expected.sha256);
        let snapshot = snapshot_file(file, &expected).map_err(|error| {
            if error.kind() == std::io::ErrorKind::InvalidData {
                StoreError::RawCorruption
            } else {
                StoreError::io("snapshotting", &path, error)
            }
        })?;
        Ok(Some((snapshot, expected)))
    }

    /// Reports what is held for one generation without serving any bytes.
    /// `held` means the exact manifest-bound bytes were re-read and re-hashed:
    /// a corrupted or truncated blob is never advertised as held, so an
    /// uploader retry reaches the store and the immutable conflict surfaces
    /// truthfully instead of erasing or blessing bad bytes.
    pub fn held(&self, key: &GenerationKey) -> Result<Option<HeldGeneration>, StoreError> {
        let Some((bytes, manifest)) = self.manifest(key)? else {
            return Ok(None);
        };
        let members = manifest
            .projection
            .members
            .iter()
            .map(|(member, identity)| {
                let held = match self.open_blob(key, &identity.sha256)? {
                    Some(mut file) => verify_file(&mut file, identity).map_err(|error| {
                        StoreError::io("reading", &self.blob_path(key, &identity.sha256), error)
                    })?,
                    None => false,
                };
                Ok((
                    *member,
                    HeldMember {
                        bytes: identity.bytes,
                        sha256: identity.sha256.clone(),
                        held,
                    },
                ))
            })
            .collect::<Result<BTreeMap<_, _>, StoreError>>()?;
        Ok(Some(HeldGeneration {
            manifest_sha256: digest(&bytes),
            members,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kube::deployment::results::key::EvalKey;

    fn key(generation: u64) -> GenerationKey {
        EvalKey::new("evals-a", "run-1", &"a".repeat(36))
            .unwrap()
            .generation(generation)
    }

    fn manifest_bytes(generation: u64, json: &[u8], markdown: &[u8]) -> Vec<u8> {
        let manifest = ReportGeneration {
            schema: aiperf_eval::model::report::generation::GENERATION_SCHEMA.to_owned(),
            generation,
            projection: aiperf_eval::model::report::generation::ProjectionIdentity {
                projector: aiperf_eval::model::report::generation::PROJECTOR.to_owned(),
                rendering_version: "0.1.0".to_owned(),
                auxiliary_sha256: digest(b"auxiliary"),
                plan_sha256: digest(b"plan"),
                journal_prefixes: vec![aiperf_eval::model::report::generation::JournalPrefix {
                    generation: 0,
                    content: PublicBlob {
                        bytes: 8,
                        sha256: digest(b"journal!"),
                    },
                }],
                members: [
                    (
                        PublicMember::ReportJson,
                        PublicBlob {
                            bytes: json.len() as u64,
                            sha256: digest(json),
                        },
                    ),
                    (
                        PublicMember::ReportMarkdown,
                        PublicBlob {
                            bytes: markdown.len() as u64,
                            sha256: digest(markdown),
                        },
                    ),
                ]
                .into_iter()
                .collect(),
            },
        };
        serde_json::to_vec(&manifest).unwrap()
    }

    #[test]
    fn manifest_upload_is_validated_idempotent_and_no_replace() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        let bytes = manifest_bytes(0, b"{}", b"report");
        let first = store.put_manifest(&key, &bytes).unwrap();
        assert!(!first.held);
        let again = store.put_manifest(&key, &bytes).unwrap();
        assert!(again.held);
        assert_eq!(first.manifest_sha256, again.manifest_sha256);
        let changed = manifest_bytes(0, b"{\"x\":1}", b"report");
        assert!(matches!(
            store.put_manifest(&key, &changed),
            Err(StoreError::Conflict)
        ));
        // Route generation and manifest ordinal must agree.
        assert!(matches!(
            store.put_manifest(&self::key(1), &bytes),
            Err(StoreError::Invalid { .. })
        ));
        // Garbage never reaches storage.
        assert!(matches!(
            store.put_manifest(&self::key(2), b"{not json"),
            Err(StoreError::Invalid { .. })
        ));
        assert!(!store.manifest_path(&self::key(2)).exists());
    }

    #[test]
    fn members_require_the_manifest_and_match_its_fixed_identity() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        assert!(matches!(
            store.put_member(&key, PublicMember::ReportJson, b"{}".as_slice()),
            Err(StoreError::ManifestMissing)
        ));
        store
            .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
            .unwrap();
        assert!(matches!(
            store.put_member(&key, PublicMember::ReportJson, b"{ }".as_slice()),
            Err(StoreError::MemberMismatch)
        ));
        let stored = store
            .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
            .unwrap();
        assert!(!stored.held);
        assert!(
            store
                .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
                .unwrap()
                .held
        );
        assert!(!store.held(&key).unwrap().unwrap().is_complete());
        store
            .put_member(&key, PublicMember::ReportMarkdown, b"report".as_slice())
            .unwrap();
        let held = store.held(&key).unwrap().unwrap();
        assert!(held.is_complete());
        let (mut file, identity) = store
            .member(&key, PublicMember::ReportJson)
            .unwrap()
            .unwrap();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"{}");
        assert_eq!(identity.sha256, digest(b"{}"));
    }

    #[test]
    fn identical_member_bytes_are_stored_once_across_generations() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        for generation in 0..2 {
            let key = key(generation);
            store
                .put_manifest(&key, &manifest_bytes(generation, b"{}", b"report"))
                .unwrap();
            store
                .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
                .unwrap();
        }
        assert_eq!(
            fs::read_dir(store.run_dir(&key(0)).join("blobs"))
                .unwrap()
                .count(),
            1
        );
    }

    #[test]
    fn reads_verify_stored_integrity() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        store
            .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
            .unwrap();
        store
            .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
            .unwrap();
        let blob = store.blob_path(&key, &digest(b"{}"));
        // Corrupt through a fresh regular file at the content address, keeping
        // the declared length so the failure is the digest, not the bound.
        fs::remove_file(&blob).unwrap();
        fs::write(&blob, b"[]").unwrap();
        assert!(matches!(
            store.member(&key, PublicMember::ReportJson),
            Err(StoreError::RawCorruption)
        ));
        // A corrupted blob is never advertised as held, so an uploader retry
        // reaches the store and the immutable conflict stays truthful.
        let held = store.held(&key).unwrap().unwrap();
        assert!(!held.members[&PublicMember::ReportJson].held);
        assert!(!held.is_complete());
        assert!(matches!(
            store.put_member(&key, PublicMember::ReportJson, b"{}".as_slice()),
            Err(StoreError::Conflict)
        ));
        // A truncated blob is likewise not held.
        fs::remove_file(&blob).unwrap();
        fs::write(&blob, b"{").unwrap();
        let held = store.held(&key).unwrap().unwrap();
        assert!(!held.members[&PublicMember::ReportJson].held);
        assert!(matches!(
            store.member(&key, PublicMember::ReportJson),
            Err(StoreError::RawCorruption)
        ));
        // Oversize content at the content address is a storage fault, never
        // silently truncated to the declared prefix.
        fs::remove_file(&blob).unwrap();
        fs::write(&blob, b"{}extrabytes").unwrap();
        assert!(matches!(store.held(&key), Err(StoreError::Io { .. })));
        assert!(matches!(
            store.put_member(&key, PublicMember::ReportJson, b"{}".as_slice()),
            Err(StoreError::Io { .. })
        ));
    }

    #[test]
    fn members_stream_past_the_old_cap_and_still_enforce_exact_identity() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        let length = (32 << 20) + 1;
        let mut hash = Sha256::new();
        let block = [b'x'; 64 * 1024];
        for _ in 0..512 {
            hash.update(block);
        }
        hash.update(b"x");
        let sha256 = format!("{:x}", hash.finalize());
        let mut manifest: ReportGeneration =
            serde_json::from_slice(&manifest_bytes(0, b"{}", b"report")).unwrap();
        manifest.projection.members.insert(
            PublicMember::ReportJson,
            PublicBlob {
                bytes: length,
                sha256: sha256.clone(),
            },
        );
        store
            .put_manifest(&key, &serde_json::to_vec(&manifest).unwrap())
            .unwrap();
        for invalid_length in [length - 1, length + 1] {
            assert!(matches!(
                store.put_member(
                    &key,
                    PublicMember::ReportJson,
                    std::io::repeat(b'x').take(invalid_length)
                ),
                Err(StoreError::MemberMismatch)
            ));
        }
        assert!(matches!(
            store.put_member(
                &key,
                PublicMember::ReportJson,
                std::io::repeat(b'y').take(length)
            ),
            Err(StoreError::MemberMismatch)
        ));
        assert_eq!(
            fs::read_dir(store.run_dir(&key).join("blobs"))
                .unwrap()
                .count(),
            0
        );
        let first = store
            .put_member(
                &key,
                PublicMember::ReportJson,
                std::io::repeat(b'x').take(length),
            )
            .unwrap();
        assert!(!first.held);
        assert!(
            store
                .put_member(
                    &key,
                    PublicMember::ReportJson,
                    std::io::repeat(b'x').take(length)
                )
                .unwrap()
                .held
        );
        let (mut file, identity) = store
            .member(&key, PublicMember::ReportJson)
            .unwrap()
            .unwrap();
        assert_eq!(identity.sha256, sha256);
        assert_eq!(
            std::io::copy(&mut file, &mut std::io::sink()).unwrap(),
            length
        );
        assert!(store.held(&key).unwrap().unwrap().members[&PublicMember::ReportJson].held);
    }

    #[test]
    fn interrupted_input_leaves_no_staged_or_promoted_member() {
        struct Broken(bool);
        impl Read for Broken {
            fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
                if self.0 {
                    return Err(std::io::Error::other("interrupted source"));
                }
                self.0 = true;
                output[0] = b'{';
                Ok(1)
            }
        }
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        store
            .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
            .unwrap();
        assert!(matches!(
            store.put_member(&key, PublicMember::ReportJson, Broken(false)),
            Err(StoreError::Io { .. })
        ));
        assert_eq!(
            fs::read_dir(store.run_dir(&key).join("blobs"))
                .unwrap()
                .count(),
            0
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_blob_or_blob_directory_is_never_read_or_replaced() {
        for intermediate in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
            let key = key(0);
            store
                .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
                .unwrap();
            let outside = tempfile::tempdir().unwrap();
            let outside = outside.path().canonicalize().unwrap();
            fs::write(outside.join(digest(b"{}")), b"{}").unwrap();
            if intermediate {
                fs::remove_dir(store.run_dir(&key).join("blobs")).unwrap();
                std::os::unix::fs::symlink(&outside, store.run_dir(&key).join("blobs")).unwrap();
            } else {
                std::os::unix::fs::symlink(
                    outside.join(digest(b"{}")),
                    store.blob_path(&key, &digest(b"{}")),
                )
                .unwrap();
            }
            assert!(store.member(&key, PublicMember::ReportJson).is_err());
            assert!(
                store
                    .put_member(&key, PublicMember::ReportJson, b"{}".as_slice())
                    .is_err()
            );
            assert_eq!(fs::read(outside.join(digest(b"{}"))).unwrap(), b"{}");
            assert_eq!(fs::read_dir(&outside).unwrap().count(), 1);
        }
    }

    #[cfg(unix)]
    #[test]
    fn store_root_symlink_is_refused_on_reads() {
        let target = tempfile::tempdir().unwrap();
        let parent = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            target.path().canonicalize().unwrap(),
            parent.path().canonicalize().unwrap().join("evals"),
        )
        .unwrap();
        let store = EvalResultsStore::new(parent.path().canonicalize().unwrap().join("evals"));
        // A linked store root redirects nowhere: reads refuse, never follow.
        assert!(store.manifest(&key(0)).is_err());
        assert!(store.held(&key(0)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn stored_paths_refuse_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let store = EvalResultsStore::new(root.path().canonicalize().unwrap().join("evals"));
        let key = key(0);
        store
            .put_manifest(&key, &manifest_bytes(0, b"{}", b"report"))
            .unwrap();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("escape"), b"{}").unwrap();
        let manifest = store.manifest_path(&key);
        fs::remove_file(&manifest).unwrap();
        std::os::unix::fs::symlink(outside.path().join("escape"), &manifest).unwrap();
        assert!(store.manifest(&key).is_err());
        assert!(matches!(
            store.put_manifest(&key, &manifest_bytes(0, b"{}", b"report")),
            Err(StoreError::Conflict) | Err(StoreError::Io { .. })
        ));
    }
}
