// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Durable publication intents and immutable, content-addressed public generations.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::Path;

use crate::model::report::generation::{
    GENERATION_SCHEMA, JournalPrefix, POINTER_SCHEMA, PROJECTOR, ProjectionIdentity, PublicBlob,
    PublicMember, ReportGeneration, ReportPointer, is_sha256,
};
use aiperf_core::fsio::artifact_file::open_no_follow;
use sha2::{Digest, Sha256};

use crate::runs::reporting::{Barrier, ReportError, fsync, replace_atomically};

const MAX_LEDGER_BYTES: u64 = 16 << 20;
const MAX_MANIFEST_BYTES: u64 = 1 << 20;
const MAX_AUXILIARY_BYTES: u64 = 32 << 20;
const INTENTS: &str = "report-publication-intents.jsonl";

/// A fully validated immutable generation and its digest-bound pointer.
#[derive(Debug)]
pub struct PublishedGeneration {
    /// The atomic pointer, which carries no terminal-authority claim.
    pub pointer: ReportPointer,
    /// Exact immutable manifest, including the complete allowlisted member set.
    pub manifest: ReportGeneration,
}

fn corrupt(path: &Path, reason: &'static str) -> ReportError {
    ReportError::Corrupt {
        path: path.display().to_string(),
        reason: reason.to_owned(),
    }
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>, ReportError> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, limit).map_err(|error| match error {
        BoundedReadError::Open(source) => ReportError::io("opening", path, source),
        BoundedReadError::Metadata(source) | BoundedReadError::Read(source) => {
            ReportError::io("reading", path, source)
        }
        BoundedReadError::TooLarge { .. } => {
            corrupt(path, "publication input exceeds its byte bound")
        }
        BoundedReadError::SizeChanged => {
            corrupt(path, "publication input changed size while being read")
        }
    })
}

/// The injectable durability barrier every publication write routes through.
type Barriers<'a> = &'a dyn Fn(Barrier<'_>) -> Result<(), ReportError>;

/// Ensures one private publication directory exists as a real directory.
/// Durability of its entry is the caller's batched directory barrier on the
/// parent, issued before anything inside it is promoted.
fn directory(path: &Path) -> Result<(), ReportError> {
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
        Err(error) => return Err(ReportError::io("creating", path, error)),
    }
    if !fs::symlink_metadata(path)
        .map_err(|error| ReportError::io("checking", path, error))?
        .is_dir()
    {
        return Err(corrupt(
            path,
            "publication directory is not a real directory",
        ));
    }
    Ok(())
}

fn create(path: &Path) -> Result<File, ReportError> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    options
        .open(path)
        .map_err(|error| ReportError::io("creating", path, error))
}

/// Re-establishes data durability of an already-linked immutable member.
/// A previous attempt may have linked this inode but failed before its
/// barriers completed; the caller's directory barrier re-covers its entry.
fn resync_existing(path: &Path, sync: Barriers<'_>) -> Result<(), ReportError> {
    let file = open_for_barrier(path).map_err(|error| ReportError::io("syncing", path, error))?;
    sync(Barrier::File(&file, path))
}

/// Opens an already-published member for its data barrier. `fsync` needs no
/// write access, so the no-follow read open suffices.
#[cfg(not(windows))]
fn open_for_barrier(path: &Path) -> std::io::Result<File> {
    open_no_follow(path)
}

/// Opens an already-published member for its data barrier. `FlushFileBuffers`
/// needs write access, which the read-only `open_no_follow` lacks, so the leaf
/// is opened relative to its parent with write-data access, without
/// traversing a final reparse point, and a non-regular entry is refused.
#[cfg(windows)]
fn open_for_barrier(path: &Path) -> std::io::Result<File> {
    use aiperf_core::fsio::windows_nt as nt;
    let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(std::io::ErrorKind::InvalidInput.into());
    };
    let directory = nt::open_directory_path_for_children(parent)?;
    let (file, _) = nt::open_relative(
        &directory,
        name,
        nt::write_only_file_access(),
        nt::FILE_OPEN,
        nt::FILE_NON_DIRECTORY_FILE,
        nt::FILE_ATTRIBUTE_NORMAL,
    )?;
    nt::ensure_kind(&file, false)?;
    Ok(file)
}

/// Links `bytes` at `path` no-replace, or verifies an existing identical
/// member. The member's data is durable on return; its directory entry is
/// NOT until the caller's directory barrier on the parent, which must
/// precede any pointer that references it.
fn immutable(path: &Path, bytes: &[u8], sync: Barriers<'_>) -> Result<(), ReportError> {
    if fs::symlink_metadata(path).is_ok() {
        if read(path, bytes.len() as u64)? != bytes {
            return Err(corrupt(path, "immutable publication bytes disagree"));
        }
        return resync_existing(path, sync);
    }
    let temporary = path.with_extension("pending");
    match fs::remove_file(&temporary) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(ReportError::io("removing", &temporary, error)),
    }
    let result = (|| {
        let mut file = create(&temporary)?;
        file.write_all(bytes)
            .map_err(|error| ReportError::io("writing", &temporary, error))?;
        sync(Barrier::File(&file, &temporary))?;
        // Link is no-replace: a previously published generation is never overwritten.
        fs::hard_link(&temporary, path).map_err(|error| ReportError::io("publishing", path, error))
    })();
    let removed = fs::remove_file(&temporary);
    result?;
    removed.map_err(|error| ReportError::io("removing", &temporary, error))
}

/// Streams one pinned report member into the content-addressed store under
/// the same contract as [`immutable`]: data durable on return, entry durable
/// only after the caller's directory barrier.
fn immutable_file(
    path: &Path,
    input: &mut File,
    expected: &PublicBlob,
    sync: Barriers<'_>,
) -> Result<(), ReportError> {
    if fs::symlink_metadata(path).is_ok() {
        if hash_file(path, expected.bytes)? != *expected {
            return Err(corrupt(path, "immutable publication bytes disagree"));
        }
        return resync_existing(path, sync);
    }
    let temporary = path.with_extension("pending");
    match fs::remove_file(&temporary) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(ReportError::io("removing", &temporary, error)),
    }
    let result = (|| {
        let mut output = create(&temporary)?;
        input
            .rewind()
            .map_err(|error| ReportError::io("seeking", path, error))?;
        let mut hash = Sha256::new();
        let mut remaining = expected.bytes;
        let mut buffer = [0; 64 * 1024];
        while remaining != 0 {
            let limit = remaining.min(buffer.len() as u64) as usize;
            let count = input
                .read(&mut buffer[..limit])
                .map_err(|error| ReportError::io("reading", path, error))?;
            if count == 0 {
                return Err(corrupt(path, "report member length changed"));
            }
            output
                .write_all(&buffer[..count])
                .map_err(|error| ReportError::io("writing", &temporary, error))?;
            hash.update(&buffer[..count]);
            remaining -= count as u64;
        }
        if input
            .read(&mut buffer[..1])
            .map_err(|error| ReportError::io("reading", path, error))?
            != 0
            || format!("{:x}", hash.finalize()) != expected.sha256
        {
            return Err(corrupt(path, "report member changed during publication"));
        }
        sync(Barrier::File(&output, &temporary))?;
        fs::hard_link(&temporary, path).map_err(|error| ReportError::io("publishing", path, error))
    })();
    let removed = fs::remove_file(&temporary);
    result?;
    removed.map_err(|error| ReportError::io("removing", &temporary, error))
}

fn hash_file(path: &Path, limit: u64) -> Result<PublicBlob, ReportError> {
    let mut file = open_no_follow(path).map_err(|error| ReportError::io("opening", path, error))?;
    hash_open_file(&mut file, path, limit)
}

fn hash_open_file(file: &mut File, path: &Path, limit: u64) -> Result<PublicBlob, ReportError> {
    file.rewind()
        .map_err(|error| ReportError::io("seeking", path, error))?;
    let mut hasher = Sha256::new();
    let mut total = 0_u64;
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .map_err(|error| ReportError::io("reading", path, error))?;
        if count == 0 {
            break;
        }
        total = total
            .checked_add(count as u64)
            .ok_or_else(|| corrupt(path, "publication length overflow"))?;
        if total > limit {
            return Err(corrupt(path, "publication input exceeds its byte bound"));
        }
        hasher.update(&buffer[..count]);
    }
    file.rewind()
        .map_err(|error| ReportError::io("seeking", path, error))?;
    Ok(PublicBlob {
        bytes: total,
        sha256: format!("{:x}", hasher.finalize()),
    })
}

#[cfg(test)]
fn journals(root: &Path) -> Result<Vec<JournalPrefix>, ReportError> {
    let mut names = BTreeMap::new();
    for entry in fs::read_dir(root).map_err(|error| ReportError::io("listing", root, error))? {
        let entry = entry.map_err(|error| ReportError::io("listing", root, error))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let generation = if name == "journal.jsonl" {
            Some(0)
        } else {
            name.strip_prefix("journal.")
                .and_then(|tail| tail.strip_suffix(".jsonl"))
                .and_then(|value| value.parse::<u32>().ok())
                .filter(|value| *value > 0 && name == format!("journal.{value}.jsonl"))
        };
        if let Some(generation) = generation {
            names.insert(generation, entry.path());
            if names.len() > 1024 {
                return Err(corrupt(root, "too many report journal generations"));
            }
        }
    }
    names
        .into_iter()
        .map(|(generation, path)| {
            Ok(JournalPrefix {
                generation,
                content: hash_file(&path, 1 << 30)?,
            })
        })
        .collect()
}

/// The validated intents and the exact complete-line prefix they were parsed
/// from. A torn final line is excluded here and dropped by the next
/// [`record_intents`], which never reuses the on-disk file.
struct Ledger {
    entries: Vec<ReportGeneration>,
    complete: Vec<u8>,
}

/// Reads the complete intents. Reading proves nothing about durability: a
/// visible line may come from a write whose sync failed, and after such a
/// failure the page cache can still serve those bytes while a later sync of
/// the same file reports success without writing them. Callers therefore
/// commit through [`record_intents`] before any generation effect.
fn intents(root: &Path) -> Result<Ledger, ReportError> {
    let path = root.join(INTENTS);
    let mut bytes = match read(&path, MAX_LEDGER_BYTES) {
        Ok(bytes) => bytes,
        Err(ReportError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Ledger {
                entries: Vec::new(),
                complete: Vec::new(),
            });
        }
        Err(error) => return Err(error),
    };
    let complete = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    bytes.truncate(complete);
    let mut entries = Vec::new();
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        let manifest: ReportGeneration = serde_json::from_slice(&line[..line.len() - 1])
            .map_err(|_| corrupt(&path, "invalid publication intent"))?;
        manifest
            .validate()
            .map_err(|reason| corrupt(&path, reason))?;
        if manifest.generation != entries.len() as u64 {
            return Err(corrupt(&path, "publication intent ordinals are not dense"));
        }
        entries.push(manifest);
    }
    Ok(Ledger {
        entries,
        complete: bytes,
    })
}

/// Durably commits the ledger before any generation effect: the validated
/// complete lines plus `appended`, if any, written into a fresh sibling file,
/// synced, renamed over the ledger, and the run root synced.
///
/// Rewriting instead of re-syncing the existing file is what makes a success
/// trustworthy. Every byte this barrier confirms was written into new pages of
/// a new inode, so an earlier failed sync cannot hide behind cached bytes that
/// never reached storage. The rename is atomic: a crash leaves the previous
/// ledger or the new one, and the new one only extends the validated prefix.
fn record_intents(
    root: &Path,
    ledger: &Ledger,
    appended: Option<&ReportGeneration>,
    sync: Barriers<'_>,
) -> Result<(), ReportError> {
    let path = root.join(INTENTS);
    let mut bytes = ledger.complete.clone();
    if let Some(manifest) = appended {
        bytes.extend(
            serde_json::to_vec(manifest)
                .map_err(|_| corrupt(&path, "cannot encode publication intent"))?,
        );
        bytes.push(b'\n');
    }
    if bytes.len() as u64 > MAX_LEDGER_BYTES {
        return Err(corrupt(
            &path,
            "publication intent ledger exceeds its bound",
        ));
    }
    replace_atomically(root, &[(INTENTS, &bytes)], sync)
}

#[cfg(test)]
fn publish_locked(
    root: &Path,
    json: &[u8],
    markdown: &[u8],
    prefixes: &[JournalPrefix],
    auxiliary_sha256: &str,
) -> Result<PublishedGeneration, ReportError> {
    publish_locked_with(root, json, markdown, prefixes, auxiliary_sha256, &fsync)
}

#[cfg(test)]
fn publish_locked_with(
    root: &Path,
    json: &[u8],
    markdown: &[u8],
    prefixes: &[JournalPrefix],
    auxiliary_sha256: &str,
    sync: Barriers<'_>,
) -> Result<PublishedGeneration, ReportError> {
    fs::write(root.join("report.json"), json).unwrap();
    fs::write(root.join("report.md"), markdown).unwrap();
    publish_files_locked(root, prefixes, auxiliary_sha256, sync)
}

/// Streams the report pair while the caller holds the suite's run-directory lock.
/// The caller has validated the protected plan/journal and rendered both members.
///
/// Durability order (each step completes before the next begins):
/// 1. the intent ledger, rewritten into a fresh file, synced, renamed and its
///    run-root entry synced — before any generation effect;
/// 2. every new member and the manifest, data-synced before its no-replace link
///    (existing ones verified and re-synced);
/// 3. one directory barrier each on `blobs/`, `generations/`, `public/` and the
///    run root, persisting every link and the store's own entries;
/// 4. the pointer: synced temporary, rename, `public/` barrier.
///
/// The pointer is therefore never durable ahead of anything it references, and
/// success means the pointer itself is durable.
fn publish_files_locked(
    root: &Path,
    prefixes: &[JournalPrefix],
    auxiliary_sha256: &str,
    sync: Barriers<'_>,
) -> Result<PublishedGeneration, ReportError> {
    let mut pairs = [PublicMember::ReportJson, PublicMember::ReportMarkdown]
        .into_iter()
        .map(|member| {
            let path = root.join(member.filename());
            let mut file =
                open_no_follow(&path).map_err(|error| ReportError::io("opening", &path, error))?;
            let metadata = file
                .metadata()
                .map_err(|error| ReportError::io("checking", &path, error))?;
            if !metadata.is_file() {
                return Err(corrupt(&path, "report member is not a regular file"));
            }
            let identity = hash_open_file(&mut file, &path, metadata.len())?;
            if identity.bytes != metadata.len() {
                return Err(corrupt(&path, "report member length changed while hashing"));
            }
            Ok((member, file, identity))
        })
        .collect::<Result<Vec<_>, ReportError>>()?;
    let projection = ProjectionIdentity {
        projector: PROJECTOR.to_owned(),
        rendering_version: env!("CARGO_PKG_VERSION").to_owned(),
        auxiliary_sha256: auxiliary_sha256.to_owned(),
        plan_sha256: hash_file(&root.join("plan.json"), 16 << 20)?.sha256,
        journal_prefixes: prefixes.to_vec(),
        members: pairs
            .iter()
            .map(|(member, _, identity)| (*member, identity.clone()))
            .collect(),
    };
    let ledger = intents(root)?;
    let reserved = ledger.entries.iter().find(|entry| {
        let previous = &entry.projection;
        previous.projector == projection.projector
            && previous.rendering_version == projection.rendering_version
            && previous.auxiliary_sha256 == projection.auxiliary_sha256
            && previous.plan_sha256 == projection.plan_sha256
            && previous.journal_prefixes == projection.journal_prefixes
    });
    if reserved.is_some_and(|entry| entry.projection.members != projection.members) {
        return Err(corrupt(
            root,
            "the same report projection inputs produced different bytes",
        ));
    }
    let manifest = reserved.cloned().unwrap_or(ReportGeneration {
        schema: GENERATION_SCHEMA.to_owned(),
        generation: ledger.entries.len() as u64,
        projection,
    });
    manifest
        .validate()
        .map_err(|reason| corrupt(root, reason))?;
    // A reused ordinal is recommitted too: its line may be from an earlier
    // attempt whose sync failed, which re-syncing in place cannot prove.
    let appended = (manifest.generation == ledger.entries.len() as u64).then_some(&manifest);
    record_intents(root, &ledger, appended, sync)?;
    let public = root.join("public");
    directory(&public)?;
    let blobs = public.join("blobs");
    directory(&blobs)?;
    let generations = public.join("generations");
    directory(&generations)?;
    for (_, file, identity) in &mut pairs {
        immutable_file(&blobs.join(&identity.sha256), file, identity, sync)?;
    }
    let bytes = serde_json::to_vec(&manifest)
        .map_err(|_| corrupt(root, "cannot encode public generation"))?;
    immutable(
        &generations.join(format!("{}.json", manifest.generation)),
        &bytes,
        sync,
    )?;
    for directory in [&blobs, &generations, &public, root] {
        sync(Barrier::Directory(directory))?;
    }
    let pointer = ReportPointer {
        schema: POINTER_SCHEMA.to_owned(),
        generation: manifest.generation,
        manifest_sha256: digest(&bytes),
    };
    let pointer_bytes =
        serde_json::to_vec(&pointer).map_err(|_| corrupt(root, "cannot encode report pointer"))?;
    replace_atomically(&public, &[("current.json", &pointer_bytes)], sync)?;
    Ok(PublishedGeneration { pointer, manifest })
}

fn auxiliary_digest(
    root: &Path,
    outcomes: &BTreeMap<
        crate::model::wire::trial::identity::RepetitionKey,
        crate::runs::scheduler::assembly::FinalOutcome,
    >,
) -> Result<String, ReportError> {
    let mut hasher = Sha256::new();
    hasher.update(b"aiperf:eval-report-auxiliary-v1\0");
    let mut paths = vec![root.join("eligibility.json")];
    paths.extend(outcomes.values().map(|outcome| {
        root.join(outcome.key.directory().as_str())
            .join("trial.json")
    }));
    for path in paths {
        let relative = path
            .strip_prefix(root)
            .map_err(|_| corrupt(root, "invalid report evidence path"))?;
        let name = relative.to_string_lossy();
        hasher.update((name.len() as u64).to_be_bytes());
        hasher.update(name.as_bytes());
        match hash_file(&path, MAX_AUXILIARY_BYTES) {
            Ok(content) => {
                hasher.update([1]);
                hasher.update(content.bytes.to_be_bytes());
                hasher.update(content.sha256.as_bytes());
            }
            Err(ReportError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                hasher.update([0]);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Builds a validated suite report and publishes one immutable generation under its writer lock.
/// Publication is idempotent for unchanged inputs and does not itself seal a detached run.
pub fn publish_report(root: &Path) -> Result<PublishedGeneration, ReportError> {
    let root =
        std::path::absolute(root).map_err(|error| ReportError::io("resolving", root, error))?;
    validate_ancestors(&root)?;
    let lock = crate::runs::scheduler::RunDirLock::acquire(&root)
        .map_err(|error| ReportError::Content(error.to_string()))?;
    publish_report_under_lock(&lock)
}

fn validate_ancestors(root: &Path) -> Result<(), ReportError> {
    let root =
        std::path::absolute(root).map_err(|error| ReportError::io("resolving", root, error))?;
    for ancestor in root.ancestors() {
        if fs::symlink_metadata(ancestor)
            .map_err(|error| ReportError::io("checking", ancestor, error))?
            .file_type()
            .is_symlink()
        {
            return Err(corrupt(ancestor, "report ancestors must not be symlinks"));
        }
    }
    Ok(())
}

/// Publishes accepted report evidence without releasing or reacquiring the caller's lock.
/// The guard selects the root; a caller cannot pair it with another run directory.
/// This does not close active trials or establish detached terminal authority.
pub fn publish_report_under_lock(
    lock: &crate::runs::scheduler::RunDirLock,
) -> Result<PublishedGeneration, ReportError> {
    publish_pipeline_under_lock(lock).map(|(_, publication)| publication)
}

/// The journal-authoritative completion pipeline beneath the caller's held
/// writer lock: rebuild the accepted results from the validated journal
/// lineage, write the report documents from the accepted outcomes, and publish
/// the immutable generation binding them. Returns the report outcome beside
/// the publication so the local completion path (`write_report`) keeps its
/// document contract while the detached seal keeps only the pointer. Both
/// callers share this ONE pipeline, so a controller sealing a locally
/// published run directory recomputes identical projection inputs and reuses
/// the reserved ordinal rather than conflicting.
pub(crate) fn publish_pipeline_under_lock(
    lock: &crate::runs::scheduler::RunDirLock,
) -> Result<(crate::runs::reporting::ReportOutcome, PublishedGeneration), ReportError> {
    let root = lock.root();
    validate_ancestors(root)?;
    // Never bind an authoritative journal digest to stale derived results or to an
    // unaccepted higher trial directory left by an interrupted execution.
    let snapshot = crate::runs::scheduler::progress::read_report_snapshot(root).map_err(|_| {
        corrupt(
            root,
            "immutable publication requires valid suite journal lineage",
        )
    })?;
    let outcomes = crate::runs::scheduler::assembly::final_outcomes(&snapshot.generations);
    crate::runs::scheduler::assembly::write_results(
        root,
        &snapshot.order,
        &outcomes,
        snapshot.plan.environment.as_ref(),
    )
    .map_err(|_| corrupt(root, "cannot rebuild accepted suite results"))?;
    let auxiliary = auxiliary_digest(root, &outcomes)?;
    let data = crate::runs::reporting::reader::read_run_dir_accepted(
        root,
        &outcomes,
        snapshot.progress.complete,
    )?;
    let outcome = crate::runs::reporting::publish_report_data(root, data)?;
    let publication = publish_files_locked(root, &snapshot.prefixes, &auxiliary, &fsync)?;
    Ok((outcome, publication))
}

/// Reads a current pointer and verifies the manifest and every complete public member.
/// This proves publication integrity, not a detached result receipt or terminal status.
pub fn read_current(root: &Path) -> Result<PublishedGeneration, ReportError> {
    validate_ancestors(root)?;
    validate_public_directories(root)?;
    let path = root.join("public/current.json");
    let pointer: ReportPointer = serde_json::from_slice(&read(&path, 4096)?)
        .map_err(|_| corrupt(&path, "invalid public generation pointer"))?;
    read_generation(root, &pointer)
}

fn validate_public_directories(root: &Path) -> Result<(), ReportError> {
    let public = root.join("public");
    for directory in [&public, &public.join("generations"), &public.join("blobs")] {
        if !fs::symlink_metadata(directory)
            .map_err(|error| ReportError::io("checking", directory, error))?
            .is_dir()
        {
            return Err(corrupt(directory, "invalid public directory"));
        }
    }
    Ok(())
}

/// Verifies an exact immutable generation without consulting or modifying `current.json`.
/// Recovery uses the seal's original pointer even if newer generations exist.
/// Integrity verification alone does not establish result or release authority.
pub fn read_generation(
    root: &Path,
    pointer: &ReportPointer,
) -> Result<PublishedGeneration, ReportError> {
    validate_ancestors(root)?;
    validate_public_directories(root)?;
    if pointer.schema != POINTER_SCHEMA || !is_sha256(&pointer.manifest_sha256) {
        return Err(corrupt(root, "invalid public generation pointer"));
    }
    let public = root.join("public");
    let path = public
        .join("generations")
        .join(format!("{}.json", pointer.generation));
    let bytes = read(&path, MAX_MANIFEST_BYTES)?;
    if digest(&bytes) != pointer.manifest_sha256 {
        return Err(corrupt(&path, "public generation digest mismatch"));
    }
    let manifest: ReportGeneration = serde_json::from_slice(&bytes)
        .map_err(|_| corrupt(&path, "invalid public generation manifest"))?;
    manifest
        .validate()
        .map_err(|reason| corrupt(&path, reason))?;
    if manifest.generation != pointer.generation {
        return Err(corrupt(&path, "public generation ordinal mismatch"));
    }
    for expected in manifest.projection.members.values() {
        let actual = hash_file(&public.join("blobs").join(&expected.sha256), expected.bytes)?;
        if actual != *expected {
            return Err(corrupt(&path, "public member integrity mismatch"));
        }
    }
    Ok(PublishedGeneration {
        pointer: pointer.clone(),
        manifest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        fs::write(root.path().join("plan.json"), b"protected-plan").unwrap();
        fs::write(root.path().join("journal.jsonl"), b"journal-prefix\n").unwrap();
        root
    }

    #[test]
    fn publication_streams_reports_past_the_old_member_cap() {
        let root = root();
        let length = (32 << 20) + 1;
        let mut report = File::create(root.path().join("report.json")).unwrap();
        std::io::copy(&mut std::io::repeat(b'x').take(length), &mut report).unwrap();
        report.sync_all().unwrap();
        fs::write(root.path().join("report.md"), b"report").unwrap();
        let published = publish_files_locked(
            root.path(),
            &journals(root.path()).unwrap(),
            &digest(b"auxiliary"),
            &fsync,
        )
        .unwrap();
        assert_eq!(
            published.manifest.projection.members[&PublicMember::ReportJson].bytes,
            length
        );
        let current = read_current(root.path()).unwrap();
        assert_eq!(current.manifest, published.manifest);
        assert_eq!(
            publish_files_locked(
                root.path(),
                &journals(root.path()).unwrap(),
                &digest(b"auxiliary"),
                &fsync,
            )
            .unwrap()
            .pointer,
            published.pointer
        );
    }

    #[test]
    fn immutable_copy_rejects_changed_inputs_and_cleans_private_pending_files() {
        for bytes in [b"{".as_slice(), b"{}extra".as_slice(), b"[]".as_slice()] {
            let root = root();
            let source = root.path().join("source");
            fs::write(&source, bytes).unwrap();
            let mut input = open_no_follow(&source).unwrap();
            let destination = root.path().join("blob");
            let expected = PublicBlob {
                bytes: 2,
                sha256: digest(b"{}"),
            };
            assert!(immutable_file(&destination, &mut input, &expected, &fsync).is_err());
            assert!(!destination.exists());
            assert!(!destination.with_extension("pending").exists());
        }
    }

    #[cfg(unix)]
    #[test]
    fn immutable_copy_uses_the_pinned_input_descriptor() {
        let root = root();
        let source = root.path().join("source");
        fs::write(&source, b"{}").unwrap();
        let mut input = open_no_follow(&source).unwrap();
        fs::remove_file(&source).unwrap();
        fs::write(&source, b"replacement").unwrap();
        let destination = root.path().join("blob");
        let expected = PublicBlob {
            bytes: 2,
            sha256: digest(b"{}"),
        };
        immutable_file(&destination, &mut input, &expected, &fsync).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"{}");
        assert!(!destination.with_extension("pending").exists());
        // Reuse cannot bless a different inode at the same content address.
        fs::write(&destination, b"[]").unwrap();
        assert!(immutable_file(&destination, &mut input, &expected, &fsync).is_err());
        assert_eq!(fs::read(&destination).unwrap(), b"[]");
    }

    #[cfg(unix)]
    #[test]
    fn linked_source_report_is_refused_before_reserving_a_generation() {
        let root = root();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("source"), b"{}").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("source"),
            root.path().join("report.json"),
        )
        .unwrap();
        fs::write(root.path().join("report.md"), b"report").unwrap();
        assert!(
            publish_files_locked(
                root.path(),
                &journals(root.path()).unwrap(),
                &digest(b"auxiliary"),
                &fsync,
            )
            .is_err()
        );
        assert!(!root.path().join(INTENTS).exists());
        assert!(!root.path().join("public/current.json").exists());
        assert_eq!(fs::read(outside.path().join("source")).unwrap(), b"{}");
    }

    #[test]
    fn refused_publication_preserves_the_callers_exclusive_guard() {
        let root = root();
        let lock = crate::runs::scheduler::RunDirLock::acquire(root.path()).unwrap();
        assert_eq!(lock.root(), std::path::absolute(root.path()).unwrap());
        assert!(matches!(
            publish_report(root.path()),
            Err(ReportError::Content(_))
        ));
        // This fixture deliberately has an invalid protected plan. Reaching
        // validation, rather than Busy, proves no nested acquisition occurred.
        assert!(matches!(
            publish_report_under_lock(&lock),
            Err(ReportError::Corrupt { .. })
        ));
        assert!(matches!(
            crate::runs::scheduler::RunDirLock::acquire(root.path()),
            Err(crate::runs::scheduler::EvalRunError::Busy(_))
        ));
        assert!(!root.path().join("public").exists());
        drop(lock);
        assert!(crate::runs::scheduler::RunDirLock::acquire(root.path()).is_ok());
    }

    /// One barrier as the publication issued it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Seen {
        File(std::path::PathBuf),
        Directory(std::path::PathBuf),
    }

    /// Records every barrier and fails the `fail_at`-th (zero-based) one
    /// without performing it; every other barrier really syncs.
    fn recording(
        seen: &std::cell::RefCell<Vec<Seen>>,
        fail_at: Option<usize>,
    ) -> impl Fn(Barrier<'_>) -> Result<(), ReportError> + '_ {
        move |barrier: Barrier<'_>| {
            let entry = match barrier {
                Barrier::File(_, path) => Seen::File(path.to_owned()),
                Barrier::Directory(path) => Seen::Directory(path.to_owned()),
            };
            let index = seen.borrow().len();
            seen.borrow_mut().push(entry);
            if fail_at == Some(index) {
                return Err(ReportError::io(
                    "syncing",
                    Path::new("injected"),
                    std::io::Error::other("injected barrier failure"),
                ));
            }
            fsync(barrier)
        }
    }

    fn publish_recorded(
        root: &Path,
        fail_at: Option<usize>,
    ) -> (Result<PublishedGeneration, ReportError>, Vec<Seen>) {
        let seen = std::cell::RefCell::new(Vec::new());
        let result = publish_locked_with(
            root,
            b"{}",
            b"report",
            &journals(root).unwrap(),
            &digest(b"fixture-auxiliary"),
            &recording(&seen, fail_at),
        );
        (result, seen.into_inner())
    }

    /// The exact barrier plan of one publication of the `{}`/`report` pair:
    /// `members` names each blob/manifest file barrier (a `.pending` staging
    /// file for a new link, the published path for a re-verified one).
    fn expected_plan(root: &Path, members: [std::path::PathBuf; 3]) -> Vec<Seen> {
        let public = root.join("public");
        let [json, markdown, manifest] = members;
        vec![
            Seen::File(root.join(format!(".{INTENTS}.tmp"))),
            Seen::Directory(root.to_owned()),
            Seen::File(json),
            Seen::File(markdown),
            Seen::File(manifest),
            Seen::Directory(public.join("blobs")),
            Seen::Directory(public.join("generations")),
            Seen::Directory(public.clone()),
            Seen::Directory(root.to_owned()),
            Seen::File(public.join(".current.json.tmp")),
            Seen::Directory(public),
        ]
    }

    fn new_members(root: &Path) -> [std::path::PathBuf; 3] {
        let blobs = root.join("public/blobs");
        [
            blobs.join(format!("{}.pending", digest(b"{}"))),
            blobs.join(format!("{}.pending", digest(b"report"))),
            root.join("public/generations/0.pending"),
        ]
    }

    fn existing_members(root: &Path) -> [std::path::PathBuf; 3] {
        let blobs = root.join("public/blobs");
        [
            blobs.join(digest(b"{}")),
            blobs.join(digest(b"report")),
            root.join("public/generations/0.json"),
        ]
    }

    #[test]
    fn publication_batches_directory_barriers_ahead_of_the_pointer() {
        let root = root();
        // Fresh: intent, three data barriers, one barrier per directory, then
        // the pointer.
        let (first, seen) = publish_recorded(root.path(), None);
        let first = first.unwrap();
        assert_eq!(seen, expected_plan(root.path(), new_members(root.path())));
        // A reused reservation re-establishes the ledger and every existing
        // link before the same directory barriers and pointer.
        let (second, seen) = publish_recorded(root.path(), None);
        assert_eq!(second.unwrap().pointer, first.pointer);
        assert_eq!(
            seen,
            expected_plan(root.path(), existing_members(root.path()))
        );
    }

    #[test]
    fn every_failed_barrier_withholds_success_and_retry_recovers_the_same_generation() {
        let plan = expected_plan(Path::new("/"), new_members(Path::new("/"))).len();
        for fail_at in 0..plan {
            let root = root();
            let (failed, seen) = publish_recorded(root.path(), Some(fail_at));
            assert!(
                failed.is_err(),
                "barrier {fail_at} failure reported success"
            );
            assert_eq!(seen.len(), fail_at + 1, "no barrier after the failed one");
            let pointer = root.path().join("public/current.json");
            // Only the last barrier (persisting the pointer's rename) follows
            // the rename; any earlier failure leaves no pointer at all.
            assert_eq!(pointer.exists(), fail_at == plan - 1, "barrier {fail_at}");
            for directory in ["public", "public/blobs", "public/generations"] {
                let Ok(entries) = fs::read_dir(root.path().join(directory)) else {
                    continue;
                };
                for entry in entries {
                    let name = entry.unwrap().file_name().into_string().unwrap();
                    assert!(
                        !name.ends_with(".pending") && !name.ends_with(".tmp"),
                        "barrier {fail_at} left staging {directory}/{name}"
                    );
                }
            }
            // A failed ledger data barrier never installs the ledger, so no
            // unconfirmed intent is ever visible to a retry.
            let ledger = root.path().join(INTENTS);
            assert_eq!(ledger.exists(), fail_at > 0, "barrier {fail_at}");
            let before = ledger_identity(&ledger);
            // The reserved ordinal is replayed from a rewritten ledger, and every
            // member linked before the failure is re-synced before its
            // directory barrier.
            let (recovered, seen) = publish_recorded(root.path(), None);
            let recovered = recovered.unwrap();
            assert_eq!(recovered.pointer.generation, 0, "barrier {fail_at}");
            assert_eq!(intents(root.path()).unwrap().entries.len(), 1);
            assert_eq!(
                read_current(root.path()).unwrap().pointer,
                recovered.pointer
            );
            // Member `index` is data-synced at barrier `index + 2` and linked only after it succeeds.
            let linked = |index: usize| fail_at > index + 2;
            let members = existing_members(root.path());
            let expected = new_members(root.path())
                .into_iter()
                .zip(members)
                .enumerate()
                .map(|(index, (new, existing))| if linked(index) { existing } else { new })
                .collect::<Vec<_>>();
            assert_eq!(
                seen,
                expected_plan(root.path(), expected.try_into().unwrap()),
                "barrier {fail_at}"
            );
            #[cfg(unix)]
            assert_ne!(ledger_identity(&ledger), before, "barrier {fail_at}");
            #[cfg(not(unix))]
            let _ = before;
        }
    }

    /// The ledger's inode, which a rewrite replaces; `None` when absent or
    /// when the host has no inode identity to compare.
    fn ledger_identity(path: &Path) -> Option<u64> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            fs::symlink_metadata(path)
                .ok()
                .map(|metadata| metadata.ino())
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            None
        }
    }

    /// A failed ledger sync can leave an intent readable from the page cache
    /// although it never reached storage, and a later sync of the same file
    /// may report success without writing it. A retry must therefore rewrite
    /// the ledger into a fresh file and sync that before any generation effect.
    #[test]
    fn unconfirmed_ledger_is_rewritten_before_any_generation_effect() {
        let root = root();
        let path = root.path().join(INTENTS);
        let staged = root.path().join(format!(".{INTENTS}.tmp"));
        // The ledger's rename lands but its run-root barrier fails: the intent
        // is visible, and its durability is unconfirmed.
        let (failed, _) = publish_recorded(root.path(), Some(1));
        assert!(failed.is_err());
        let bytes = fs::read(&path).unwrap();
        assert_eq!(intents(root.path()).unwrap().entries.len(), 1);
        assert!(!root.path().join("public").exists());
        // A retry whose fresh ledger copy fails its data barrier stops before
        // any generation effect and leaves the visible ledger untouched.
        let (failed, seen) = publish_recorded(root.path(), Some(0));
        assert!(failed.is_err());
        assert_eq!(seen, vec![Seen::File(staged.clone())]);
        assert!(!root.path().join("public").exists());
        assert!(!staged.exists());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        // A clean retry reuses ordinal 0 but commits it from rewritten bytes
        // in a new file, synced with its run-root entry, before any member.
        let before = ledger_identity(&path);
        let (recovered, seen) = publish_recorded(root.path(), None);
        assert_eq!(recovered.unwrap().pointer.generation, 0);
        assert_eq!(
            seen[..2],
            [Seen::File(staged), Seen::Directory(root.path().to_owned())]
        );
        #[cfg(unix)]
        assert_ne!(ledger_identity(&path), before);
        #[cfg(not(unix))]
        let _ = before;
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }

    #[test]
    fn unchanged_projection_inputs_cannot_publish_different_output_bytes() {
        let root = root();
        let prefixes = journals(root.path()).unwrap();
        let auxiliary = digest(b"fixture-auxiliary");
        let first = publish_locked(root.path(), b"{}", b"report", &prefixes, &auxiliary).unwrap();
        assert!(
            publish_locked(
                root.path(),
                b"{\"different\":true}",
                b"report",
                &prefixes,
                &auxiliary
            )
            .is_err()
        );
        assert_eq!(intents(root.path()).unwrap().entries.len(), 1);
        assert_eq!(read_current(root.path()).unwrap().pointer, first.pointer);
    }

    #[test]
    fn unchanged_publication_reuses_intent_ordinal_manifest_and_blobs() {
        let root = root();
        let a = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        let before = fs::read(root.path().join(INTENTS)).unwrap();
        let b = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        assert_eq!(a.pointer, b.pointer);
        assert_eq!(before, fs::read(root.path().join(INTENTS)).unwrap());
        assert_eq!(read_current(root.path()).unwrap().manifest, a.manifest);
        assert_eq!(
            fs::read_dir(root.path().join("public/blobs"))
                .unwrap()
                .count(),
            2
        );
    }

    #[test]
    fn failed_publication_reserves_ordinal_and_replays_it() {
        let root = root();
        fs::write(root.path().join("public"), b"not a directory").unwrap();
        assert!(
            publish_locked(
                root.path(),
                b"{}",
                b"report",
                &journals(root.path()).unwrap(),
                &digest(b"fixture-auxiliary")
            )
            .is_err()
        );
        assert_eq!(intents(root.path()).unwrap().entries.len(), 1);
        fs::remove_file(root.path().join("public")).unwrap();
        let recovered = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        assert_eq!(recovered.pointer.generation, 0);
        assert_eq!(intents(root.path()).unwrap().entries.len(), 1);
    }

    #[test]
    fn torn_intent_tail_is_repaired_without_advancing_generation() {
        let root = root();
        publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        OpenOptions::new()
            .append(true)
            .open(root.path().join(INTENTS))
            .unwrap()
            .write_all(b"{torn")
            .unwrap();
        let recovered = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        assert_eq!(recovered.pointer.generation, 0);
        assert!(
            fs::read(root.path().join(INTENTS))
                .unwrap()
                .ends_with(b"\n")
        );
    }

    #[test]
    fn each_generation_is_complete_and_identical_members_are_shared() {
        let root = root();
        let first = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        fs::write(root.path().join("journal.jsonl"), b"journal-prefix\nnext\n").unwrap();
        let second = publish_locked(
            root.path(),
            b"{\"new\":true}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        assert_eq!(second.pointer.generation, 1);
        assert_ne!(
            first.pointer.manifest_sha256,
            second.pointer.manifest_sha256
        );
        assert_eq!(
            fs::read_dir(root.path().join("public/blobs"))
                .unwrap()
                .count(),
            3
        );
        let read = read_current(root.path()).unwrap();
        assert_eq!(read.pointer, second.pointer);
        assert!(root.path().join("public/generations/0.json").exists());
        assert_eq!(
            read_generation(root.path(), &first.pointer)
                .unwrap()
                .manifest,
            first.manifest
        );
        fs::write(root.path().join("public/current.json"), b"invalid").unwrap();
        assert!(read_current(root.path()).is_err());
        assert_eq!(
            read_generation(root.path(), &first.pointer)
                .unwrap()
                .pointer,
            first.pointer
        );
        fs::remove_file(root.path().join("public/current.json")).unwrap();
        assert!(read_generation(root.path(), &first.pointer).is_ok());
        let mut wrong_digest = first.pointer.clone();
        wrong_digest.manifest_sha256 = digest(b"wrong");
        assert!(read_generation(root.path(), &wrong_digest).is_err());
        let mut wrong_schema = first.pointer.clone();
        wrong_schema.schema = "unknown".to_owned();
        assert!(read_generation(root.path(), &wrong_schema).is_err());
        let mut missing = first.pointer;
        missing.generation = 99;
        assert!(read_generation(root.path(), &missing).is_err());
    }

    #[test]
    fn corrupt_member_never_passes_pointer_validation() {
        let root = root();
        let published = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        let blob = &published.manifest.projection.members[&PublicMember::ReportJson];
        fs::write(root.path().join("public/blobs").join(&blob.sha256), b"bad").unwrap();
        assert!(read_current(root.path()).is_err());
        assert!(
            publish_locked(
                root.path(),
                b"{}",
                b"report",
                &journals(root.path()).unwrap(),
                &digest(b"fixture-auxiliary")
            )
            .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn public_directory_and_member_symlinks_refuse() {
        let root = root();
        let other = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(other.path(), root.path().join("public")).unwrap();
        assert!(
            publish_locked(
                root.path(),
                b"{}",
                b"report",
                &journals(root.path()).unwrap(),
                &digest(b"fixture-auxiliary")
            )
            .is_err()
        );
        fs::remove_file(root.path().join("public")).unwrap();
        let published = publish_locked(
            root.path(),
            b"{}",
            b"report",
            &journals(root.path()).unwrap(),
            &digest(b"fixture-auxiliary"),
        )
        .unwrap();
        let path = root
            .path()
            .join("public/blobs")
            .join(&published.manifest.projection.members[&PublicMember::ReportJson].sha256);
        fs::remove_file(&path).unwrap();
        fs::write(other.path().join("json"), b"{}").unwrap();
        std::os::unix::fs::symlink(other.path().join("json"), path).unwrap();
        assert!(read_current(root.path()).is_err());
    }
}
