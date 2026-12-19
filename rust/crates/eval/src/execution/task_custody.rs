// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private append-only task custody storage, independent of outcome journals.

pub mod recording;

use crate::model::wire::task::runtime::TaskCustodyPrefix;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::time::{Duration, Instant};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
};

const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECORD_BYTES: usize = 64 * 1024;
const MAX_RECORDS: usize = 200_000;
/// How long an exclusively refused journal lock is retried, and the pause
/// between attempts. See [`lock_exclusive`] for why a refusal is not by itself
/// proof that the journal has a live owner.
#[cfg(unix)]
const LOCK_RETRY_BUDGET: Duration = Duration::from_millis(250);
#[cfg(unix)]
const LOCK_RETRY_STEP: Duration = Duration::from_millis(1);

#[derive(Clone, Copy)]
enum OpenMode {
    OpenOrCreate,
    CreateNew,
    Existing,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record<E = Value> {
    schema: String,
    sequence: u64,
    event: E,
}

/// An exclusively locked, bounded, synced journal below an already owned run root.
/// Provider records contain identities/digests, never raw environment or credentials.
pub struct TaskCustodyJournal {
    file: File,
    _root: File,
    sequence: u64,
    bytes: u64,
    committed_hash: Sha256,
    is_poisoned: bool,
}

impl TaskCustodyJournal {
    /// Open/create custody storage using anchored no-follow private file access.
    /// Non-Unix hosts cannot establish this contract and fail closed.
    pub fn open(root: &File) -> io::Result<(Self, Vec<Value>)> {
        Self::open_mode(root, OpenMode::OpenOrCreate)
    }

    /// Reopen retained custody without creating a substitute when storage is missing.
    /// Decode typed events from original bytes, preserving duplicate-field rejection
    /// alongside the original lock, replay and torn-tail recovery contract.
    pub fn open_existing<E: DeserializeOwned>(root: &File) -> io::Result<(Self, Vec<E>)> {
        Self::open_mode(root, OpenMode::Existing)
    }

    /// Create a fresh custody journal without adopting prior or uncertain state.
    /// An existing file, including an empty one, never becomes a new empty run.
    pub fn create_new(root: &File) -> io::Result<Self> {
        let (journal, events) = Self::open_mode::<Value>(root, OpenMode::CreateNew)?;
        if !events.is_empty() || journal.file.metadata()?.len() != 0 {
            return Err(invalid());
        }
        Ok(journal)
    }

    fn open_mode<E: DeserializeOwned>(root: &File, mode: OpenMode) -> io::Result<(Self, Vec<E>)> {
        let (mut file, directory) = open_private(root, mode)?;
        let mut committed_hash = Sha256::new();
        let mut bytes = file.metadata()?.len();
        if bytes > MAX_BYTES || matches!(mode, OpenMode::CreateNew) && bytes != 0 {
            return Err(invalid());
        }
        let mut events = Vec::new();
        let mut committed_bytes = 0;
        {
            let mut reader = BufReader::new((&mut file).take(MAX_BYTES + 1));
            let mut line = Vec::new();
            loop {
                line.clear();
                let count = reader
                    .by_ref()
                    .take((MAX_RECORD_BYTES + 1) as u64)
                    .read_until(b'\n', &mut line)?;
                if count == 0 {
                    break;
                }
                if count > MAX_RECORD_BYTES || events.len() >= MAX_RECORDS {
                    return Err(invalid());
                }
                if line.last() != Some(&b'\n') {
                    // A bounded unterminated EOF record did not authorize an
                    // effect: append syncs every complete record before use.
                    break;
                }
                let record: Record<E> = serde_json::from_slice(&line).map_err(|_| invalid())?;
                if record.schema != "aiperf.eval.task-custody/1"
                    || record.sequence != events.len() as u64
                {
                    return Err(invalid());
                }
                events.push(record.event);
                committed_hash.update(&line);
                committed_bytes += count as u64;
            }
        }
        if committed_bytes != bytes {
            file.set_len(committed_bytes)?;
            file.sync_all()?;
            bytes = committed_bytes;
        }
        file.seek(SeekFrom::End(0))?;
        Ok((
            Self {
                file,
                _root: directory,
                sequence: events.len() as u64,
                bytes,
                committed_hash,
                is_poisoned: false,
            },
            events,
        ))
    }

    #[cfg(unix)]
    fn verify_named_file(&self) -> io::Result<()> {
        use std::os::{
            fd::{AsRawFd, FromRawFd},
            unix::fs::MetadataExt,
        };
        // SAFETY: fixed filename and a live, retained no-follow directory descriptor.
        let fd = unsafe {
            libc::openat(
                self._root.as_raw_fd(),
                c"task-custody.jsonl".as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: openat returned a new owned descriptor; this file closes it.
        let named = unsafe { File::from_raw_fd(fd) };
        let expected = self.file.metadata()?;
        let observed = named.metadata()?;
        let root = self._root.metadata()?;
        // SAFETY: geteuid has no pointer arguments or side effects.
        let uid = unsafe { libc::geteuid() };
        if !observed.is_file()
            || observed.dev() != expected.dev()
            || observed.ino() != expected.ino()
            || observed.uid() != uid
            || observed.nlink() != 1
            || observed.mode() & 0o777 != 0o600
            || root.uid() != uid
            || root.mode() & 0o022 != 0
        {
            return Err(invalid());
        }
        Ok(())
    }

    #[cfg(not(unix))]
    fn verify_named_file(&self) -> io::Result<()> {
        Err(invalid())
    }

    /// Verify and identify the committed prefix through this exclusively locked descriptor.
    /// Rehash against validated replay/append state; never trust an unlocked pathname.
    /// Failure poisons this handle so later effects cannot append after uncertainty.
    ///
    /// Issues no sync of its own: an unpoisoned handle's whole committed prefix
    /// is already durable. Opening syncs the locked file before replay (and again
    /// after truncating a torn tail), every append syncs before it commits, and
    /// an append whose write or sync fails leaves the handle poisoned, which
    /// refuses here. The rehash below rejects any other writer's bytes.
    pub fn committed_prefix(&mut self) -> io::Result<TaskCustodyPrefix> {
        if self.is_poisoned {
            return Err(invalid());
        }
        self.is_poisoned = true;
        self.verify_named_file()?;
        if self.file.metadata()?.len() != self.bytes {
            return Err(invalid());
        }
        self.file.seek(SeekFrom::Start(0))?;
        let mut hash = Sha256::new();
        let mut observed_bytes = 0;
        {
            let mut reader = (&mut self.file).take(self.bytes);
            let mut buffer = [0_u8; 8192];
            loop {
                let count = reader.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                hash.update(&buffer[..count]);
                observed_bytes += count as u64;
            }
        }
        let digest = hash.finalize();
        if observed_bytes != self.bytes
            || self.file.metadata()?.len() != self.bytes
            || digest != self.committed_hash.clone().finalize()
        {
            return Err(invalid());
        }
        self.verify_named_file()?;
        self.file.seek(SeekFrom::End(0))?;
        self.is_poisoned = false;
        Ok(TaskCustodyPrefix {
            records: self.sequence,
            bytes: self.bytes,
            sha256: format!("{digest:x}"),
        })
    }

    /// Append and sync one complete record before the effect it authorizes.
    pub fn append<T: Serialize>(&mut self, event: &T) -> io::Result<()> {
        if self.is_poisoned || self.sequence >= MAX_RECORDS as u64 {
            return Err(invalid());
        }
        let record = Record {
            schema: "aiperf.eval.task-custody/1".into(),
            sequence: self.sequence,
            event,
        };
        let mut bytes = serde_json::to_vec(&record).map_err(|_| invalid())?;
        bytes.push(b'\n');
        if bytes.len() > MAX_RECORD_BYTES
            || self.bytes.saturating_add(bytes.len() as u64) > MAX_BYTES
        {
            return Err(invalid());
        }
        self.is_poisoned = true;
        self.verify_named_file()?;
        if self.file.metadata()?.len() != self.bytes {
            return Err(invalid());
        }
        self.file.write_all(&bytes)?;
        self.file.sync_all()?;
        self.verify_named_file()?;
        self.committed_hash.update(&bytes);
        self.is_poisoned = false;
        self.sequence += 1;
        self.bytes += bytes.len() as u64;
        Ok(())
    }
    /// Whether this descriptor names the same held directory in this process.
    pub fn matches_directory(&self, directory: &File) -> io::Result<bool> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let expected = self._root.metadata()?;
            let actual = directory.metadata()?;
            Ok(actual.is_dir()
                && expected.is_dir()
                && actual.dev() == expected.dev()
                && actual.ino() == expected.ino())
        }
        #[cfg(not(unix))]
        {
            let _ = directory;
            Err(invalid())
        }
    }

    /// Original held role directory, lent only by the validated custody owner.
    pub(super) fn directory(&self) -> &File {
        &self._root
    }
}

fn invalid() -> io::Error {
    io::Error::other("task custody storage is invalid or unavailable")
}

#[cfg(unix)]
fn open_private(root: &File, mode: OpenMode) -> io::Result<(File, File)> {
    use std::os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::MetadataExt,
    };
    let directory = root.try_clone()?;
    let metadata = directory.metadata()?;
    // SAFETY: geteuid has no pointer arguments or side effects.
    let uid = unsafe { libc::geteuid() };
    if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o022 != 0 {
        return Err(invalid());
    }
    let name = c"task-custody.jsonl";
    let flags = libc::O_RDWR
        | libc::O_NOFOLLOW
        | libc::O_CLOEXEC
        | libc::O_NONBLOCK
        | match mode {
            OpenMode::OpenOrCreate => libc::O_CREAT,
            OpenMode::CreateNew => libc::O_CREAT | libc::O_EXCL,
            OpenMode::Existing => 0,
        };
    // SAFETY: fixed filename, live directory, and creation mode supplied when needed.
    let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags, 0o600) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let file = unsafe { File::from_raw_fd(fd) };
    let metadata = file.metadata()?;
    if !metadata.is_file()
        || metadata.uid() != uid
        || metadata.nlink() != 1
        || metadata.mode() & 0o777 != 0o600
    {
        return Err(invalid());
    }
    // SAFETY: flock applies to this owned descriptor, held until the journal drops.
    lock_exclusive(&file)?;
    file.sync_all()?;
    directory.sync_all()?;
    Ok((file, directory))
}

/// Take the exclusive journal lock, retrying a transient refusal within a
/// bounded budget.
///
/// The lock is still required: a holder that outlives the budget reports the
/// same `WouldBlock` the single attempt did. What the retry removes is the
/// false negative. A refused `flock` says only that some other open file
/// description on this inode is exclusively locked, and one such description
/// belongs to no owner of the journal at all: a child forked by this process
/// inherits the descriptor table, and `O_CLOEXEC` closes the journal only at
/// that child's `exec`. A concurrent spawn therefore refuses the lock for the
/// fork-to-exec window, and reopening an existing journal is a recovery path
/// that must not turn that window into a hard `UncertainStorage(WouldBlock)`.
///
/// The budget is a real cutoff, not a count of tries: it is re-read after each
/// sleep and immediately before the `flock`, so once it is spent no further
/// attempt is issued. A `sleep` that overruns the budget therefore ends the
/// wait rather than buying one more attempt. The first attempt is
/// unconditional, so an uncontended journal pays none of the budget.
///
/// The wait blocks the calling thread, and the reopen is synchronous inside
/// async cleanup and reconciliation (`eval-trial`'s
/// `reconcile_verifier_custody`, `eval-external-agent`'s
/// `validate_reconciliation`, `eval-scheduler`'s `verification_inputs`, and
/// `eval-kubernetes`'s `RunCustody::open`), so a contended reopen can stall
/// that executor thread for up to the budget. No hot path reaches it.
///
/// The retry itself holds no *acquired journal* lock across the sleep — the
/// failed acquisition retains descriptors, not the lock. That is not a claim
/// about caller-held locks: `eval-kubernetes`'s `RunCustody::open` takes its
/// state mutex before calling in and holds it for the whole retry, so that
/// path sleeps under a lock it acquired, not one this helper acquired.
#[cfg(unix)]
fn lock_exclusive(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    // SAFETY: flock applies to this owned descriptor, held until the journal drops.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(());
    }
    let mut error = io::Error::last_os_error();
    if error.kind() != io::ErrorKind::WouldBlock {
        return Err(error);
    }
    #[cfg(all(test, unix))]
    if let Some(apply) = tests::ON_REFUSED.with(|slot| slot.borrow_mut().take()) {
        apply();
    }
    let started = Instant::now();
    loop {
        let remaining = LOCK_RETRY_BUDGET.saturating_sub(started.elapsed());
        std::thread::sleep(LOCK_RETRY_STEP.min(remaining));
        // Re-read the budget after the sleep, at the only point that matters:
        // the moment the lock is actually attempted. A sleep that overran the
        // budget ends the wait instead of buying one more `flock`.
        if started.elapsed() >= LOCK_RETRY_BUDGET {
            return Err(error);
        }
        // SAFETY: flock applies to this owned descriptor, held until the journal drops.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::WouldBlock {
            return Err(error);
        }
    }
}

#[cfg(not(unix))]
fn open_private(_: &File, _: OpenMode) -> io::Result<(File, File)> {
    Err(invalid())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    thread_local! {
        /// Runs once, on this thread, when [`lock_exclusive`] is next refused.
        ///
        /// A witness that must release a transient holder *between* attempts
        /// cannot do it from a timer without racing the scheduler: a thread
        /// descheduled past the timer would find the lock already free and
        /// pass without the retry. Releasing from inside the refusal makes the
        /// retry, not luck, what the assertion depends on.
        pub(super) static ON_REFUSED: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Arm [`ON_REFUSED`] for the next refused attempt on this thread.
    fn on_next_refusal(apply: impl FnOnce() + 'static) {
        ON_REFUSED.with(|slot| *slot.borrow_mut() = Some(Box::new(apply)));
    }

    #[test]
    fn fresh_creation_never_adopts_an_existing_empty_or_committed_journal() {
        let directory = tempfile::tempdir().unwrap();
        let mut journal =
            TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                .unwrap();
        assert_eq!(journal.committed_prefix().unwrap().records, 0);
        drop(journal);
        assert_eq!(
            TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        let (mut journal, events) =
            TaskCustodyJournal::open(&std::fs::File::open(directory.path()).unwrap()).unwrap();
        assert!(events.is_empty());
        journal
            .append(&serde_json::json!({"phase": "bound"}))
            .unwrap();
        drop(journal);
        let path = directory.path().join("task-custody.jsonl");
        let before = std::fs::read(&path).unwrap();
        assert!(
            TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), before);
        let (_, events) =
            TaskCustodyJournal::open(&std::fs::File::open(directory.path()).unwrap()).unwrap();
        assert_eq!(events, vec![serde_json::json!({"phase": "bound"})]);
    }

    #[test]
    fn existing_reopen_never_recreates_missing_or_linked_custody() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let root = File::open(directory.path()).unwrap();
        let path = directory.path().join("task-custody.jsonl");
        assert_eq!(
            TaskCustodyJournal::open_existing::<Value>(&root)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::NotFound
        );
        assert!(!path.exists());
        let mut journal = TaskCustodyJournal::create_new(&root).unwrap();
        journal
            .append(&serde_json::json!({"phase": "bound"}))
            .unwrap();
        let prefix = journal.committed_prefix().unwrap();
        drop(journal);
        let bytes = std::fs::read(&path).unwrap();
        let (mut journal, events) = TaskCustodyJournal::open_existing::<Value>(&root).unwrap();
        assert_eq!(events, vec![serde_json::json!({"phase": "bound"})]);
        assert_eq!(journal.committed_prefix().unwrap(), prefix);
        assert!(TaskCustodyJournal::open_existing::<Value>(&root).is_err());
        drop(journal);
        let retained = directory.path().join("retained.jsonl");
        std::fs::rename(&path, &retained).unwrap();
        assert_eq!(
            TaskCustodyJournal::open_existing::<Value>(&root)
                .err()
                .unwrap()
                .kind(),
            io::ErrorKind::NotFound
        );
        assert!(!path.exists());
        symlink(&retained, &path).unwrap();
        assert!(TaskCustodyJournal::open_existing::<Value>(&root).is_err());
        assert_eq!(std::fs::read(&retained).unwrap(), bytes);
    }

    #[test]
    fn fresh_creation_refuses_non_directory_or_linked_journal_without_following() {
        use std::os::unix::fs::symlink;
        let directory = tempfile::tempdir().unwrap();
        let regular = directory.path().join("not-a-directory");
        std::fs::write(&regular, b"original").unwrap();
        assert!(TaskCustodyJournal::create_new(&File::open(&regular).unwrap()).is_err());
        assert!(!directory.path().join("task-custody.jsonl").exists());
        let target = directory.path().join("untouched");
        std::fs::write(&target, b"original").unwrap();
        symlink(&target, directory.path().join("task-custody.jsonl")).unwrap();
        assert!(
            TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                .is_err()
        );
        assert_eq!(std::fs::read(target).unwrap(), b"original");
    }

    #[test]
    fn missing_or_identically_replaced_name_poisons_the_retained_descriptor() {
        use std::os::unix::fs::OpenOptionsExt;
        for replace in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let mut journal =
                TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                    .unwrap();
            journal
                .append(&serde_json::json!({"owned": "intent"}))
                .unwrap();
            let path = directory.path().join("task-custody.jsonl");
            let bytes = std::fs::read(&path).unwrap();
            let retained = directory.path().join("retained.jsonl");
            std::fs::rename(&path, &retained).unwrap();
            if replace {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&path)
                    .unwrap();
                file.write_all(&bytes).unwrap();
                file.sync_all().unwrap();
            }
            assert!(journal.committed_prefix().is_err());
            assert!(
                journal
                    .append(&serde_json::json!({"forbidden": true}))
                    .is_err()
            );
            assert_eq!(std::fs::read(&retained).unwrap(), bytes);
            if replace {
                assert_eq!(std::fs::read(&path).unwrap(), bytes);
            }
        }
    }

    #[test]
    fn unexpected_growth_is_not_overwritten_by_a_new_authorizing_append() {
        let directory = tempfile::tempdir().unwrap();
        let mut journal =
            TaskCustodyJournal::create_new(&std::fs::File::open(directory.path()).unwrap())
                .unwrap();
        journal
            .append(&serde_json::json!({"owned": "intent"}))
            .unwrap();
        let path = directory.path().join("task-custody.jsonl");
        let mut outside = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        outside.write_all(b"uncommitted growth\n").unwrap();
        outside.sync_all().unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(
            journal
                .append(&serde_json::json!({"forbidden": true}))
                .is_err()
        );
        assert!(journal.committed_prefix().is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn committed_prefix_matches_validated_bytes_and_survives_tail_recovery() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("task-custody.jsonl");
        let (mut journal, _) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        journal
            .append(&serde_json::json!({"kind":"binding"}))
            .unwrap();
        journal
            .append(&serde_json::json!({"kind":"intent", "nonce":"one"}))
            .unwrap();
        let prefix = journal.committed_prefix().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(prefix.records, 2);
        assert_eq!(prefix.bytes, bytes.len() as u64);
        assert_eq!(prefix.sha256, format!("{:x}", Sha256::digest(&bytes)));
        drop(journal);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"{\"unterminated\":")
            .unwrap();
        let (mut journal, events) =
            TaskCustodyJournal::open_existing::<Value>(&std::fs::File::open(root.path()).unwrap())
                .unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(journal.committed_prefix().unwrap(), prefix);
        journal
            .append(&serde_json::json!({"kind":"released"}))
            .unwrap();
        let next = journal.committed_prefix().unwrap();
        assert_eq!(next.records, 3);
        assert!(next.bytes > prefix.bytes);
        assert_ne!(next.sha256, prefix.sha256);
    }

    #[test]
    fn snapshot_detects_same_length_mutation_and_poisons_future_effects() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("task-custody.jsonl");
        let (mut journal, _) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        journal.append(&serde_json::json!({"nonce":"one"})).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        let index = bytes
            .windows(3)
            .position(|window| window == b"one")
            .unwrap();
        bytes[index..index + 3].copy_from_slice(b"two");
        std::fs::write(&path, bytes).unwrap();
        assert!(journal.committed_prefix().is_err());
        assert!(
            journal
                .append(&serde_json::json!({"kind":"effect"}))
                .is_err()
        );
        assert!(journal.committed_prefix().is_err());
    }

    #[test]
    fn append_replay_lock_and_private_nofollow_are_enforced() {
        let root = tempfile::tempdir().unwrap();
        let (mut journal, events) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        assert!(events.is_empty());
        assert!(TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).is_err());
        journal
            .append(&serde_json::json!({"kind":"intent", "nonce":"one"}))
            .unwrap();
        drop(journal);
        let (_, events) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        assert_eq!(events[0]["nonce"], "one");
        let other = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            root.path().join("task-custody.jsonl"),
            other.path().join("task-custody.jsonl"),
        )
        .unwrap();
        assert!(TaskCustodyJournal::open(&std::fs::File::open(other.path()).unwrap()).is_err());
    }

    /// A holder that releases inside the retry budget must not fail the reopen.
    /// A forked child inherits this process's descriptor table and keeps the
    /// journal's exclusive lock until it execs, so one non-blocking attempt
    /// turns a transient holder into a hard storage fault.
    ///
    /// The holder is released from inside the reopen's first refusal, not on a
    /// timer, so the reopen cannot have succeeded before the release: with the
    /// retry removed the refusal returns immediately and this row fails.
    #[test]
    fn a_transient_holder_does_not_fail_the_reopen() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().to_path_buf();
        let (mut journal, _) =
            TaskCustodyJournal::open(&std::fs::File::open(&path).unwrap()).unwrap();
        journal
            .append(&serde_json::json!({"kind":"intent", "nonce":"one"}))
            .unwrap();
        drop(journal);
        let (acquired, is_acquired) = std::sync::mpsc::channel();
        let (release, is_released) = std::sync::mpsc::channel::<()>();
        let holder_path = path.clone();
        let holder = std::thread::spawn(move || {
            let (held, _) = TaskCustodyJournal::open_existing::<Value>(
                &std::fs::File::open(&holder_path).unwrap(),
            )
            .unwrap();
            acquired.send(()).unwrap();
            let _ = is_released.recv();
            drop(held);
        });
        is_acquired.recv().unwrap();
        on_next_refusal(move || {
            let _ = release.send(());
        });
        let reopened =
            TaskCustodyJournal::open_existing::<Value>(&std::fs::File::open(&path).unwrap());
        holder.join().unwrap();
        assert!(
            reopened.is_ok(),
            "a holder that releases inside the budget must not fail the reopen"
        );
    }

    #[test]
    fn complete_invalid_envelopes_fail_closed_without_rewriting() {
        use std::os::unix::fs::OpenOptionsExt;
        for bytes in [
        b"{\"schema\":\"wrong\",\"sequence\":0,\"event\":null}\n".as_slice(),
        b"{\"schema\":\"aiperf.eval.task-custody/1\",\"sequence\":1,\"event\":null}\n",
        b"{\"schema\":\"aiperf.eval.task-custody/1\",\"sequence\":0,\"event\":null,\"unknown\":true}\n",
        b"not-json\n{\"partial\":",
    ] {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("task-custody.jsonl");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .unwrap();
        file.write_all(bytes).unwrap();
        assert!(TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).is_err());
        assert_eq!(std::fs::read(path).unwrap(), bytes);
    }
    }

    #[test]
    fn typed_replay_preserves_original_nested_field_validation() {
        use std::os::unix::fs::OpenOptionsExt;
        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Identity {
            generation: String,
        }
        #[derive(Debug, PartialEq, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Event {
            identity: Identity,
        }

        let root = tempfile::tempdir().unwrap();
        let directory = File::open(root.path()).unwrap();
        let mut journal = TaskCustodyJournal::create_new(&directory).unwrap();
        let event = Event {
            identity: Identity {
                generation: "original".into(),
            },
        };
        journal.append(&event).unwrap();
        let prefix = journal.committed_prefix().unwrap();
        drop(journal);
        let (mut journal, events) = TaskCustodyJournal::open_existing::<Event>(&directory).unwrap();
        assert_eq!(events, vec![event]);
        assert_eq!(journal.committed_prefix().unwrap(), prefix);
        drop(journal);

        for event in [
            r#"{"identity":{"generation":"first","generation":"second"}}"#,
            r#"{"identity":{"generation":"first"},"identity":{"generation":"second"}}"#,
            r#"{"identity":{"generation":"first","unknown":true}}"#,
            r#"{"identity":{"generation":"first"},"unknown":true}"#,
        ] {
            assert!(serde_json::from_str::<Value>(event).is_ok());
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("task-custody.jsonl");
            let bytes = format!(
                "{{\"schema\":\"aiperf.eval.task-custody/1\",\"sequence\":0,\"event\":{event}}}\n"
            );
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .unwrap();
            file.write_all(bytes.as_bytes()).unwrap();
            drop(file);
            assert!(
                TaskCustodyJournal::open_existing::<Event>(&File::open(root.path()).unwrap())
                    .is_err()
            );
            assert_eq!(std::fs::read(&path).unwrap(), bytes.as_bytes());
        }
    }

    #[test]
    fn interrupted_tail_preserves_committed_prefix_and_next_sequence() {
        for tail in [
            b"{\"schema\":\"aiperf.eval.task-custody/1\",\"sequence\":2,\"event\":null}".as_slice(),
            b"{\"schema\":\"aiperf.eval.task-custody/1\",\"sequence\":2,\"event\":",
        ] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("task-custody.jsonl");
            let intent = serde_json::json!({"kind":"intent", "nonce":"original"});
            let observed = serde_json::json!({"kind":"observed", "uid":"original-uid"});
            let (mut journal, _) =
                TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
            journal.append(&intent).unwrap();
            journal.append(&observed).unwrap();
            drop(journal);
            let prefix = std::fs::read(&path).unwrap();
            std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(tail)
                .unwrap();

            let (mut journal, events) =
                TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
            assert_eq!(events, vec![intent.clone(), observed.clone()]);
            assert_eq!(std::fs::read(&path).unwrap(), prefix);
            let released = serde_json::json!({"kind":"released", "uid":"original-uid"});
            journal.append(&released).unwrap();
            drop(journal);
            let (_, events) =
                TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
            assert_eq!(events, vec![intent, observed, released]);
            let bytes = std::fs::read(path).unwrap();
            assert!(bytes.starts_with(&prefix));
            let next: Record = serde_json::from_slice(&bytes[prefix.len()..]).unwrap();
            assert_eq!(next.sequence, 2);
        }
    }

    #[test]
    fn original_line_binding_rejects_object_role_alias_without_rewriting() {
        use crate::model::wire::task::resource_custody::TaskResourceCustodyEventV1 as Event;
        use crate::model::wire::task::runtime::{TaskRole, TrialExecutionContext};
        let root = tempfile::tempdir().unwrap();
        let directory = File::open(root.path()).unwrap();
        let binding = Event::binding(
            TrialExecutionContext {
                profile: "model".into(),
                task: "task".into(),
                repetition_index: 0,
                trial: 0,
                generation: 1,
            },
            TaskRole::Verifier,
        );
        let mut journal = TaskCustodyJournal::create_new(&directory).unwrap();
        journal.append(&binding).unwrap();
        drop(journal);
        let (journal, events) = TaskCustodyJournal::open_existing::<Event>(&directory).unwrap();
        assert_eq!(events, vec![binding]);
        drop(journal);
        let path = root.path().join("task-custody.jsonl");
        let original = std::fs::read_to_string(&path).unwrap();
        let alias = original.replacen("\"role\":\"verifier\"", "\"role\":{\"verifier\":null}", 1);
        assert_ne!(alias, original);
        assert!(serde_json::from_str::<Value>(&alias).is_ok());
        std::fs::write(&path, alias.as_bytes()).unwrap();
        assert!(TaskCustodyJournal::open_existing::<Event>(&directory).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), alias.as_bytes());
    }

    #[test]
    fn interrupted_first_record_can_restart_but_oversized_tail_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("task-custody.jsonl");
        let (journal, _) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        drop(journal);
        std::fs::write(&path, b"{\"schema\":").unwrap();
        let (mut journal, events) =
            TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).unwrap();
        assert!(events.is_empty());
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        journal
            .append(&serde_json::json!({"kind":"binding"}))
            .unwrap();
        drop(journal);
        let prefix = std::fs::read(&path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(&vec![b'x'; MAX_RECORD_BYTES + 1])
            .unwrap();
        let before = std::fs::read(&path).unwrap();
        assert!(TaskCustodyJournal::open(&std::fs::File::open(root.path()).unwrap()).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(before.starts_with(&prefix));
    }
}
