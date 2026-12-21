// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared `aiperf.eval.journal/1` persistence (Protected): one JSON record
//! per line, `seq` dense from 0, each record fsynced before its owning driver
//! acts on it. The journal is the suite's single source of truth: `eval
//! resume` replays it, and `results.jsonl` and `records/<profile>.jsonl` are
//! rebuilt from it in journal order.
//!
//! Generations: `eval run` writes generation 0 (`journal.jsonl`); each `eval
//! regrade` writes the next generation to its own file
//! (`journal.<n>.jsonl`) and never edits an earlier one.
//!
//! Crash tolerance: a bounded torn final line (a write the crash interrupted,
//! never fsynced, so never acted on) is dropped on reopen; an overlong torn
//! suffix, malformed line or out-of-sequence line refuses the journal.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use serde::{Deserialize, Serialize};

use crate::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};

/// The bound on one journal file (a suite of the largest admissible size
/// journals far less).
pub const MAX_JOURNAL_BYTES: u64 = 1 << 30;
/// The bound on one journal line.
pub const MAX_RECORD_BYTES: usize = 64 * 1024;

/// One journal line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalJournalRecord {
    /// Dense from 0 within one generation file.
    pub seq: u64,
    /// The injected clock's time of the append (diagnostic; never compared).
    pub at_ns: i64,
    /// What happened.
    pub event: EvalJournalEvent,
}

/// Why a journal could not be created, read or appended.
#[derive(Debug, thiserror::Error)]
pub enum JournalError {
    /// The journal file could not be created, read or synced.
    #[error("journal I/O on {path}: {source}")]
    Io {
        /// The journal path.
        path: PathBuf,
        /// The failure.
        source: std::io::Error,
    },
    /// A complete line is malformed or out of sequence, a line or unterminated
    /// suffix exceeds the record bound, a strict reader finds a torn final
    /// line, or the file is not a journal generation.
    #[error("journal {path} is corrupt at line {line}: {reason}")]
    Corrupt {
        /// The journal path.
        path: PathBuf,
        /// One-based line number.
        line: usize,
        /// What is wrong.
        reason: String,
    },
    /// A record could not be serialized.
    #[error("serializing a journal record: {0}")]
    Serialize(#[from] serde_json::Error),
}

/// An open journal generation. [`EvalJournal::append`] writes and fsyncs one
/// record at a time; [`EvalJournal::stage`] + [`EvalJournal::sync`] batch a
/// decision group into one fsync. The ordering contract is unchanged: no
/// staged record is acted on (dispatched, retried, aborted) before the
/// [`EvalJournal::sync`] that makes it durable.
pub struct EvalJournal {
    path: PathBuf,
    file: File,
    next_seq: u64,
    clock: Rc<dyn Clock>,
    /// Durable syncs performed (test seam proving batching).
    #[cfg(any(test, feature = "test-util"))]
    syncs: std::cell::Cell<u64>,
}

impl EvalJournal {
    /// Creates a new generation file (create-new, no-follow, 0600) and
    /// appends its `Opened` record.
    pub fn create(
        path: &Path,
        clock: Rc<dyn Clock>,
        opened: EvalJournalEvent,
    ) -> Result<Self, JournalError> {
        let file = create_new(path).map_err(|source| JournalError::Io {
            path: path.to_owned(),
            source,
        })?;
        let journal = Self::create_opened(path, file, clock, opened)?;
        sync_parent(path).map_err(|source| JournalError::Io {
            path: path.to_owned(),
            source,
        })?;
        Ok(journal)
    }

    /// Creates the same versioned journal beneath original held run custody.
    /// Only `name` is opened relative to that descriptor; its diagnostic label
    /// is never reopened. The Opened record and original parent entry are synced
    /// before returning, without granting scheduling or recovery authority.
    #[cfg(unix)]
    pub fn create_at(
        directory: &File,
        name: &str,
        clock: Rc<dyn Clock>,
        opened: EvalJournalEvent,
    ) -> Result<Self, JournalError> {
        let path = Path::new(name);
        let file = aiperf_core::fsio::artifact_file::create_new_file_at(directory, name).map_err(
            |error| JournalError::Io {
                path: path.to_owned(),
                source: std::io::Error::other(error),
            },
        )?;
        let journal = Self::create_opened(path, file, clock, opened)?;
        directory.sync_all().map_err(|source| JournalError::Io {
            path: path.to_owned(),
            source,
        })?;
        Ok(journal)
    }

    fn create_opened(
        path: &Path,
        file: File,
        clock: Rc<dyn Clock>,
        opened: EvalJournalEvent,
    ) -> Result<Self, JournalError> {
        let mut journal = Self {
            path: path.to_owned(),
            file,
            next_seq: 0,
            clock,
            #[cfg(any(test, feature = "test-util"))]
            syncs: std::cell::Cell::new(0),
        };
        journal.append(opened)?;
        Ok(journal)
    }

    /// Reopens an existing generation for appending after reading it back:
    /// returns the journal and its records. A bounded torn final line is
    /// truncated away; an overlong torn suffix or any other defect refuses
    /// without repairing the file.
    pub fn reopen(
        path: &Path,
        clock: Rc<dyn Clock>,
    ) -> Result<(Self, Vec<EvalJournalRecord>), JournalError> {
        let (records, valid_len) = read_records(path)?;
        let file = open_append(path).map_err(|source| JournalError::Io {
            path: path.to_owned(),
            source,
        })?;
        let current_len = file
            .metadata()
            .map_err(|source| JournalError::Io {
                path: path.to_owned(),
                source,
            })?
            .len();
        if current_len != valid_len {
            tracing::warn!(
                journal = %path.display(),
                torn_bytes = current_len - valid_len,
                "dropping the journal's torn final line (an unsynced write the crash interrupted)"
            );
            file.set_len(valid_len)
                .and_then(|()| file.sync_all())
                .map_err(|source| JournalError::Io {
                    path: path.to_owned(),
                    source,
                })?;
        }
        Ok((
            Self {
                path: path.to_owned(),
                file,
                next_seq: records.len() as u64,
                clock,
                #[cfg(any(test, feature = "test-util"))]
                syncs: std::cell::Cell::new(0),
            },
            records,
        ))
    }

    /// Appends one event and fsyncs it before returning.
    pub fn append(&mut self, event: EvalJournalEvent) -> Result<u64, JournalError> {
        let seq = self.stage(event)?;
        self.sync()?;
        Ok(seq)
    }

    /// Writes one record without syncing: it becomes durable at the next
    /// [`Self::sync`]. Sequences stay dense and ordered exactly as
    /// [`Self::append`] would write them.
    pub fn stage(&mut self, event: EvalJournalEvent) -> Result<u64, JournalError> {
        if let Some(reason) = program_event_error(&event) {
            return Err(JournalError::Corrupt {
                path: self.path.clone(),
                line: usize::try_from(self.next_seq)
                    .unwrap_or(usize::MAX)
                    .saturating_add(1),
                reason: reason.to_owned(),
            });
        }
        let record = EvalJournalRecord {
            seq: self.next_seq,
            at_ns: self.clock.now_ns(),
            event,
        };
        let mut line = serde_json::to_vec(&record)?;
        if line.len() > MAX_RECORD_BYTES {
            return Err(JournalError::Corrupt {
                path: self.path.clone(),
                line: usize::try_from(self.next_seq).unwrap_or(usize::MAX) + 1,
                reason: "record exceeds the line bound".to_owned(),
            });
        }
        line.push(b'\n');
        self.file
            .write_all(&line)
            .map_err(|source| JournalError::Io {
                path: self.path.clone(),
                source,
            })?;
        self.next_seq += 1;
        Ok(record.seq)
    }

    /// Fsyncs every staged record. No staged record may be acted on before
    /// this returns.
    pub fn sync(&mut self) -> Result<(), JournalError> {
        #[cfg(any(test, feature = "test-util"))]
        self.syncs.set(self.syncs.get() + 1);
        self.file.sync_data().map_err(|source| JournalError::Io {
            path: self.path.clone(),
            source,
        })
    }

    /// Durable syncs performed so far (batching proof).
    #[cfg(any(test, feature = "test-util"))]
    pub fn sync_count(&self) -> u64 {
        self.syncs.get()
    }

    /// The next record's sequence number (the count appended so far).
    #[cfg(any(test, feature = "test-util"))]
    pub fn next_seq(&self) -> u64 {
        self.next_seq
    }

    /// Checks that a caller's original held directory entry still names this
    /// writer's inode, without reopening its parent pathname. This detects entry
    /// substitution, not exclusion of later same-UID mutation or runtime authority.
    #[cfg(unix)]
    pub fn verify_entry_at(&self, directory: &File, name: &str) -> Result<(), JournalError> {
        use std::os::unix::fs::MetadataExt as _;
        let io = |source| JournalError::Io {
            path: PathBuf::from(name),
            source,
        };
        let named = aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name)
            .map_err(|error| io(std::io::Error::other(error)))?;
        let original = self.file.metadata().map_err(io)?;
        let actual = named.metadata().map_err(io)?;
        if original.dev() != actual.dev() || original.ino() != actual.ino() {
            return Err(io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "original journal entry was replaced",
            )));
        }
        Ok(())
    }

    /// The generation file.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Reads a generation without opening it for append (regrade and report
/// readers). Refuses a torn final line: only a reopening writer may drop it.
pub fn read_journal(path: &Path) -> Result<Vec<EvalJournalRecord>, JournalError> {
    let (records, valid_len) = read_records(path)?;
    let len = std::fs::symlink_metadata(path)
        .map_err(|source| JournalError::Io {
            path: path.to_owned(),
            source,
        })?
        .len();
    if len != valid_len {
        return Err(JournalError::Corrupt {
            path: path.to_owned(),
            line: records.len() + 1,
            reason: "torn final line (resume the run to repair it)".to_owned(),
        });
    }
    Ok(records)
}

/// Parses every complete line; returns the records and the byte length of
/// the complete prefix (excluding a torn, newline-less final line). The torn
/// suffix has the same per-record bound as a complete line.
pub fn read_records(path: &Path) -> Result<(Vec<EvalJournalRecord>, u64), JournalError> {
    let io = |source| JournalError::Io {
        path: path.to_owned(),
        source,
    };
    let file = open_read(path).map_err(io)?;
    let mut bytes = Vec::new();
    file.take(MAX_JOURNAL_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > MAX_JOURNAL_BYTES {
        return Err(JournalError::Corrupt {
            path: path.to_owned(),
            line: 0,
            reason: "journal exceeds its size bound".to_owned(),
        });
    }
    let complete_len = bytes
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map_or(0, |at| at + 1);
    let mut records = Vec::new();
    for (index, line) in bytes[..complete_len]
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .enumerate()
    {
        let corrupt = |reason: String| JournalError::Corrupt {
            path: path.to_owned(),
            line: index + 1,
            reason,
        };
        if line.len() > MAX_RECORD_BYTES {
            return Err(corrupt("line exceeds the record bound".to_owned()));
        }
        let record: EvalJournalRecord =
            serde_json::from_slice(line).map_err(|error| corrupt(error.to_string()))?;
        if record.seq != index as u64 {
            return Err(corrupt(format!(
                "sequence {} where {index} was expected",
                record.seq
            )));
        }
        match (&record.event, index) {
            (EvalJournalEvent::Opened { schema, .. }, 0) if schema == JOURNAL_SCHEMA => {}
            (EvalJournalEvent::Opened { .. }, 0) => {
                return Err(corrupt(format!("the schema is not {JOURNAL_SCHEMA}")));
            }
            (_, 0) => return Err(corrupt("the first record is not Opened".to_owned())),
            (EvalJournalEvent::Opened { .. }, _) => {
                return Err(corrupt("Opened after the first record".to_owned()));
            }
            _ => {}
        }
        if let EvalJournalEvent::TrialFinished {
            reward: Some(reward),
            ..
        } = &record.event
            && !reward.is_finite()
        {
            return Err(corrupt("non-finite reward".to_owned()));
        }
        if let Some(reason) = program_event_error(&record.event) {
            return Err(corrupt(reason.to_owned()));
        }
        records.push(record);
    }
    if bytes.len() - complete_len > MAX_RECORD_BYTES {
        return Err(JournalError::Corrupt {
            path: path.to_owned(),
            line: records.len() + 1,
            reason: "line exceeds the record bound".to_owned(),
        });
    }
    if records.is_empty() {
        return Err(JournalError::Corrupt {
            path: path.to_owned(),
            line: 1,
            reason: "no Opened record".to_owned(),
        });
    }
    if records
        .iter()
        .rev()
        .skip(1)
        .any(|record| matches!(record.event, EvalJournalEvent::Closed { .. }))
    {
        return Err(JournalError::Corrupt {
            path: path.to_owned(),
            line: records.len(),
            reason: "records after Closed".to_owned(),
        });
    }
    Ok((records, complete_len as u64))
}

fn program_event_error(event: &EvalJournalEvent) -> Option<&'static str> {
    match event {
        EvalJournalEvent::StepAgentRecorded { step, record }
            if !step
                .session_record_path()
                .is_ok_and(|canonical| &canonical == record) =>
        {
            Some("noncanonical step session record")
        }
        EvalJournalEvent::StepClosed { closure }
            if closure.reward.is_some_and(|reward| !reward.is_finite()) =>
        {
            Some("non-finite reward")
        }
        _ => None,
    }
}

#[cfg(unix)]
fn create_new(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(path)
}

#[cfg(not(unix))]
fn create_new(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
}

#[cfg(unix)]
fn open_append(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_APPEND)
        .open(path)
}

#[cfg(not(unix))]
fn open_append(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new().append(true).open(path)
}

#[cfg(unix)]
fn open_read(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

#[cfg(not(unix))]
fn open_read(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// Fsyncs the directory holding `path`, so a new file's entry is durable.
fn sync_parent(path: &Path) -> std::io::Result<()> {
    match path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        Some(parent) => File::open(parent)?.sync_all(),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::report::classification::TrialClassification;
    use crate::model::wire::trial::identity::{RepetitionKey, RunRelativePath, TrialKey};
    use aiperf_core::clock::SimClock;

    fn opened() -> EvalJournalEvent {
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.to_owned(),
            generation: 0,
            plan_digest: "p".repeat(64),
            comparability_key: "c".repeat(64),
            aiperf: "0.0.0".to_owned(),
        }
    }

    fn key() -> TrialKey {
        TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "a".to_owned(),
                task_id: "t".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        }
    }

    #[test]
    fn nonfinite_reward_refusal_does_not_write_or_advance_the_journal() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock, opened()).unwrap();
        let finished = |reward: Option<f64>| EvalJournalEvent::TrialFinished {
            key: key(),
            classification: if reward.is_some() {
                TrialClassification::Scored {
                    passed: false,
                    authority: crate::model::report::vocabulary::Authority::AiperfVerified,
                }
            } else {
                TrialClassification::Excluded {
                    reason: crate::model::report::classification::ExclusionReason::InvalidVerifier,
                }
            },
            reward,
            record: key()
                .directory()
                .join("verify-0")
                .unwrap()
                .join("verification.json")
                .unwrap(),
            trajectory_sha256: None,
            stop: None,
            frozen_patch: false,
            session_retire_errors: 0,
        };
        let original = std::fs::read(&path).unwrap();
        let original_syncs = journal.sync_count();
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let event = finished(Some(value));
            assert!(serde_json::to_vec(&event).is_err());
            assert!(journal.append(event).is_err());
            assert_eq!(journal.next_seq(), 1);
            assert_eq!(journal.sync_count(), original_syncs);
            assert_eq!(std::fs::read(&path).unwrap(), original);
        }
        let rewards = [None, Some(0.0), Some(-0.0), Some(f64::MAX), Some(-f64::MAX)];
        for (index, reward) in rewards.into_iter().enumerate() {
            assert_eq!(journal.append(finished(reward)).unwrap(), index as u64 + 1);
        }
        let records = read_journal(&path).unwrap();
        assert_eq!(records.len(), rewards.len() + 1);
        for (record, expected) in records[1..].iter().zip(rewards) {
            let EvalJournalEvent::TrialFinished { reward, .. } = &record.event else {
                panic!("the original terminal event must remain present");
            };
            assert_eq!(reward.map(f64::to_bits), expected.map(f64::to_bits));
        }
    }

    #[test]
    fn records_append_densely_and_read_back() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock.clone(), opened()).unwrap();
        journal
            .append(EvalJournalEvent::TrialStarted {
                key: key(),
                verify_only: false,
            })
            .unwrap();
        journal
            .append(EvalJournalEvent::Closed { complete: true })
            .unwrap();
        let records = read_journal(&path).unwrap();
        assert_eq!(records.len(), 3);
        assert_eq!(records[2].seq, 2);
        assert!(
            EvalJournal::create(&path, clock, opened()).is_err(),
            "a generation file is never replaced"
        );
    }

    #[cfg(unix)]
    #[test]
    fn held_journal_creation_and_appends_survive_parent_label_replacement() {
        let root = tempfile::tempdir().unwrap();
        let label = root.path().join("run");
        std::fs::create_dir(&label).unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&label).unwrap();
        let original = root.path().join("original");
        std::fs::rename(&label, &original).unwrap();
        std::fs::create_dir(&label).unwrap();
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal =
            EvalJournal::create_at(&held, "journal.jsonl", clock.clone(), opened()).unwrap();
        journal.verify_entry_at(&held, "journal.jsonl").unwrap();
        journal
            .append(EvalJournalEvent::TrialStarted {
                key: key(),
                verify_only: false,
            })
            .unwrap();
        journal
            .append(EvalJournalEvent::Closed { complete: true })
            .unwrap();
        journal.verify_entry_at(&held, "journal.jsonl").unwrap();
        let records = read_journal(&original.join("journal.jsonl")).unwrap();
        assert_eq!(
            records.iter().map(|record| record.seq).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            records[2].event,
            EvalJournalEvent::Closed { complete: true }
        );
        assert!(!label.join("journal.jsonl").exists());
        assert!(EvalJournal::create_at(&held, "journal.jsonl", clock.clone(), opened()).is_err());
        assert!(EvalJournal::create_at(&held, "../escape.jsonl", clock, opened()).is_err());
        assert!(!root.path().join("escape.jsonl").exists());
    }

    #[cfg(unix)]
    #[test]
    fn held_journal_entry_check_rejects_identical_replacement_without_touching_it() {
        let root = tempfile::tempdir().unwrap();
        let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let journal = EvalJournal::create_at(&held, "journal.jsonl", clock, opened()).unwrap();
        journal.verify_entry_at(&held, "journal.jsonl").unwrap();
        let bytes = std::fs::read(root.path().join("journal.jsonl")).unwrap();
        std::fs::rename(
            root.path().join("journal.jsonl"),
            root.path().join("detached.jsonl"),
        )
        .unwrap();
        aiperf_core::fsio::artifact_file::write_create_new_at(&held, "journal.jsonl", &bytes)
            .unwrap();
        assert!(journal.verify_entry_at(&held, "journal.jsonl").is_err());
        assert_eq!(journal.next_seq(), 1);
        assert_eq!(
            std::fs::read(root.path().join("journal.jsonl")).unwrap(),
            bytes
        );
        assert_eq!(
            std::fs::read(root.path().join("detached.jsonl")).unwrap(),
            bytes
        );
    }

    #[test]
    fn staged_records_become_durable_in_one_sync_in_dense_order() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock, opened()).unwrap();
        assert_eq!(journal.sync_count(), 1, "the Opened append synced");
        let started = journal
            .stage(EvalJournalEvent::TrialStarted {
                key: key(),
                verify_only: false,
            })
            .unwrap();
        let closed = journal
            .stage(EvalJournalEvent::Closed { complete: true })
            .unwrap();
        assert_eq!((started, closed), (1, 2), "staged sequences stay dense");
        assert_eq!(
            journal.sync_count(),
            1,
            "a staged record is not durable before the batch sync"
        );
        journal.sync().unwrap();
        assert_eq!(journal.sync_count(), 2, "one fsync covers the batch");
        let records = read_journal(&path).unwrap();
        assert_eq!(records.len(), 3);
        assert_eq!(records[1].seq, 1);
        assert_eq!(records[2].seq, 2);
    }

    #[test]
    fn a_torn_final_line_is_dropped_on_reopen_and_refused_by_readers() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock.clone(), opened()).unwrap();
        journal
            .append(EvalJournalEvent::TrialStarted {
                key: key(),
                verify_only: false,
            })
            .unwrap();
        drop(journal);
        let intact = std::fs::read(&path).unwrap();
        let mut torn = intact.clone();
        torn.extend_from_slice(br#"{"seq":2,"at_ns":0,"event":{"kind":"clo"#);
        std::fs::write(&path, &torn).unwrap();
        assert!(read_journal(&path).is_err(), "readers refuse a torn tail");
        let (mut journal, records) = EvalJournal::reopen(&path, clock).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(std::fs::read(&path).unwrap(), intact, "the tail is gone");
        assert_eq!(journal.next_seq(), 2);
        journal
            .append(EvalJournalEvent::Closed { complete: true })
            .unwrap();
        assert_eq!(read_journal(&path).unwrap().len(), 3);
    }

    #[test]
    fn torn_record_bound_controls_readers_and_reopen() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let journal = EvalJournal::create(&path, clock.clone(), opened()).unwrap();
        drop(journal);
        let intact = std::fs::read(&path).unwrap();

        let mut bounded = intact.clone();
        bounded.resize(bounded.len() + MAX_RECORD_BYTES, b'x');
        std::fs::write(&path, &bounded).unwrap();
        let (records, valid_len) = read_records(&path).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(valid_len, intact.len() as u64);
        let (journal, records) = EvalJournal::reopen(&path, clock.clone()).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(journal.next_seq(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), intact);
        drop(journal);

        let mut oversized = intact.clone();
        oversized.resize(oversized.len() + MAX_RECORD_BYTES + 1, b'x');
        std::fs::write(&path, &oversized).unwrap();
        assert!(read_records(&path).is_err());
        assert!(EvalJournal::reopen(&path, clock).is_err());
        assert_eq!(
            std::fs::read(&path).unwrap(),
            oversized,
            "an overlong torn suffix is corruption, not a repairable write"
        );
    }

    fn program_events() -> [EvalJournalEvent; 3] {
        use crate::model::wire::artifact_capture::{
            ArtifactCaptureFileIdentity, ArtifactCaptureSeal,
        };
        use crate::model::wire::fresh_replay::StepInputSeal;
        use crate::model::wire::step::identity::{
            StepClosure, StepClosureRecord, StepKey, StepSealRecord,
        };
        let step = StepKey {
            attempt: key(),
            plan_digest: "p".repeat(64),
            ordinal: 0,
        };
        let file = ArtifactCaptureFileIdentity {
            length: 0,
            sha256: [0; 32],
        };
        [
            EvalJournalEvent::StepAgentRecorded {
                record: step.session_record_path().unwrap(),
                step: step.clone(),
            },
            EvalJournalEvent::StepSealed {
                seal: StepSealRecord::new(
                    step.clone(),
                    "setup".into(),
                    StepInputSeal {
                        artifacts: ArtifactCaptureSeal {
                            version: 1,
                            artifacts: 0,
                            members: 0,
                            descriptor: file.clone(),
                            payloads: file.clone(),
                            names: file,
                        },
                        fresh_replay: None,
                    },
                    aiperf_core::digest::artifact_digest::ArtifactDigest::from_bytes(b"verifier"),
                ),
            },
            EvalJournalEvent::StepClosed {
                closure: StepClosureRecord::new(
                    step,
                    RunRelativePath::new("trials/a/t/rep-0/trial-0/verify-0/verification.json")
                        .unwrap(),
                    Some(0.0),
                    StepClosure::Closed {},
                ),
            },
        ]
    }

    #[test]
    fn original_program_events_round_trip_without_changing_parent_terminals() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock, opened()).unwrap();
        journal
            .append(EvalJournalEvent::TrialStarted {
                key: key(),
                verify_only: false,
            })
            .unwrap();
        for event in program_events() {
            journal.append(event).unwrap();
        }
        journal
            .append(EvalJournalEvent::Closed { complete: false })
            .unwrap();
        let records = read_journal(&path).unwrap();
        assert_eq!(records.len(), 6);
        assert_eq!(
            records[2..5]
                .iter()
                .map(|record| record.event.clone())
                .collect::<Vec<_>>(),
            program_events()
        );
        assert_eq!(
            records
                .iter()
                .filter(|record| matches!(record.event, EvalJournalEvent::TrialStarted { .. }))
                .count(),
            1
        );
        assert!(
            !records
                .iter()
                .any(|record| matches!(record.event, EvalJournalEvent::TrialFinished { .. }))
        );
        let original = std::fs::read_to_string(&path).unwrap();
        let nonfinite = original.replace("\"reward\":0.0", "\"reward\":1e999");
        assert_ne!(original, nonfinite);
        std::fs::write(&path, nonfinite).unwrap();
        assert!(matches!(
            read_journal(&path),
            Err(JournalError::Corrupt { .. })
        ));
        let foreign = original.replace("step-0/session.json", "step-1/session.json");
        assert_ne!(original, foreign);
        std::fs::write(&path, foreign).unwrap();
        assert!(matches!(
            read_journal(&path),
            Err(JournalError::Corrupt { .. })
        ));
    }

    #[test]
    fn program_writer_rejects_nonfinite_or_noncanonical_events_before_ack() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("journal.jsonl");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut journal = EvalJournal::create(&path, clock, opened()).unwrap();
        let before = std::fs::read(&path).unwrap();
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut event = program_events()[2].clone();
            let EvalJournalEvent::StepClosed { closure } = &mut event else {
                panic!("unexpected test case")
            };
            closure.reward = Some(value);
            assert!(journal.append(event).is_err());
            assert_eq!(journal.next_seq(), 1);
            assert_eq!(std::fs::read(&path).unwrap(), before);
        }
        let mut event = program_events()[0].clone();
        let EvalJournalEvent::StepAgentRecorded { record, .. } = &mut event else {
            panic!("unexpected test case")
        };
        *record = RunRelativePath::new("trials/foreign/step-0/session.json").unwrap();
        assert!(journal.append(event).is_err());
        assert_eq!(journal.next_seq(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn program_event_nested_unknown_fields_refuse() {
        for (event, nested) in program_events()
            .into_iter()
            .zip(["step", "seal", "closure"])
        {
            let mut value = serde_json::to_value(event).unwrap();
            value[nested]
                .as_object_mut()
                .unwrap()
                .insert("foreign".into(), serde_json::json!(true));
            assert!(serde_json::from_value::<EvalJournalEvent>(value).is_err());
        }
    }

    #[test]
    fn malformed_out_of_sequence_and_schema_defects_refuse() {
        let root = tempfile::tempdir().unwrap();
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let path = root.path().join("journal.jsonl");
        EvalJournal::create(&path, clock, opened()).unwrap();
        let good = std::fs::read_to_string(&path).unwrap();
        for bad in [
            format!(
                "{good}{{\"seq\":5,\"at_ns\":0,\"event\":{{\"kind\":\"closed\",\"complete\":true}}}}\n"
            ),
            format!("{good}not json\n"),
            good.replace(JOURNAL_SCHEMA, "aiperf.eval.journal/0"),
            "{\"seq\":0,\"at_ns\":0,\"event\":{\"kind\":\"closed\",\"complete\":true}}\n"
                .to_owned(),
            format!(
                "{good}{{\"seq\":1,\"at_ns\":0,\"event\":{{\"kind\":\"closed\",\"complete\":true}}}}\n{{\"seq\":2,\"at_ns\":0,\"event\":{{\"kind\":\"closed\",\"complete\":true}}}}\n"
            ),
            format!(
                "{good}{{\"seq\":1,\"at_ns\":0,\"event\":{{\"kind\":\"closed\",\"complete\":true}},\"extra\":1}}\n"
            ),
        ] {
            std::fs::write(&path, &bad).unwrap();
            assert!(
                matches!(read_journal(&path), Err(JournalError::Corrupt { .. })),
                "{bad}"
            );
        }
    }
}
