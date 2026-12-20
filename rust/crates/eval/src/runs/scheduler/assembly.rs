// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The suite's derived artifacts, rebuilt from the journal alone:
//!
//! - `results.jsonl` (Protected; `report.json` is derived from it):
//!   one `aiperf.eval.result/1` row per planned repetition, in repetition order, with
//!   the repetition's final classification and reward. Rows carry outcomes only —
//!   no trial ordinals, times or paths — so a run resumed from a journal
//!   truncated at any record yields the identical file (claim 1).
//! - `records/<profile>.jsonl` (Protected): the standard request records of
//!   every trial the journal marks finished, in journal order, each trial
//!   exactly once (a verify-only rerun adds none), each row augmented with
//!   `task_id`, `repetition_index`, `trial_index` and `agent_path` (claim 8).
//!
//! Both are replaced atomically (write a sibling temporary file, fsync,
//! rename), so a crash leaves either the old or the new file.

mod metrics;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use crate::model::report::classification::TrialClassification;
use aiperf_core::model::agent::stop::AgentStopReason;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::plan::EnvironmentDisclosure;
use crate::model::wire::journal::EvalJournalEvent;
use crate::model::wire::trial::identity::RepetitionKey;
use crate::model::wire::trial::identity::TrialKey;
use crate::runs::journal::EvalJournalRecord;

/// The `results.jsonl` row schema tag.
pub const RESULT_SCHEMA: &str = "aiperf.eval.result/1";

/// One trial's final journaled terminal.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalOutcome {
    /// The trial that produced it.
    pub key: TrialKey,
    /// Its classification.
    pub classification: TrialClassification,
    /// Its reward, when scored.
    pub reward: Option<f64>,
    /// The agent's stop, when the agent ran.
    pub stop: Option<AgentStopReason>,
    /// Whether the trial holds a frozen patch.
    pub frozen_patch: bool,
}

/// Every trial's final outcome across `generations` (later records and
/// later generations supersede earlier ones).
pub fn final_outcomes(
    generations: &[Vec<EvalJournalRecord>],
) -> BTreeMap<RepetitionKey, FinalOutcome> {
    let mut outcomes = BTreeMap::new();
    for record in generations.iter().flatten() {
        if let EvalJournalEvent::TrialFinished {
            key,
            classification,
            reward,
            stop,
            frozen_patch,
            ..
        } = &record.event
        {
            outcomes.insert(
                key.repetition.clone(),
                FinalOutcome {
                    key: key.clone(),
                    classification: *classification,
                    reward: *reward,
                    stop: *stop,
                    frozen_patch: *frozen_patch,
                },
            );
        }
    }
    outcomes
}

#[derive(Serialize)]
struct ResultRow<'a> {
    schema: &'static str,
    endpoint_profile_id: &'a str,
    task_id: &'a str,
    repetition_index: u32,
    status: &'static str,
    classification: Option<TrialClassification>,
    reward: Option<f64>,
    stop: Option<AgentStopReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    environment: Option<&'a EnvironmentDisclosure>,
}

/// Writes `results.jsonl` for `order` and returns its SHA-256.
pub fn write_results(
    run_dir: &Path,
    order: &[RepetitionKey],
    outcomes: &BTreeMap<RepetitionKey, FinalOutcome>,
    environment: Option<&BTreeMap<String, EnvironmentDisclosure>>,
) -> Result<String, String> {
    let mut bytes = Vec::new();
    for trial in order {
        let outcome = outcomes.get(trial);
        let row = ResultRow {
            schema: RESULT_SCHEMA,
            endpoint_profile_id: &trial.endpoint_profile_id,
            task_id: &trial.task_id,
            repetition_index: trial.repetition_index,
            status: if outcome.is_some() {
                "finished"
            } else {
                "not_run"
            },
            classification: outcome.map(|outcome| outcome.classification),
            reward: outcome.and_then(|outcome| outcome.reward),
            stop: outcome.and_then(|outcome| outcome.stop),
            environment: environment.and_then(|labels| labels.get(&trial.task_id)),
        };
        serde_json::to_writer(&mut bytes, &row).map_err(|error| error.to_string())?;
        bytes.push(b'\n');
    }
    replace_file(&run_dir.join("results.jsonl"), |file| {
        file.write_all(&bytes)
    })?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

/// Rebuilds `records/<profile>.jsonl` for every profile from the trials
/// the journal marks finished, in journal order, each trial once.
pub fn assemble_records(
    owner: &super::RunDirLock,
    profiles: &[String],
    generations: &[Vec<EvalJournalRecord>],
) -> Result<(), String> {
    let run_dir = owner.root();
    let mut steps: BTreeMap<TrialKey, BTreeSet<u32>> = BTreeMap::new();
    for record in generations.iter().flatten() {
        let step = match &record.event {
            EvalJournalEvent::StepAgentRecorded { step, .. } => step,
            // A journal may record session rows only at seal, without a
            // separate session-publication event.
            EvalJournalEvent::StepSealed { seal } => &seal.step,
            _ => continue,
        };
        steps
            .entry(step.attempt.clone())
            .or_default()
            .insert(step.ordinal);
    }
    let mut by_profile: BTreeMap<&str, Vec<&TrialKey>> = profiles
        .iter()
        .map(|profile| (profile.as_str(), Vec::new()))
        .collect();
    let mut seen = BTreeSet::new();
    for record in generations.iter().flatten() {
        if let EvalJournalEvent::TrialFinished { key, .. } = &record.event
            && seen.insert(key.clone())
        {
            by_profile
                .get_mut(key.repetition.endpoint_profile_id.as_str())
                .ok_or_else(|| format!("the journal names an unplanned profile in {key}"))?
                .push(key);
        }
    }
    let records_dir = run_dir.join("records");
    for (profile, keys) in by_profile {
        let mut present = 0;
        replace_file(&records_dir.join(format!("{profile}.jsonl")), |file| {
            for key in &keys {
                if append_trial_rows(owner, key, steps.get(*key), file)
                    .map_err(std::io::Error::other)?
                {
                    present += 1;
                }
            }
            Ok(())
        })?;
        if let Err(error) =
            metrics::write_profile_metrics(run_dir, profile, present, keys.len() as u64 - present)
        {
            let name = format!("{profile}.json");
            match invalidate_artifacts(&run_dir.join("metrics"), &[&name]) {
                Ok(()) => {
                    tracing::warn!(profile, reason = %error, "eval run metrics unavailable; stale artifact removed")
                }
                Err(cleanup) => {
                    return Err(format!(
                        "eval run metrics unavailable; canonical artifact MAY REMAIN STALE and must not be trusted: {cleanup}"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn append_record_rows(
    owner: &super::RunDirLock,
    key: &TrialKey,
    step: Option<u32>,
    out: &mut std::fs::File,
) -> Result<bool, String> {
    let mut directory = owner.root().join(key.directory().as_str());
    if let Some(ordinal) = step {
        directory.push(format!("step-{ordinal}"));
    }
    let path = directory.join("records.jsonl");
    #[cfg(unix)]
    let file = (|| -> anyhow::Result<std::fs::File> {
        let mut custody = owner.directory.try_clone()?;
        for component in key.directory().as_str().split('/') {
            custody = aiperf_core::fsio::artifact_file::open_directory_at(&custody, component)?;
        }
        if let Some(ordinal) = step {
            custody = aiperf_core::fsio::artifact_file::open_directory_at(
                &custody,
                format!("step-{ordinal}"),
            )?;
        }
        aiperf_core::fsio::artifact_file::open_regular_file_at(&custody, "records.jsonl")
    })()
    .map_err(|error| {
        error
            .downcast::<std::io::Error>()
            .unwrap_or_else(std::io::Error::other)
    });
    #[cfg(not(unix))]
    let file = aiperf_core::fsio::artifact_file::open_no_follow(&path);
    let file = match file {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(format!("{}: {error}", path.display())),
    };
    let mut buffered = Vec::new();
    super::trial_worker::for_each_line_file(file, &path, |line| {
        let mut value: Value =
            serde_json::from_slice(line).map_err(|error| format!("{}: {error}", path.display()))?;
        let object = value
            .as_object_mut()
            .ok_or_else(|| format!("{}: a record row is not an object", path.display()))?;
        if let Some(ordinal) = step {
            object.insert("authored_step_ordinal".to_owned(), Value::from(ordinal));
        }
        let agent_path = object
            .get("x_correlation_id")
            .and_then(Value::as_str)
            .map(str::to_owned);
        object.insert(
            "task_id".to_owned(),
            Value::String(key.repetition.task_id.clone()),
        );
        object.insert(
            "repetition_index".to_owned(),
            Value::from(key.repetition.repetition_index),
        );
        object.insert("trial_index".to_owned(), Value::from(key.trial_index));
        object.insert(
            "agent_path".to_owned(),
            agent_path.map_or(Value::Null, Value::String),
        );
        serde_json::to_writer(&mut buffered, &value).map_err(|error| error.to_string())?;
        buffered.push(b'\n');
        if buffered.len() >= 1 << 20 {
            out.write_all(&buffered)
                .map_err(|error| error.to_string())?;
            buffered.clear();
        }
        Ok(())
    })?;
    out.write_all(&buffered)
        .map_err(|error| error.to_string())?;
    Ok(true)
}

/// Appends one trial's `records.jsonl` rows, augmented. A trial that
/// failed before its request plane finished, or whose records write failed
/// (the file is published atomically), has no records file and contributes
/// no rows.
fn append_trial_rows(
    owner: &super::RunDirLock,
    key: &TrialKey,
    steps: Option<&BTreeSet<u32>>,
    out: &mut std::fs::File,
) -> Result<bool, String> {
    match steps {
        Some(steps) => {
            let mut present = false;
            for ordinal in steps {
                present |= append_record_rows(owner, key, Some(*ordinal), out)?;
            }
            Ok(present)
        }
        None => append_record_rows(owner, key, None, out),
    }
}

/// Unlinks only canonical leaves under a no-follow directory handle and persists
/// the removals. Symlink leaves are unlinked, not followed; directories are never
/// recursively removed. Callers hold the run's exclusive plan lock.
pub fn invalidate_artifacts(directory: &Path, names: &[&str]) -> Result<(), String> {
    if names.iter().any(|name| {
        name.contains('/')
            || crate::model::wire::trial::identity::RunRelativePath::new(*name).is_err()
    }) {
        return Err("unsafe canonical artifact name".to_owned());
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    #[cfg(not(unix))]
    {
        match std::fs::symlink_metadata(directory) {
            Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            _ => return Err("artifact parent is not a real directory".to_owned()),
        }
    }
    let parent = match options.open(directory) {
        Ok(parent) => parent,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("opening artifact parent: {error}")),
    };
    let mut failures = Vec::new();
    for name in names {
        #[cfg(unix)]
        let result = {
            use std::os::fd::AsRawFd;
            let name = std::ffi::CString::new(*name).map_err(|error| error.to_string())?;
            // SAFETY: parent owns a live directory descriptor and name is a
            // validated single NUL-terminated segment. No recursive flag is set.
            if unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), 0) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        };
        #[cfg(not(unix))]
        let result = std::fs::remove_file(directory.join(name));
        if let Err(error) = result
            && error.kind() != std::io::ErrorKind::NotFound
        {
            failures.push(format!("{name}: {error}"));
        }
    }
    if let Err(error) = parent.sync_all() {
        failures.push(format!("syncing artifact removals: {error}"));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

#[cfg(test)]
mod cleanup_tests {
    use super::*;

    #[test]
    fn results_name_the_zero_based_repetition_index() {
        let root = tempfile::tempdir().unwrap();
        let key = RepetitionKey {
            endpoint_profile_id: "p".to_owned(),
            task_id: "t".to_owned(),
            repetition_index: 2,
        };
        write_results(root.path(), &[key], &BTreeMap::new(), None).unwrap();
        let bytes = std::fs::read(root.path().join("results.jsonl")).unwrap();
        let row: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(row["repetition_index"], 2);
        assert!(row.get("repetition").is_none());
    }

    #[test]
    fn canonical_cleanup_never_recurses_and_removes_both_leaves() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("report.json"), b"stale").unwrap();
        std::fs::create_dir(dir.path().join("report.md")).unwrap();
        assert!(invalidate_artifacts(dir.path(), &["report.json", "report.md"]).is_err());
        assert!(!dir.path().join("report.json").exists());
        assert!(dir.path().join("report.md").is_dir());
        assert!(invalidate_artifacts(dir.path(), &["../outside"]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn canonical_cleanup_unlinks_leaf_symlinks_but_refuses_parent_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("a.json");
        std::fs::write(&target, b"external canary").unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("a.json")).unwrap();
        invalidate_artifacts(dir.path(), &["a.json"]).unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("metrics")).unwrap();
        assert!(invalidate_artifacts(&dir.path().join("metrics"), &["a.json"]).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"external canary");
    }

    #[cfg(unix)]
    #[test]
    fn authored_step_rows_stay_in_one_attempt_in_original_order() {
        let root = tempfile::tempdir().unwrap();
        let owner = super::super::RunDirLock::acquire(root.path()).unwrap();
        let key: TrialKey = serde_json::from_value(serde_json::json!({
            "repetition": {"endpoint_profile_id":"p", "task_id":"t", "repetition_index":0},
            "trial_index":0,
        }))
        .unwrap();
        let trial = root.path().join(key.directory().as_str());
        for ordinal in [0, 1] {
            let step = trial.join(format!("step-{ordinal}"));
            std::fs::create_dir_all(&step).unwrap();
            std::fs::write(
                step.join("records.jsonl"),
                format!("{{\"x_correlation_id\":\"same\",\"ordinal\":{ordinal}}}\n"),
            )
            .unwrap();
        }
        std::fs::write(trial.join("records.jsonl"), b"foreign-root-row\n").unwrap();
        let output = root.path().join("output.jsonl");
        let mut out = std::fs::File::create(&output).unwrap();
        assert!(append_trial_rows(&owner, &key, Some(&BTreeSet::from([0, 1])), &mut out).unwrap());
        drop(out);
        let rows: Vec<Value> = std::fs::read_to_string(&output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        for (ordinal, row) in rows.iter().enumerate() {
            assert_eq!(row["authored_step_ordinal"], ordinal);
            assert_eq!(row["trial_index"], 0);
            assert_eq!(row["repetition_index"], 0);
            assert!(row.get("repetition").is_none());
            assert_eq!(row["task_id"], "t");
            assert_eq!(row["agent_path"], "same");
        }
        // A terminal-before-freeze session is real membership without any seal.
        let mut journal = Vec::new();
        for ordinal in [0, 1] {
            let step = crate::model::wire::step::identity::StepKey {
                attempt: key.clone(),
                plan_digest: "plan".to_owned(),
                ordinal,
            };
            journal.push(EvalJournalRecord {
                seq: ordinal as u64,
                at_ns: 0,
                event: EvalJournalEvent::StepAgentRecorded {
                    record: step.session_record_path().unwrap(),
                    step,
                },
            });
        }
        journal.push(EvalJournalRecord {
            seq: 2,
            at_ns: 0,
            event: EvalJournalEvent::TrialFinished {
                key: key.clone(),
                classification: TrialClassification::InfrastructureFailed {
                    cause: aiperf_core::model::agent::stop::InfrastructureCause::ContainerLost,
                    trials: 1,
                },
                reward: None,
                record: key.directory(),
                trajectory_sha256: None,
                stop: None,
                frozen_patch: false,
                session_retire_errors: 0,
            },
        });
        std::fs::create_dir(root.path().join("records")).unwrap();
        assemble_records(&owner, &["p".to_owned()], &[journal.clone(), journal]).unwrap();
        let derived: Vec<Value> = std::fs::read_to_string(root.path().join("records/p.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            derived, rows,
            "regrade history adds no duplicate Agent calls"
        );
        let foreign = root.path().join("foreign");
        std::fs::rename(trial.join("step-1"), &foreign).unwrap();
        std::os::unix::fs::symlink(&foreign, trial.join("step-1")).unwrap();
        let mut out = std::fs::File::create(root.path().join("refused.jsonl")).unwrap();
        assert!(append_trial_rows(&owner, &key, Some(&BTreeSet::from([1])), &mut out).is_err());
    }
}

/// Replaces `path` atomically with what `write` produces.
fn replace_file(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> Result<(), String> {
    publish_file(path, true, write, sync_directory).map_err(|error| error.message)
}

/// Creates `path` atomically with what `write` produces; an existing `path`
/// (a file, a directory or a symlink) is refused, never replaced. A failed
/// write leaves no target; a failure in `sync_parent` after publication
/// leaves complete file bytes and reports `is_published: true`. The callback
/// permits a directory-sync fault injection without changing publication.
pub(super) fn create_file_atomically(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    sync_parent: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<(), FilePublicationError> {
    publish_file(path, false, write, sync_parent)
}

/// A failure before publication or after publication's directory sync.
#[derive(Debug)]
pub(super) struct FilePublicationError {
    pub message: String,
    pub is_published: bool,
}

/// Sync the directory entry after publishing an artifact.
pub(super) fn sync_directory(parent: &Path) -> std::io::Result<()> {
    std::fs::File::open(parent).and_then(|directory| directory.sync_all())
}

/// Writes a sibling temporary file (owner-only), fsyncs it, renames (or, to
/// create, hard-links) it onto `path`, then fsyncs the directory. The
/// temporary file is removed on every failure.
fn publish_file(
    path: &Path,
    is_replace: bool,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
    sync_parent: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<(), FilePublicationError> {
    let before_publish = |message| FilePublicationError {
        message,
        is_published: false,
    };
    let parent = path
        .parent()
        .ok_or_else(|| before_publish(format!("{} has no parent", path.display())))?;
    let mut temporary = tempfile::Builder::new()
        .prefix(".aiperf-")
        .tempfile_in(parent)
        .map_err(|error| before_publish(format!("{}: {error}", parent.display())))?;
    write(temporary.as_file_mut())
        .and_then(|()| temporary.as_file().sync_all())
        .map_err(|error| before_publish(format!("{}: {error}", path.display())))?;
    let persisted = if is_replace {
        temporary.persist(path)
    } else {
        temporary.persist_noclobber(path)
    };
    persisted.map_err(|error| before_publish(format!("{}: {}", path.display(), error.error)))?;
    sync_parent(parent).map_err(|error| FilePublicationError {
        message: format!("{}: {error}", parent.display()),
        is_published: true,
    })
}
