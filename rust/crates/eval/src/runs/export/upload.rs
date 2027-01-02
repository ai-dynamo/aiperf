// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Harbor Hub upload sweep: tree loading, the pre-write changed-content
//! comparison, and the oracle's idempotent `upload_job` protocol (pinned
//! harbor-framework/harbor @ `bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0`).
//!
//! Ordering follows a hoisted sweep: eager local parse
//! (`_load_job_from_disk`) → auth preflight
//! (`get_user_id`, `:187`) → read-only probes → full-record and membership
//! comparison → and only then the mutating half in the oracle's relative
//! order (`start_job` insert/adopt, visibility, dimension upserts, per-trial
//! reserve → store → publish, gated finalize). A changed-content refusal
//! therefore leaves zero server-side effects.
//!
//! Deliberate strictness divergences from the oracle (all labeled in the
//! spec): a **missing or malformed local `lock.json` on a remotely-existing
//! trial row refuses** — equality cannot be established without it, where
//! the oracle blind-skips finalized rows;
//! **remote-only and conflicting membership refuse**; and a missing-remote
//! trial against an already-finalized job refuses (unverifiable membership,
//! `:474-489, 871-884`).
//!
//! Coverage is stated exactly: the comparison establishes Hub-visible-record
//! convergence (`content_coverage: "hub-record"`). The pinned schema stores
//! no object content digest, so archive bytes are covered only by the opt-in
//! [`UploadOptions::verify_archives`] member-wise re-download comparison.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;

use crate::model::core::harbor_format::upload::{
    self, HarborJobConfig, HarborTrialLock, read_job_config,
};
use crate::model::core::harbor_format::{
    self, HarborJobResult, HarborTrialResult, MAX_RESULT_BYTES, read_job_result, read_trial_result,
};
use crate::source::hub::transport::HubTransport;
use crate::source::hub::upload::rows::{
    AgentRecord, HarborJobFinalize, HarborJobInsert, HarborJobRecord, HarborTrialArtifactsUpdate,
    HarborTrialInsert, HarborTrialModelInsert, HarborTrialModelRecord, HarborTrialRecord,
    ModelRecord,
};
use crate::source::hub::upload::{self as hub_upload, UploadError};
use crate::source::hub::{HubClient, HubError};
use serde_json::Value;

use crate::runs::export::read_bounded;
use crate::runs::export::upload_archive::{
    self, ArchiveError, ArchiveMember, build_job_archive, build_trial_archive, cleanup_staging,
    job_staging, needs_rebuild, sidecar_for, trial_staging,
};

/// The small-object routing threshold: at or
/// below it the job log uses the multipart endpoint, above it TUS.
const SMALL_UPLOAD_THRESHOLD_BYTES: u64 = hub_upload::tus::SMALL_UPLOAD_THRESHOLD_BYTES;

/// The content-type the oracle sends for `job.log` over TUS; the small
/// endpoint applies the storage3 default.
const LOG_CONTENT_TYPE: &str = "text/plain";
/// The archive content type (the oracle's `upload_resumable_file` default).
const ARCHIVE_CONTENT_TYPE: &str = "application/octet-stream";

/// The byte-level verification's download bound per archive (compressed).
const MAX_VERIFY_DOWNLOAD_BYTES: u64 = upload_archive::MAX_ARCHIVE_MEMBER_BYTES;

/// The remedy every "this is not a Harbor job directory" refusal carries: the
/// export root an operator is most likely to type is an existing directory, so
/// it is classified [`TreeError::MissingJobResult`] rather than
/// [`TreeError::NotAJobDir`] and must carry the same hint.
const JOB_DIR_REMEDY: &str = "`aiperf eval export --format harbor` writes job directories at \
     <run>/exports/harbor/<profile>/; use a per-profile directory, not the export root";

/// One eager tree-load failure; never carries document content.
#[derive(Debug)]
pub enum TreeError {
    /// The path is absent or not a directory. An existing directory without
    /// job artifacts still reports [`Self::MissingJobResult`], including an
    /// eval run root or the export root rather than its per-profile child.
    NotAJobDir(PathBuf),
    /// The root or an artifact could not be inspected; do not claim absence.
    Metadata(PathBuf, std::io::ErrorKind),
    /// The job `result.json` is absent (the path is an existing directory,
    /// which includes the export root rather than its per-profile child).
    MissingJobResult(PathBuf),
    /// The job `config.json` is absent from this directory.
    MissingJobConfig(PathBuf),
    /// The job `result.json` fails the pinned document gate.
    MalformedJobResult(PathBuf),
    /// The job `config.json` fails the pinned document gate.
    MalformedJobConfig(PathBuf),
    /// A trial `result.json` fails the pinned document gate (the trial
    /// directory name — a public identity).
    MalformedTrialResult(String),
    /// An authored document is over the pinned read bound. Carries its path
    /// and the size the file system reported; its bytes were never parsed, so
    /// this is a size refusal and says nothing about the document's validity.
    Oversized(PathBuf, u64),
    /// A read beneath the job dir failed. The message names the artifact and
    /// the step where the reader knows them; the `ArchiveError` conversions
    /// carry only the stage.
    Io(String),
}

impl std::fmt::Display for TreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAJobDir(path) => write!(
                f,
                "'{}' is not a Harbor job directory (it does not exist, or is not a directory); \
                 {JOB_DIR_REMEDY}",
                path.display()
            ),
            Self::Metadata(path, kind) => write!(
                f,
                "cannot inspect Harbor job path '{}': {kind}",
                path.display()
            ),
            Self::MissingJobResult(path) => write!(
                f,
                "'{}' does not contain result.json; {JOB_DIR_REMEDY}",
                path.display()
            ),
            Self::MissingJobConfig(path) => write!(
                f,
                "'{}' does not contain config.json; a complete Harbor job directory holds \
                 result.json and config.json (`aiperf eval export --format harbor` writes both \
                 at <run>/exports/harbor/<profile>/)",
                path.display()
            ),
            Self::MalformedJobResult(path) => write!(
                f,
                "invalid pinned Harbor job result document: '{}'",
                path.display()
            ),
            Self::MalformedJobConfig(path) => write!(
                f,
                "invalid pinned Harbor job config document: '{}'",
                path.display()
            ),
            Self::MalformedTrialResult(name) => {
                write!(f, "invalid pinned Harbor trial result document in '{name}'")
            }
            Self::Oversized(path, size) => write!(
                f,
                "'{}' is {size} bytes, over the {MAX_RESULT_BYTES}-byte read bound for a pinned \
                 Harbor document; it was refused unread, so it is not invalid",
                path.display()
            ),
            Self::Io(detail) => f.write_str(detail),
        }
    }
}

/// The changed-content refusal kinds (idempotent resume):
/// every verdict is reached before any mutating call. Names are trial names
/// — known-public identities, the export's private-identity refusal having
/// already passed at export time.
#[derive(Debug)]
pub enum ChangedContent {
    /// The existing job row's `job_name`/`config`/`n_planned_trials`
    /// differs from the local tree's.
    JobRecord,
    /// An existing remote trial row (finalized or reservation) differs from
    /// the local tree's would-write record.
    TrialRecords(Vec<String>),
    /// A remote trial row has no local counterpart.
    RemoteOnlyTrials(Vec<String>),
    /// A local trial has no remote row but the job is already finalized —
    /// its membership in the finalized archive is unverifiable.
    MissingRemoteOnFinalizedJob(Vec<String>),
    /// A remotely-existing trial row has no readable local `lock.json`
    /// (missing or malformed), so equality cannot be established.
    LockUnavailable(Vec<String>),
    /// `--verify-archives` found member divergence (or an unverifiable
    /// object) for the named trials (or the job archive).
    ArchiveDivergence(Vec<String>),
}

impl std::fmt::Display for ChangedContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::JobRecord => f.write_str("the remote job record differs from the local tree"),
            Self::TrialRecords(names) => write!(
                f,
                "remote trial records differ from the local tree: {}",
                names.join(", ")
            ),
            Self::RemoteOnlyTrials(names) => write!(
                f,
                "remote trial rows have no local counterpart: {}",
                names.join(", ")
            ),
            Self::MissingRemoteOnFinalizedJob(names) => write!(
                f,
                "local trials are absent remotely but the job is already finalized: {}",
                names.join(", ")
            ),
            Self::LockUnavailable(names) => write!(
                f,
                "remotely-existing trials lack a readable local lock.json: {}",
                names.join(", ")
            ),
            Self::ArchiveDivergence(names) => {
                write!(f, "archive content diverges for: {}", names.join(", "))
            }
        }
    }
}

/// One upload sweep failure.
#[derive(Debug)]
pub enum EvalUploadError {
    /// The eager local parse failed (before any network I/O).
    Tree(TreeError),
    /// A Hub call failed (auth, transport, protocol).
    Hub(UploadError),
    /// The changed-content comparison refused the upload before any write.
    ChangedContent(ChangedContent),
}

impl std::fmt::Display for EvalUploadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tree(error) => write!(f, "{error}"),
            Self::Hub(error) => write!(f, "{error}"),
            Self::ChangedContent(kind) => write!(
                f,
                "upload refused: {kind}. The Hub never overwrites changed content; \
                 upload a new run's tree instead"
            ),
        }
    }
}

impl std::error::Error for EvalUploadError {}
impl std::error::Error for TreeError {}
impl std::error::Error for ChangedContent {}

impl From<TreeError> for EvalUploadError {
    fn from(error: TreeError) -> Self {
        Self::Tree(error)
    }
}

impl From<UploadError> for EvalUploadError {
    fn from(error: UploadError) -> Self {
        Self::Hub(error)
    }
}

impl From<ChangedContent> for EvalUploadError {
    fn from(kind: ChangedContent) -> Self {
        Self::ChangedContent(kind)
    }
}

impl From<HubError> for EvalUploadError {
    fn from(error: HubError) -> Self {
        Self::Hub(error.into())
    }
}

impl From<ArchiveError> for EvalUploadError {
    fn from(error: ArchiveError) -> Self {
        match error {
            // A lock deleted between the per-trial pass and the job archive
            // build hard-fails the finalize, exactly as the oracle's
            // `_add_job_archive_entries` raise does.
            ArchiveError::MissingLock => Self::Tree(TreeError::Io(
                "a trial lock disappeared while the job archive was built".to_owned(),
            )),
            ArchiveError::Io(stage) => {
                Self::Tree(TreeError::Io(format!("job tree {stage} failed")))
            }
        }
    }
}

/// The job visibility tri-state: absent
/// keeps the server value on re-upload and defaults new rows to `private`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Visibility {
    /// Public job row.
    Public,
    /// Private job row (the default for new rows).
    Private,
}

impl Visibility {
    fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Private => "private",
        }
    }
}

/// The upload's knobs. `finished_at_fallback` is the caller-supplied
/// "now" used only when the job result records no `finished_at` (the
/// oracle's `datetime.now()` fallback).
#[derive(Debug, Clone)]
pub struct UploadOptions {
    /// Requested visibility; `None` keeps the server value.
    pub visibility: Option<Visibility>,
    /// Requested owner org name/display_name.
    pub org: Option<String>,
    /// Per-trial upload concurrency (the oracle's semaphore, default 10).
    pub concurrency: usize,
    /// Opt-in byte-level verification of remotely-finalized archives
    /// (cost: full job byte-volume per re-upload).
    pub verify_archives: bool,
    /// RFC 3339 "now" for the finalize write when the job result has no
    /// `finished_at`.
    pub finished_at_fallback: String,
}

/// One per-trial outcome (the oracle's `TrialUploadResult`).
#[derive(Debug)]
pub struct HarborTrialUploadOutcome {
    /// Trial name.
    pub trial_name: String,
    /// Task name.
    pub task_name: String,
    /// The primary reward for display.
    pub reward: Option<f64>,
    /// What happened.
    pub status: HarborTrialUploadStatus,
}

/// The per-trial result class.
#[derive(Debug)]
pub enum HarborTrialUploadStatus {
    /// The trial row was finalized this run.
    Uploaded {
        /// The uploaded archive's byte size.
        bytes: u64,
    },
    /// The remote row was already finalized; nothing was written.
    Skipped,
    /// The trial failed; the sweep continues (oracle per-trial error
    /// isolation). `suppresses_finalize` is the missing-required-lock class.
    Failed {
        /// The content-free failure message.
        message: String,
        /// Whether this failure suppresses job finalization.
        suppresses_finalize: bool,
    },
}

/// The sweep's outcome (the oracle's `JobUploadResult`).
#[derive(Debug)]
pub struct UploadOutcome {
    /// Job UUID.
    pub job_id: String,
    /// Job name.
    pub job_name: String,
    /// The effective visibility after any tri-state resolution.
    pub visibility: String,
    /// The owner org's display label (name, else display_name, else id);
    /// `None` on a Hub that predates org ownership.
    pub owner_org: Option<String>,
    /// Whether the job row already existed.
    pub already_existed: bool,
    /// Per-trial outcomes in tree order.
    pub trials: Vec<HarborTrialUploadOutcome>,
    /// Whether this run wrote the job finalize fields.
    pub finalized: bool,
}

impl UploadOutcome {
    /// Trials finalized by this run.
    pub fn uploaded(&self) -> usize {
        self.trials
            .iter()
            .filter(|trial| matches!(trial.status, HarborTrialUploadStatus::Uploaded { .. }))
            .count()
    }

    /// Trials already finalized remotely.
    pub fn skipped(&self) -> usize {
        self.trials
            .iter()
            .filter(|trial| matches!(trial.status, HarborTrialUploadStatus::Skipped))
            .count()
    }

    /// Trials that failed this run.
    pub fn failed(&self) -> usize {
        self.trials
            .iter()
            .filter(|trial| matches!(trial.status, HarborTrialUploadStatus::Failed { .. }))
            .count()
    }
}

/// One loaded trial: its parsed `result.json` and its directory.
struct LoadedTrial {
    dir_name: String,
    dir: PathBuf,
    result: HarborTrialResult,
}

/// The eagerly loaded job tree (`_load_job_from_disk`).
struct JobTree {
    result: HarborJobResult,
    config: HarborJobConfig,
    trials: Vec<LoadedTrial>,
}

/// Reads one authored Harbor document under the pinned byte bound.
///
/// A document over the bound is refused before its bytes are parsed, so it is
/// reported as a size refusal naming the bound and the size the file system
/// reported — never as an invalid document, which could only be established by
/// reading it. The size is sampled without following a symlink, so a symlinked
/// artifact is left to the no-follow reader's own refusal.
fn read_pinned_document(path: &Path) -> Result<Vec<u8>, TreeError> {
    let size = fs::symlink_metadata(path)
        .map_err(|error| TreeError::Metadata(path.to_path_buf(), error.kind()))?
        .len();
    if size > MAX_RESULT_BYTES as u64 {
        return Err(TreeError::Oversized(path.to_path_buf(), size));
    }
    read_bounded(
        path,
        MAX_RESULT_BYTES as u64 + 1,
        // Only a document that grew past the bound between the size sample and
        // the read reaches this arm, so it names the bound, not a stale size.
        TreeError::Io(format!(
            "'{}' grew past the {MAX_RESULT_BYTES}-byte read bound while it was read",
            path.display()
        )),
        |kind| TreeError::Io(format!("reading '{}' failed: {kind}", path.display())),
    )
}

/// Loads the job dir's `result.json` + `config.json` + every trial's
/// `result.json` before any network I/O: a malformed trial result fails the
/// whole upload pre-network. Trial dirs are children with a `result.json`,
/// in the oracle's sorted order.
fn load_job_tree(job_dir: &Path) -> Result<JobTree, TreeError> {
    // Classify the root before looking for artifacts inside it: a path that is
    // not a directory cannot be "missing result.json", and reporting it that
    // way hides both the real cause and the command that produces a job dir.
    // `metadata` follows a symlink exactly as the `result.json` probe below
    // always has, so this changes the diagnostic only, never what is accepted.
    match fs::metadata(job_dir) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Err(TreeError::NotAJobDir(job_dir.to_path_buf())),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(TreeError::NotAJobDir(job_dir.to_path_buf()));
        }
        Err(error) => return Err(TreeError::Metadata(job_dir.to_path_buf(), error.kind())),
    }
    let result_path = job_dir.join("result.json");
    match fs::metadata(&result_path) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(TreeError::MissingJobResult(job_dir.to_path_buf()));
        }
        Err(error) => return Err(TreeError::Metadata(result_path, error.kind())),
    }
    let config_path = job_dir.join("config.json");
    match fs::metadata(&config_path) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(TreeError::MissingJobConfig(job_dir.to_path_buf()));
        }
        Err(error) => return Err(TreeError::Metadata(config_path, error.kind())),
    }
    let bytes = read_pinned_document(&result_path)?;
    let result =
        read_job_result(&bytes[..]).map_err(|_| TreeError::MalformedJobResult(result_path))?;
    let bytes = read_pinned_document(&config_path)?;
    let config =
        read_job_config(&bytes[..]).map_err(|_| TreeError::MalformedJobConfig(config_path))?;
    let mut children: Vec<(String, PathBuf)> = fs::read_dir(job_dir)
        .map_err(|_| TreeError::Io(format!("listing '{}' failed", job_dir.display())))?
        .map(|entry| {
            entry.map_err(|_| {
                TreeError::Io(format!("listing entry in '{}' failed", job_dir.display()))
            })
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|entry| {
            (
                entry.file_name().to_string_lossy().into_owned(),
                entry.path(),
            )
        })
        .filter(|(_, path)| path.is_dir() && path.join("result.json").exists())
        .collect();
    children.sort_unstable();
    let mut trials = Vec::new();
    for (dir_name, dir) in children {
        let trial_result = dir.join("result.json");
        let bytes = read_pinned_document(&trial_result)?;
        let result = read_trial_result(&bytes[..])
            .map_err(|_| TreeError::MalformedTrialResult(dir_name.clone()))?;
        trials.push(LoadedTrial {
            dir_name,
            dir,
            result,
        });
    }
    Ok(JobTree {
        result,
        config,
        trials,
    })
}

/// The per-trial lock read classes (`_read_trial_lock_for_upload`): a
/// **missing** lock suppresses job finalization;
/// a **malformed** one does not.
enum LockRead {
    /// The pinned lock document.
    Lock(Box<HarborTrialLock>),
    /// The file is absent (the finalize-suppression class).
    Missing,
    /// Present but fails the pinned gate.
    Malformed,
    /// A read failure.
    Io,
}

/// Reads one trial's `lock.json`, keeping the missing/malformed classes
/// distinct (structurally, not by message matching).
fn read_trial_lock(trial_dir: &Path) -> LockRead {
    let path = trial_dir.join("lock.json");
    match fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return LockRead::Missing,
        Err(_) => return LockRead::Io,
    }
    let bytes = match read_bounded(&path, MAX_RESULT_BYTES as u64 + 1, (), |_| ()) {
        Ok(bytes) => bytes,
        Err(()) => return LockRead::Io,
    };
    match upload::read_trial_lock(&bytes[..]) {
        Ok(lock) => LockRead::Lock(Box::new(lock)),
        Err(harbor_format::HarborFormatError::Io) => LockRead::Io,
        Err(_) => LockRead::Malformed,
    }
}

/// The primary reward for display (`_extract_primary_reward`): the `reward`
/// entry, else the single entry.
fn primary_reward(result: &HarborTrialResult) -> Option<f64> {
    let rewards = result
        .verifier_result
        .as_ref()
        .and_then(|verifier| verifier.rewards.as_ref())?;
    if let Some(reward) = rewards.get("reward") {
        return Some(reward.get());
    }
    if rewards.len() == 1 {
        return rewards.values().next().map(|reward| reward.get());
    }
    None
}

/// One trial's plan: everything the comparison and the row builders derive
/// from the local tree, with the lock attached when read.
struct PlannedTrial {
    result: HarborTrialResult,
    /// The trial `config` column (exclude_defaults dump).
    config_column: Value,
    /// The trial's parsed lock and its exclude_none column, once read.
    lock: Option<Box<HarborTrialLock>>,
    lock_column: Option<Value>,
}

impl PlannedTrial {
    fn new(result: HarborTrialResult) -> Result<PlannedTrial, TreeError> {
        let config_column =
            upload::HarborStoredTrialConfig::from(&result.config).dump_exclude_defaults();
        Ok(PlannedTrial {
            result,
            config_column,
            lock: None,
            lock_column: None,
        })
    }

    /// Attaches the parsed lock and derives the lock column and content
    /// hash. Infallible in practice: the dump only serializes validated
    /// strings and finite numbers.
    fn attach_lock(&mut self, lock: Box<HarborTrialLock>) -> Result<(), HubError> {
        self.lock_column = Some(
            lock.dump_exclude_none()
                .map_err(|_| HubError::Protocol("lock column serialization"))?,
        );
        self.lock = Some(lock);
        Ok(())
    }

    /// The rewards column.
    fn rewards_column(&self) -> Option<Value> {
        self.result
            .verifier_result
            .as_ref()
            .and_then(|verifier| verifier.rewards.as_ref())
            .map(|rewards| serde_json::to_value(rewards).unwrap_or(Value::Null))
    }

    /// The exception type column.
    fn exception_type_column(&self) -> Option<String> {
        self.result
            .exception_info
            .as_ref()
            .map(|info| info.exception_type.clone())
    }

    /// The eight timing columns in `insert_trial` order.
    fn timing_columns(&self) -> [Option<String>; 8] {
        let timing = |block: &Option<harbor_format::TimingInfo>| {
            (
                block.as_ref().and_then(|info| info.started_at.clone()),
                block.as_ref().and_then(|info| info.finished_at.clone()),
            )
        };
        let (a, b) = timing(&self.result.environment_setup);
        let (c, d) = timing(&self.result.agent_setup);
        let (e, f) = timing(&self.result.agent_execution);
        let (g, h) = timing(&self.result.verifier);
        [a, b, c, d, e, f, g, h]
    }
}

/// The per-trial upload plan after the comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Disposition {
    /// The remote row is finalized and equal; skip it.
    SkipFinalized,
    /// The remote row is an equal reservation (NULL `archive_path`); resume.
    ResumeReservation,
    /// No remote row; upload fresh.
    New,
}

/// Whether two RFC 3339 timestamps denote the same instant. Postgres
/// `timestamptz` normalizes representation (`Z` → `+00:00`, fractional
/// digits), so the comparison parses; unparseable values fall back to
/// string equality (fail closed).
fn timestamps_equal(local: Option<&str>, remote: Option<&str>) -> bool {
    match (local, remote) {
        (None, None) => true,
        (Some(local), Some(remote)) => {
            match (
                chrono::DateTime::parse_from_rfc3339(local),
                chrono::DateTime::parse_from_rfc3339(remote),
            ) {
                (Ok(local), Ok(remote)) => local == remote,
                _ => local == remote,
            }
        }
        _ => false,
    }
}

/// The full-record comparison of one existing remote trial row against the
/// local tree's would-write record (the hoisted comparison:
/// `trial_name`, `task_name`, `task_content_hash`, `lock`, `config`,
/// `rewards`, `exception_type`, the timing columns, plus the `trial_model`
/// row). The dimension *identities* are compared too — `agent_id`/`model_id`
/// themselves are server-assigned, but the `(name, version)` /
/// `(name, provider)` behind them are Hub-evidenceable, so an identity-only
/// change (a new agent version or model under a stable trial id) is a
/// changed-content refusal, never a silent skip. An unresolvable dimension
/// (RLS-hidden or missing row) fails closed.
fn trial_record_matches(
    planned: &PlannedTrial,
    remote: &HarborTrialRecord,
    remote_models: &[HarborTrialModelRecord],
    remote_agent: Option<&AgentRecord>,
    remote_model: Option<&ModelRecord>,
) -> bool {
    let result = &planned.result;
    if remote.trial_name != result.trial_name || remote.task_name != result.task_name {
        return false;
    }
    let (Some(lock), Some(lock_column)) = (&planned.lock, &planned.lock_column) else {
        return false;
    };
    if remote.task_content_hash != lock.task_content_hash() {
        return false;
    }
    // The stored lock column canonicalizes through the same read-back and
    // exclude_none dump as the local side.
    let remote_lock = remote
        .lock
        .clone()
        .and_then(|value| upload::trial_lock_from_value(value).ok())
        .and_then(|lock| lock.dump_exclude_none().ok());
    if remote_lock.as_ref() != Some(lock_column) {
        return false;
    }
    match upload::trial_config_from_value(remote.config.clone()) {
        Ok(config) if config.dump_exclude_defaults() == planned.config_column => {}
        _ => return false,
    }
    // Canonicalize both sides through the tree's reward DTO: Harbor preserves
    // integer rewards, while FiniteF64 serializes the same numbers as floats.
    let remote_rewards = match remote
        .rewards
        .clone()
        .map(serde_json::from_value::<BTreeMap<String, harbor_format::FiniteF64>>)
        .transpose()
    {
        Ok(rewards) => rewards,
        Err(_) => return false,
    };
    let local_rewards = result
        .verifier_result
        .as_ref()
        .and_then(|verifier| verifier.rewards.as_ref());
    if remote_rewards.as_ref() != local_rewards {
        return false;
    }
    if remote.exception_type != planned.exception_type_column() {
        return false;
    }
    if !timestamps_equal(result.started_at.as_deref(), remote.started_at.as_deref()) {
        return false;
    }
    if !timestamps_equal(result.finished_at.as_deref(), remote.finished_at.as_deref()) {
        return false;
    }
    let local_timing = planned.timing_columns();
    let remote_timing = [
        remote.environment_setup_started_at.as_deref(),
        remote.environment_setup_finished_at.as_deref(),
        remote.agent_setup_started_at.as_deref(),
        remote.agent_setup_finished_at.as_deref(),
        remote.agent_execution_started_at.as_deref(),
        remote.agent_execution_finished_at.as_deref(),
        remote.verifier_started_at.as_deref(),
        remote.verifier_finished_at.as_deref(),
    ];
    for (local, remote) in local_timing.iter().zip(remote_timing.iter()) {
        if !timestamps_equal(local.as_deref(), *remote) {
            return false;
        }
    }
    let info = &result.agent_info;
    match (remote.agent_id.as_deref(), remote_agent) {
        (Some(_), Some(agent)) if agent.name == info.name && agent.version == info.version => {}
        _ => return false,
    }
    trial_model_matches(
        planned,
        remote.archive_path.is_some(),
        remote_models,
        remote_model,
    )
}

/// The `trial_model` comparison. When the
/// local trial links a model, exactly one remote row must exist, its model
/// row must carry the same `(name, provider)` identity (an omitted provider
/// is the DB default `'unknown'` on both sides), and its token/cost columns
/// must equal the local record; otherwise no row may exist. A *missing*
/// link on an unfinished reservation (`archive_path` NULL) is the
/// interruption's own signature — reserve crashed between the row and link
/// writes — and stays resume-safe, since the sweep re-writes the link; a
/// missing link on a finalized row is a genuine change.
fn trial_model_matches(
    planned: &PlannedTrial,
    finalized: bool,
    remote_models: &[HarborTrialModelRecord],
    remote_model: Option<&ModelRecord>,
) -> bool {
    let Some(local_model) = planned.result.agent_info.model_info.as_ref() else {
        return remote_models.is_empty();
    };
    if remote_models.is_empty() {
        return !finalized;
    }
    let [remote] = remote_models else {
        return false;
    };
    let Some(model) = remote_model else {
        return false;
    };
    if model.name != local_model.name
        || model.provider.as_deref().unwrap_or("unknown")
            != local_model.provider.as_deref().unwrap_or("unknown")
    {
        return false;
    }
    let agent_result = planned.result.agent_result.as_ref();
    let local_input = agent_result.and_then(|result| result.n_input_tokens);
    let local_cache = agent_result.and_then(|result| result.n_cache_tokens);
    let local_output = agent_result.and_then(|result| result.n_output_tokens);
    let local_cost = agent_result
        .and_then(|result| result.cost_usd)
        .map(|cost| cost.get());
    remote.n_input_tokens == local_input
        && remote.n_cache_tokens == local_cache
        && remote.n_output_tokens == local_output
        && remote.cost_usd == local_cost
}

/// The whole-job comparison (`job_name`, `config`, `started_at`,
/// `n_planned_trials`).
fn job_record_matches(tree: &JobTree, remote: &HarborJobRecord) -> bool {
    if remote.job_name != tree.config.job_name {
        return false;
    }
    let local_config = tree.config.dump_exclude_defaults();
    match upload::job_config_from_value(remote.config.clone()) {
        Ok(config) if config.dump_exclude_defaults() == local_config => {}
        _ => return false,
    }
    remote.n_planned_trials == Some(tree.result.n_total_trials)
}

/// The member-wise comparison behind `--verify-archives`: directory entries
/// are writer-dependent metadata and ignored; files compare by bytes,
/// symlinks by target, everything else by kind. Returns the divergent member
/// names (sorted).
fn divergent_members(
    remote: &BTreeMap<String, ArchiveMember>,
    local: &BTreeMap<String, ArchiveMember>,
) -> Vec<String> {
    let significant =
        |member: Option<&ArchiveMember>| !matches!(member, None | Some(ArchiveMember::Directory));
    let names: std::collections::BTreeSet<&String> = remote.keys().chain(local.keys()).collect();
    let mut divergent = Vec::new();
    for name in names {
        let remote_member = remote.get(name);
        let local_member = local.get(name);
        match (remote_member, local_member) {
            (Some(remote), Some(local)) if remote == local => {}
            (remote, local) if !significant(remote) && !significant(local) => {}
            _ => divergent.push(name.clone()),
        }
    }
    divergent
}

/// The read-only probe results the comparison consumes (the hoisted
/// read-only phase), gathered ahead of every write.
struct RemoteSnapshot {
    /// The job row when visible (RLS-hidden ≡ absent).
    job: Option<HarborJobRecord>,
    /// The job's owner org when determinable.
    owner: Option<hub_upload::rows::OwnerOrg>,
    /// The full-record trial rows for the job.
    trials: Vec<HarborTrialRecord>,
    /// `trial_model` links per trial.
    models: BTreeMap<String, Vec<HarborTrialModelRecord>>,
    /// The resolved agent identity per trial (when the row links one).
    agents: BTreeMap<String, Option<AgentRecord>>,
    /// The resolved model identity per trial (when exactly one link exists).
    model_dims: BTreeMap<String, Option<ModelRecord>>,
}

/// The pre-write comparison and disposition planning (the hoisted
/// read-only phase). Fills each planned trial's lock for remotely-existing
/// rows — the labeled divergence: a remotely-existing row without a readable
/// local lock refuses rather than blind-skips. Returns one disposition per
/// local trial.
fn plan_trial_writes<T: HubTransport>(
    client: &HubClient<T>,
    tree: &JobTree,
    planned: &mut [PlannedTrial],
    snapshot: &RemoteSnapshot,
    options: &UploadOptions,
) -> Result<Vec<Disposition>, EvalUploadError> {
    let remote_job = snapshot.job.as_ref();
    let remote_trials = snapshot.trials.as_slice();
    let remote_models = &snapshot.models;
    let remote_agents = &snapshot.agents;
    let remote_model_dims = &snapshot.model_dims;
    let job_finalized = remote_job
        .and_then(|record| record.archive_path.as_ref())
        .is_some();
    let remote_by_id: BTreeMap<&str, &HarborTrialRecord> = remote_trials
        .iter()
        .map(|record| (record.id.as_str(), record))
        .collect();
    let local_ids: std::collections::BTreeSet<&str> = planned
        .iter()
        .map(|trial| trial.result.id.as_str())
        .collect();
    // Membership classes are checked before the record comparisons: they
    // carry the more actionable diagnosis (a wrong-generation tree), and
    // every verdict is equally pre-write.
    let remote_only: Vec<String> = remote_trials
        .iter()
        .filter(|record| !local_ids.contains(record.id.as_str()))
        .map(|record| record.trial_name.clone())
        .collect();
    if !remote_only.is_empty() {
        return Err(ChangedContent::RemoteOnlyTrials(remote_only).into());
    }

    let mut dispositions = Vec::with_capacity(planned.len());
    let mut lock_unavailable = Vec::new();
    let mut changed = Vec::new();
    let mut missing_remote_finalized = Vec::new();
    let mut archive_divergence = Vec::new();
    for (trial, plan) in tree.trials.iter().zip(planned.iter_mut()) {
        let Some(remote) = remote_by_id.get(plan.result.id.as_str()) else {
            if job_finalized {
                missing_remote_finalized.push(trial.dir_name.clone());
            }
            dispositions.push(Disposition::New);
            continue;
        };
        // The comparison needs the local lock; the oracle reads it lazily at
        // the upload attempt, but a remotely-existing row must be comparable
        // before any write (labeled divergence).
        match read_trial_lock(&trial.dir) {
            LockRead::Lock(lock) => plan.attach_lock(lock)?,
            LockRead::Missing | LockRead::Malformed | LockRead::Io => {
                lock_unavailable.push(trial.dir_name.clone());
                dispositions.push(Disposition::ResumeReservation);
                continue;
            }
        }
        if !trial_record_matches(
            plan,
            remote,
            remote_models
                .get(plan.result.id.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[]),
            remote_agents
                .get(plan.result.id.as_str())
                .map(Option::as_ref)
                .unwrap_or(None),
            remote_model_dims
                .get(plan.result.id.as_str())
                .map(Option::as_ref)
                .unwrap_or(None),
        ) {
            changed.push(trial.dir_name.clone());
            dispositions.push(Disposition::ResumeReservation);
            continue;
        }
        if remote.archive_path.is_some() {
            if options.verify_archives {
                verify_trial_archive(client, trial, remote, &mut archive_divergence)?;
            }
            dispositions.push(Disposition::SkipFinalized);
        } else {
            dispositions.push(Disposition::ResumeReservation);
        }
    }
    if !lock_unavailable.is_empty() {
        return Err(ChangedContent::LockUnavailable(lock_unavailable).into());
    }
    if !changed.is_empty() {
        return Err(ChangedContent::TrialRecords(changed).into());
    }
    if !missing_remote_finalized.is_empty() {
        return Err(ChangedContent::MissingRemoteOnFinalizedJob(missing_remote_finalized).into());
    }
    if let Some(remote_job) = remote_job
        && !job_record_matches(tree, remote_job)
    {
        return Err(ChangedContent::JobRecord.into());
    }
    if !archive_divergence.is_empty() {
        return Err(ChangedContent::ArchiveDivergence(archive_divergence).into());
    }
    Ok(dispositions)
}

/// Downloads and member-compares one remotely-finalized trial archive
/// against the local tree (`--verify-archives`). Unverifiable objects fail
/// closed into the divergence set.
fn verify_trial_archive<T: HubTransport>(
    client: &HubClient<T>,
    trial: &LoadedTrial,
    remote: &HarborTrialRecord,
    archive_divergence: &mut Vec<String>,
) -> Result<(), EvalUploadError> {
    let Some(remote_path) = remote.archive_path.as_ref() else {
        return Ok(());
    };
    let bytes = hub_upload::tus::download_object(client, remote_path, MAX_VERIFY_DOWNLOAD_BYTES)?;
    let remote_members = upload_archive::archive_members(&bytes)
        .map_err(|_| TreeError::Io("the remote trial archive could not be decoded".to_owned()))?;
    let local_members = upload_archive::trial_dir_members(&trial.dir, Path::new(""))
        .map_err(|_| TreeError::Io(format!("walking '{}' failed", trial.dir.display())))?;
    if !divergent_members(&remote_members, &local_members).is_empty() {
        archive_divergence.push(trial.dir_name.clone());
    }
    Ok(())
}

/// Verifies the finalized job archive's membership (`--verify-archives`).
fn verify_job_archive<T: HubTransport>(
    client: &HubClient<T>,
    job_dir: &Path,
    remote_job: &HarborJobRecord,
    archive_divergence: &mut Vec<String>,
) -> Result<(), EvalUploadError> {
    let Some(remote_path) = remote_job.archive_path.as_ref() else {
        return Ok(());
    };
    let bytes = hub_upload::tus::download_object(client, remote_path, MAX_VERIFY_DOWNLOAD_BYTES)?;
    let remote_members = upload_archive::archive_members(&bytes)
        .map_err(|_| TreeError::Io("the remote job archive could not be decoded".to_owned()))?;
    let local_members = upload_archive::job_dir_members(job_dir)
        .map_err(|_| TreeError::Io(format!("walking '{}' failed", job_dir.display())))?;
    if !divergent_members(&remote_members, &local_members).is_empty() {
        let label = job_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "job".to_owned());
        archive_divergence.push(label);
    }
    Ok(())
}

/// The owner org's display label (the oracle's `name or display_name or id`).
fn owner_label(id: &str, name: Option<&str>, display_name: Option<&str>) -> String {
    name.or(display_name).unwrap_or(id).to_owned()
}

/// `start_job`'s mutating half: insert with NULL
/// artifact paths when absent, else adopt — guarding the explicit-org
/// ownership conflict and applying the visibility tri-state. The probes ran
/// in the comparison phase; this consumes their results.
fn start_job<T: HubTransport>(
    client: &HubClient<T>,
    tree: &JobTree,
    remote_job: Option<&HarborJobRecord>,
    owner_org: Option<&hub_upload::rows::OwnerOrg>,
    options: &UploadOptions,
) -> Result<(String, bool, Option<String>), EvalUploadError> {
    match remote_job {
        None => {
            let owner = client.resolve_owner_org(options.org.as_deref())?;
            let (org_id, label) = match &owner {
                Some(org) => (
                    Some(org.id.clone()),
                    Some(owner_label(
                        &org.id,
                        org.name.as_deref(),
                        org.display_name.as_deref(),
                    )),
                ),
                None => (None, None),
            };
            let visibility = options
                .visibility
                .map_or("private", Visibility::as_str)
                .to_owned();
            client.insert_job(&HarborJobInsert {
                id: tree.result.id.clone(),
                job_name: tree.config.job_name.clone(),
                started_at: tree.result.started_at.clone(),
                config: tree.config.dump_exclude_defaults(),
                visibility: visibility.clone(),
                org_id,
                archive_path: None,
                finished_at: None,
                log_path: None,
                n_planned_trials: Some(tree.result.n_total_trials),
            })?;
            Ok((visibility, false, label))
        }
        Some(record) => {
            if let Some(requested) = options.org.as_deref() {
                let requested_org = client.resolve_owner_org(Some(requested))?;
                if let (Some(requested_org), Some(existing_org)) = (&requested_org, owner_org)
                    && requested_org.id != existing_org.id
                {
                    let label = owner_label(
                        &existing_org.id,
                        existing_org.name.as_deref(),
                        existing_org.display_name.as_deref(),
                    );
                    return Err(UploadError::OwnerOrg(format!(
                        "Job {} is already owned by '{label}'; ownership can't be changed \
                         on re-upload (use transfer or copy).",
                        tree.result.id
                    ))
                    .into());
                }
            }
            let mut visibility = record.visibility.clone();
            if let Some(requested) = options.visibility
                && requested.as_str() != record.visibility
            {
                client.update_job_visibility(&tree.result.id, requested.as_str())?;
                visibility = requested.as_str().to_owned();
            }
            let label = owner_org
                .map(|org| owner_label(&org.id, org.name.as_deref(), org.display_name.as_deref()));
            Ok((visibility, true, label))
        }
    }
}

/// The upserted dimension identities (`_upsert_dimensions`):
/// per-identity caches keyed exactly as the
/// oracle's.
#[derive(Default)]
struct Dimensions {
    agents: BTreeMap<(String, String), String>,
    models: BTreeMap<(String, Option<String>), String>,
}

/// Eagerly upserts every agent/model the tree references (the batch path's
/// pre-pass).
fn upsert_dimensions<T: HubTransport>(
    client: &HubClient<T>,
    tree: &JobTree,
) -> Result<Dimensions, EvalUploadError> {
    let mut dimensions = Dimensions::default();
    for trial in &tree.trials {
        let info = &trial.result.agent_info;
        let agent_key = (info.name.clone(), info.version.clone());
        if let std::collections::btree_map::Entry::Vacant(entry) =
            dimensions.agents.entry(agent_key)
        {
            let id = client.upsert_agent(&entry.key().0, &entry.key().1)?;
            entry.insert(id);
        }
        if let Some(model) = &info.model_info {
            let model_key = (model.name.clone(), model.provider.clone());
            if let std::collections::btree_map::Entry::Vacant(entry) =
                dimensions.models.entry(model_key)
            {
                let id = client.upsert_model(&entry.key().0, entry.key().1.as_deref())?;
                entry.insert(id);
            }
        }
    }
    Ok(dimensions)
}

/// The `insert_trial` reservation row: NULL artifact
/// paths, the full local record.
fn build_trial_insert(
    planned: &PlannedTrial,
    job_id: &str,
    agent_id: &str,
) -> Result<HarborTrialInsert, HubError> {
    let result = &planned.result;
    let lock = planned
        .lock
        .as_ref()
        .ok_or(HubError::Protocol("trial lock state"))?;
    let lock_column = planned
        .lock_column
        .clone()
        .ok_or(HubError::Protocol("trial lock column state"))?;
    let [
        environment_setup_started_at,
        environment_setup_finished_at,
        agent_setup_started_at,
        agent_setup_finished_at,
        agent_execution_started_at,
        agent_execution_finished_at,
        verifier_started_at,
        verifier_finished_at,
    ] = planned.timing_columns();
    Ok(HarborTrialInsert {
        id: result.id.clone(),
        trial_name: result.trial_name.clone(),
        task_name: result.task_name.clone(),
        task_content_hash: lock.task_content_hash().to_owned(),
        lock: lock_column,
        job_id: job_id.to_owned(),
        agent_id: agent_id.to_owned(),
        config: planned.config_column.clone(),
        started_at: result.started_at.clone(),
        finished_at: result.finished_at.clone(),
        rewards: planned.rewards_column(),
        exception_type: planned.exception_type_column(),
        environment_setup_started_at,
        environment_setup_finished_at,
        agent_setup_started_at,
        agent_setup_finished_at,
        agent_execution_started_at,
        agent_execution_finished_at,
        verifier_started_at,
        verifier_finished_at,
    })
}

/// The `insert_trial_model` row.
fn build_trial_model_insert(planned: &PlannedTrial, model_id: &str) -> HarborTrialModelInsert {
    let agent_result = planned.result.agent_result.as_ref();
    HarborTrialModelInsert {
        trial_id: planned.result.id.clone(),
        model_id: model_id.to_owned(),
        n_input_tokens: agent_result.and_then(|result| result.n_input_tokens),
        n_cache_tokens: agent_result.and_then(|result| result.n_cache_tokens),
        n_output_tokens: agent_result.and_then(|result| result.n_output_tokens),
        cost_usd: agent_result
            .and_then(|result| result.cost_usd)
            .map(|cost| cost.get()),
    }
}

/// One per-trial failure class for the sweep loop.
enum TrialFailure {
    /// The required lock is missing (suppresses job finalization).
    MissingLock,
    /// The lock is present but fails the pinned gate (no suppression).
    MalformedLock,
    /// Archive building failed.
    Archive(ArchiveError),
    /// A Hub call failed.
    Hub(UploadError),
}

impl TrialFailure {
    fn message(&self) -> String {
        match self {
            Self::MissingLock => upload_archive::MISSING_LOCK_MESSAGE.to_owned(),
            Self::MalformedLock => "invalid pinned Harbor lock document".to_owned(),
            Self::Archive(error) => error.to_string(),
            Self::Hub(error) => error.to_string(),
        }
    }

    fn suppresses_finalize(&self) -> bool {
        matches!(self, Self::MissingLock)
    }
}

impl From<UploadError> for TrialFailure {
    fn from(error: UploadError) -> Self {
        Self::Hub(error)
    }
}

impl From<HubError> for TrialFailure {
    fn from(error: HubError) -> Self {
        Self::Hub(error.into())
    }
}

impl From<ArchiveError> for TrialFailure {
    fn from(error: ArchiveError) -> Self {
        match error {
            ArchiveError::MissingLock => Self::MissingLock,
            other => Self::Archive(other),
        }
    }
}

/// `_upload_single_trial`: stage/reuse the archive,
/// reserve the row, store the archive (then the optional trajectory copy
/// whose failure is logged and dropped), publish the paths, and only then
/// delete the staging pair.
fn upload_single_trial<T: HubTransport>(
    client: &HubClient<T>,
    trial: &LoadedTrial,
    planned: &mut PlannedTrial,
    job_id: &str,
    dimensions: &Dimensions,
) -> Result<u64, TrialFailure> {
    if planned.lock.is_none() {
        match read_trial_lock(&trial.dir) {
            LockRead::Lock(lock) => planned.attach_lock(lock)?,
            LockRead::Missing => return Err(TrialFailure::MissingLock),
            LockRead::Malformed => return Err(TrialFailure::MalformedLock),
            LockRead::Io => {
                return Err(TrialFailure::Archive(ArchiveError::Io("lock read")));
            }
        }
    }
    let staging = trial_staging(&trial.dir);
    if needs_rebuild(&staging)? {
        build_trial_archive(&trial.dir, &staging)?;
    }
    let size = fs::metadata(&staging)
        .map_err(|_| ArchiveError::Io("archive stat"))?
        .len();
    let info = &planned.result.agent_info;
    let agent_id = dimensions
        .agents
        .get(&(info.name.clone(), info.version.clone()))
        .ok_or(HubError::Protocol("agent identity cache"))?;
    client.insert_trial(&build_trial_insert(planned, job_id, agent_id)?)?;
    if let Some(model) = &info.model_info {
        let model_id = dimensions
            .models
            .get(&(model.name.clone(), model.provider.clone()))
            .ok_or(HubError::Protocol("model identity cache"))?;
        client.insert_trial_model(&build_trial_model_insert(planned, model_id))?;
    }
    let trial_id = &planned.result.id;
    let archive_path = format!("trials/{trial_id}/trial.tar.gz");
    hub_upload::tus::upload_resumable(
        client,
        &staging,
        &archive_path,
        ARCHIVE_CONTENT_TYPE,
        &sidecar_for(&staging),
    )?;
    // The optional direct trajectory copy: its
    // failure is logged and dropped, and its sidecar is never resumed after
    // the required archive path is finalized.
    let mut trajectory_path: Option<String> = None;
    let trajectory = trial.dir.join("agent").join("trajectory.json");
    if trajectory.is_file() {
        let remote = format!("trials/{trial_id}/trajectory.json");
        let sidecar = sidecar_for(&trajectory);
        match hub_upload::tus::upload_resumable(
            client,
            &trajectory,
            &remote,
            ARCHIVE_CONTENT_TYPE,
            &sidecar,
        ) {
            Ok(_) => trajectory_path = Some(remote),
            Err(error) => {
                tracing::debug!(
                    trial = %planned.result.trial_name,
                    %error,
                    "optional trajectory upload failed; continuing with archive only"
                );
            }
        }
        let _ = fs::remove_file(&sidecar);
    }
    client.finalize_trial_artifacts(
        trial_id,
        &HarborTrialArtifactsUpdate {
            archive_path,
            trajectory_path,
        },
    )?;
    cleanup_staging(&staging);
    Ok(size)
}

/// `finalize_job`: upload `job.log` when present
/// (size-thresholded), build + TUS the job archive with the sidecar reuse
/// rule, then write `archive_path`/`log_path`/`finished_at`.
fn finalize_job<T: HubTransport>(
    client: &HubClient<T>,
    job_dir: &Path,
    tree: &JobTree,
    options: &UploadOptions,
) -> Result<(), EvalUploadError> {
    let mut log_path: Option<String> = None;
    let job_log = job_dir.join("job.log");
    if job_log.is_file() {
        let remote = format!("jobs/{}/job.log", tree.result.id);
        let size = fs::metadata(&job_log)
            .map_err(|error| {
                let kind = error.kind();
                TreeError::Io(format!("reading '{}' failed: {kind}", job_log.display()))
            })?
            .len();
        if size > SMALL_UPLOAD_THRESHOLD_BYTES {
            hub_upload::tus::upload_resumable(
                client,
                &job_log,
                &remote,
                LOG_CONTENT_TYPE,
                &sidecar_for(&job_log),
            )?;
        } else {
            let bytes = read_bounded(
                &job_log,
                SMALL_UPLOAD_THRESHOLD_BYTES,
                TreeError::Io(format!(
                    "'{}' exceeds the small-upload threshold",
                    job_log.display()
                )),
                |kind| TreeError::Io(format!("reading '{}' failed: {kind}", job_log.display())),
            )?;
            hub_upload::tus::upload_small_object(client, &remote, &bytes)?;
        }
        log_path = Some(remote);
    }
    let staging = job_staging(job_dir);
    if needs_rebuild(&staging)? {
        build_job_archive(job_dir, &staging)?;
    }
    let remote = format!("jobs/{}/job.tar.gz", tree.result.id);
    hub_upload::tus::upload_resumable(
        client,
        &staging,
        &remote,
        ARCHIVE_CONTENT_TYPE,
        &sidecar_for(&staging),
    )?;
    client.finalize_job(
        &tree.result.id,
        &HarborJobFinalize {
            archive_path: remote,
            finished_at: tree
                .result
                .finished_at
                .clone()
                .unwrap_or_else(|| options.finished_at_fallback.clone()),
            log_path,
        },
    )?;
    cleanup_staging(&staging);
    Ok(())
}

/// Runs the per-trial uploads under the concurrency semaphore (the oracle's
/// default-10 `asyncio.Semaphore`), collecting
/// per-trial outcomes in tree order. `concurrency == 1` keeps the wire
/// sequence deterministic for tests.
fn run_trials<T: HubTransport + Sync>(
    client: &HubClient<T>,
    tree: &JobTree,
    planned: &[Mutex<PlannedTrial>],
    dispositions: &[Disposition],
    dimensions: &Dimensions,
    options: &UploadOptions,
) -> Vec<HarborTrialUploadOutcome> {
    let total = tree.trials.len();
    let workers = options.concurrency.clamp(1, total.max(1));
    let next = &AtomicUsize::new(0);
    let (sender, receiver) = mpsc::channel::<(usize, HarborTrialUploadOutcome)>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let sender = sender.clone();
            scope.spawn(move || {
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= total {
                        break;
                    }
                    let loaded = &tree.trials[index];
                    let outcome = match dispositions[index] {
                        Disposition::SkipFinalized => HarborTrialUploadOutcome {
                            trial_name: loaded.result.trial_name.clone(),
                            task_name: loaded.result.task_name.clone(),
                            reward: primary_reward(&loaded.result),
                            status: HarborTrialUploadStatus::Skipped,
                        },
                        _ => {
                            let result = {
                                let mut planned = match planned[index].lock() {
                                    Ok(guard) => guard,
                                    Err(poisoned) => poisoned.into_inner(),
                                };
                                upload_single_trial(
                                    client,
                                    loaded,
                                    &mut planned,
                                    &tree.result.id,
                                    dimensions,
                                )
                            };
                            let status = match result {
                                Ok(bytes) => HarborTrialUploadStatus::Uploaded { bytes },
                                Err(failure) => {
                                    let suppresses_finalize = failure.suppresses_finalize();
                                    HarborTrialUploadStatus::Failed {
                                        message: failure.message(),
                                        suppresses_finalize,
                                    }
                                }
                            };
                            HarborTrialUploadOutcome {
                                trial_name: loaded.result.trial_name.clone(),
                                task_name: loaded.result.task_name.clone(),
                                reward: primary_reward(&loaded.result),
                                status,
                            }
                        }
                    };
                    if sender.send((index, outcome)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);
        let mut outcomes: Vec<(usize, HarborTrialUploadOutcome)> = receiver.into_iter().collect();
        outcomes.sort_by_key(|(index, _)| *index);
        outcomes.into_iter().map(|(_, outcome)| outcome).collect()
    })
}

/// The standalone idempotent sweep (`upload_job`)
/// under the hoisted ordering: eager local parse → auth preflight →
/// read-only probes → full-record and membership comparison → the mutating
/// half in the oracle's relative order. Any changed-content verdict returns
/// before the first write, leaving zero server-side effects.
pub fn upload_job<T: HubTransport + Sync>(
    client: &HubClient<T>,
    job_dir: &Path,
    options: &UploadOptions,
) -> Result<UploadOutcome, EvalUploadError> {
    let tree = load_job_tree(job_dir)?;
    let job_id = tree.result.id.clone();

    // Auth preflight — a read, ahead of every write.
    client.user_id().map_err(UploadError::from)?;

    // Read-only probes (the hoisted phase).
    let remote_job = client.get_job_record(&job_id)?;
    let owner_org = match &remote_job {
        Some(_) => client.get_job_owner_org(&job_id)?,
        None => None,
    };
    let remote_trials = match &remote_job {
        Some(_) => client.list_trial_records(&job_id)?,
        None => Vec::new(),
    };
    let mut remote_models: BTreeMap<String, Vec<HarborTrialModelRecord>> = BTreeMap::new();
    for record in &remote_trials {
        remote_models.insert(
            record.id.clone(),
            client.list_trial_model_records(&record.id)?,
        );
    }
    // Dimension identity resolution (read-only, ahead of every write): the
    // `(name, version)` / `(name, provider)` behind the remote rows'
    // server-assigned links.
    let mut remote_agents: BTreeMap<String, Option<AgentRecord>> = BTreeMap::new();
    for record in &remote_trials {
        if let Some(agent_id) = &record.agent_id {
            remote_agents.insert(record.id.clone(), client.get_agent_record(agent_id)?);
        }
    }
    let mut remote_model_dims: BTreeMap<String, Option<ModelRecord>> = BTreeMap::new();
    for (trial_id, links) in &remote_models {
        if let [link] = links.as_slice() {
            remote_model_dims.insert(trial_id.clone(), client.get_model_record(&link.model_id)?);
        }
    }

    // Full-record and membership comparison — every refusal happens here,
    // before the first mutating call.
    let mut planned: Vec<PlannedTrial> = tree
        .trials
        .iter()
        .map(|trial| PlannedTrial::new(trial.result.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let snapshot = RemoteSnapshot {
        job: remote_job,
        owner: owner_org,
        trials: remote_trials,
        models: remote_models,
        agents: remote_agents,
        model_dims: remote_model_dims,
    };
    let dispositions = plan_trial_writes(client, &tree, &mut planned, &snapshot, options)?;
    if options.verify_archives
        && let Some(remote_job) = &snapshot.job
        && remote_job.archive_path.is_some()
    {
        let mut divergence = Vec::new();
        verify_job_archive(client, job_dir, remote_job, &mut divergence)?;
        if !divergence.is_empty() {
            return Err(ChangedContent::ArchiveDivergence(divergence).into());
        }
    }

    // The mutating half, in the oracle's relative order: start_job →
    // dimension upserts → per-trial writes → gated finalize.
    let (visibility, already_existed, owner_label) = start_job(
        client,
        &tree,
        snapshot.job.as_ref(),
        snapshot.owner.as_ref(),
        options,
    )?;
    let dimensions = upsert_dimensions(client, &tree)?;
    let planned: Vec<Mutex<PlannedTrial>> = planned.into_iter().map(Mutex::new).collect();
    let trials = run_trials(client, &tree, &planned, &dispositions, &dimensions, options);

    // Finalize only when the server row still has `archive_path` NULL and no
    // trial failed with the missing-required-lock class.
    let suppress_finalize = trials.iter().any(|trial| {
        matches!(
            &trial.status,
            HarborTrialUploadStatus::Failed {
                suppresses_finalize: true,
                ..
            }
        )
    });
    let mut finalized = false;
    if let Some(remote) = client.get_job_record(&job_id)?
        && remote.archive_path.is_none()
        && !suppress_finalize
    {
        finalize_job(client, job_dir, &tree, options)?;
        finalized = true;
    }

    Ok(UploadOutcome {
        job_id,
        job_name: tree.config.job_name.clone(),
        visibility,
        owner_org: owner_label,
        already_existed,
        trials,
        finalized,
    })
}
