// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native supervision for the private `aiperf.planner_shim` planner helper and
//! the one-shot `aiperf.qmc_shim` SciPy helper.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader as StdBufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::time::{Duration, timeout};

use aiperf_core::planner_protocol::qmc::{
    QMC_PROTOCOL_VERSION, QmcRequest, QmcRequestOp, QmcResponse, QmcSampler,
    decode_response as decode_qmc_response, digest_rows, encode_request as encode_qmc_request,
    validate_request as validate_qmc_request,
};
use aiperf_core::planner_protocol::{
    AcknowledgedResponse, AskRequest, InitRequest, ObservationSchema, PROTOCOL_VERSION,
    PlannerErrorResponse, PlannerRequest, PlannerResponse, ReadyResponse, RestoreCompleteResponse,
    RestoreTrialRequest, SearchCompleteResponse, SessionRequest, SuggestionResponse, TellRequest,
    decode_response, encode_request, validate_observation_schema, validate_observations,
    validate_suggestion, validate_trial_constraints,
};

const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_JOURNAL_RECORD_BYTES: usize = 1024 * 1024;
const MAX_STDERR_DIAGNOSTIC_BYTES: usize = 8 * 1024;
const CONTROL_TIMEOUT: Duration = Duration::from_secs(30);
const TEARDOWN_GRACE: Duration = Duration::from_secs(5);
const PLANNER_SHIM_MODULE: &str = "aiperf.planner_shim";
const QMC_SHIM_MODULE: &str = "aiperf.qmc_shim";

/// Fixed interpreter and module arguments for the private planner process.
#[derive(Debug, Eq, PartialEq)]
struct ModuleInvocation {
    interpreter: PathBuf,
    module: &'static str,
}

/// Append-only native journal for a dynamic-search session.
pub struct PlannerJournal {
    file: File,
    next_sequence: u64,
    /// Carried lifecycle state. Validation folds the new event into this
    /// instead of re-walking the committed history on every append.
    lifecycle: JournalLifecycle,
}

/// Why an adaptive cell stopped before its configured trial ceiling.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AdaptiveCellEarlyStop {
    /// The authored convergence criterion accepted the cell early.
    Convergence,
    /// A systemic execution failure shortened the cell.
    InfrastructureFailure,
}

/// One durable, ordered native lifecycle event.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum JournalEvent {
    /// The complete resolved search contract, committed before helper launch.
    SessionContractPersisted {
        /// Secret-free binding of the resolved workload and native schedule.
        resume_fingerprint: String,
        planner: String,
        planner_config: BTreeMap<String, serde_json::Value>,
        seed: u64,
        dimensions: Vec<aiperf_core::planner_protocol::Dimension>,
        observation_schema: ObservationSchema,
    },
    /// The effective helper and policy identity selected before benchmark execution.
    SessionInitialized {
        planner: String,
        planner_config: BTreeMap<String, serde_json::Value>,
        helper_identity: String,
        helper_dependencies: BTreeMap<String, String>,
    },
    /// Rust allocated a trial identity before asking the helper.
    AskIssued { trial_id: String },
    /// Rust validated and persisted a helper proposal.
    SuggestionAccepted {
        trial_id: String,
        parameters: BTreeMap<String, serde_json::Value>,
    },
    /// Native benchmark execution began for an accepted trial.
    BenchmarkStarted { trial_id: String },
    /// Native execution produced the terminal trial outcome.
    OutcomeRecorded {
        trial_id: String,
        parameters: BTreeMap<String, serde_json::Value>,
        state: String,
        exit_code: i32,
        objectives: Option<BTreeMap<String, f64>>,
        constraint_violations: Option<BTreeMap<String, Option<f64>>>,
        /// Opaque typed profile-trial results retained by the native profile
        /// owner for post-search aggregate recovery. The planner lifecycle
        /// never interprets this payload.
        profile_results: Vec<serde_json::Value>,
        /// Whether the terminal cell included a systemic native execution
        /// failure, which must survive replay instead of becoming an ordinary
        /// failed sibling under the two-success aggregation rule.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        has_infrastructure_error: bool,
        /// The cell's per-trial normalized constraint maps behind the pooled
        /// `constraint_violations`, recorded so a restored helper rebuilds the
        /// oracle's any-successful-trial SLA verdict. Present for every
        /// complete outcome; a complete outcome without it is refused at resume
        /// rather than replayed with a pooled-mean verdict.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trial_constraint_violations: Option<Vec<BTreeMap<String, Option<f64>>>>,
        /// The actual early-stop cause. Its absence means a full cell; never
        /// infer convergence from a short result count.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        early_stop: Option<AdaptiveCellEarlyStop>,
    },
    /// Rust sent the terminal outcome to the helper.
    TellDispatched { trial_id: String },
    /// The helper acknowledged the terminal outcome.
    TellAcknowledged { trial_id: String },
    /// Rust selected a retry without giving the helper scheduling authority.
    RetryDecided { trial_id: String, reason: String },
    /// The helper policy ended with Rust retaining the terminal artifact decision.
    SearchCompleted { reason: String, exit_code: i32 },
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct JournalRecord {
    sequence: u64,
    length: usize,
    event: JournalEvent,
    checksum: String,
}

impl PlannerJournal {
    /// Create a new exclusive journal beneath a prevalidated artifact directory.
    pub fn create(path: &Path) -> Result<Self, PlannerError> {
        let file = no_follow_options()
            .append(true)
            .create_new(true)
            .open(path)
            .map_err(PlannerError::JournalIo)?;
        Self::from_created_file(file)
    }

    /// Adopt one exclusively created, append-capable journal descriptor.
    ///
    /// The caller may acquire this descriptor with `openat` beneath a pinned
    /// artifact directory. All subsequent journal effects remain on this inode.
    pub fn from_created_file(file: File) -> Result<Self, PlannerError> {
        ensure_regular_file(&file)?;
        Ok(Self {
            file,
            next_sequence: 1,
            lifecycle: JournalLifecycle::default(),
        })
    }

    /// Validate and reopen a complete journal before helper recovery replay.
    pub fn open(path: &Path) -> Result<(Self, Vec<JournalEvent>), PlannerError> {
        let file = no_follow_options()
            .read(true)
            .append(true)
            .open(path)
            .map_err(PlannerError::JournalIo)?;
        Self::from_open_file(file)
    }

    /// Validate, replay, and append through one already-open journal inode.
    ///
    /// Unlike reopening a pathname after validation, this cannot be redirected
    /// to a replacement directory entry between replay and future appends.
    pub fn from_open_file(file: File) -> Result<(Self, Vec<JournalEvent>), PlannerError> {
        Self::from_open_file_with_recovery(file, |file, committed_length| {
            file.set_len(committed_length)
                .map_err(PlannerError::JournalIo)?;
            file.sync_data().map_err(PlannerError::JournalIo)?;
            Ok(file)
        })
    }

    /// [`Self::from_open_file`] with caller-owned truncation authority.
    ///
    /// The callback runs only after a valid unterminated tail has been proven.
    /// It must truncate to the supplied committed length and return an
    /// append-capable descriptor for that same journal. Windows uses this to
    /// truncate through temporary write-data authority before downgrading the
    /// replay and future-append handle back to append-only.
    pub fn from_open_file_with_recovery(
        mut file: File,
        recover: impl FnOnce(File, u64) -> Result<File, PlannerError>,
    ) -> Result<(Self, Vec<JournalEvent>), PlannerError> {
        ensure_regular_file(&file)?;
        if let Some(committed_length) = unterminated_final_record_length(&mut file)? {
            file = recover(file, committed_length)?;
            ensure_regular_file(&file)?;
        }
        file.seek(SeekFrom::Start(0))
            .map_err(PlannerError::JournalIo)?;
        let mut expected = 1;
        let mut events = Vec::new();
        let mut reader = StdBufReader::new(&file);
        while let Some(line) = read_bounded_journal_record(&mut reader)? {
            let record: JournalRecord =
                serde_json::from_slice(&line).map_err(PlannerError::JournalDecode)?;
            if record.length
                != serde_json::to_vec(&record.event)
                    .map_err(PlannerError::JournalEncode)?
                    .len()
            {
                return Err(PlannerError::JournalCorrupt);
            }
            if record.sequence != expected
                || record.checksum != journal_checksum(record.sequence, &record.event)?
            {
                return Err(PlannerError::JournalCorrupt);
            }
            events.push(record.event);
            expected += 1;
        }
        let lifecycle = JournalLifecycle::fold(&events)?;
        file.seek(SeekFrom::End(0))
            .map_err(PlannerError::JournalIo)?;
        Ok((
            Self {
                file,
                next_sequence: expected,
                lifecycle,
            },
            events,
        ))
    }

    /// Commit one record and fsync it before the dependent external effect.
    pub fn append(&mut self, event: JournalEvent) -> Result<(), PlannerError> {
        // Validate the new event against the carried lifecycle state instead of
        // re-folding the whole history. `plan` does not mutate; the transition is
        // installed only after the record is durable, so memory never runs ahead
        // of the journal. The reverse can happen: a failed `sync_data` can follow
        // a fully written line, leaving the file ahead of memory. Recovery is the
        // caller's — current callers propagate the error and reopen the journal.
        let transition = self.lifecycle.plan(&event)?;
        // The event is encoded for the record's `length` and checksum, and the
        // record's own encoding emits it again inside the line.
        let encoded = serde_json::to_vec(&event).map_err(PlannerError::JournalEncode)?;
        let checksum = journal_checksum(self.next_sequence, &event)?;
        let record = JournalRecord {
            sequence: self.next_sequence,
            length: encoded.len(),
            event,
            checksum,
        };
        let line = serde_json::to_vec(&record).map_err(PlannerError::JournalEncode)?;
        // Match the recovery bound before the first write so a successful append
        // can never commit a record that reopening must reject.
        if line.len() > MAX_JOURNAL_RECORD_BYTES {
            return Err(PlannerError::JournalTooLarge);
        }
        self.file
            .write_all(&line)
            .map_err(PlannerError::JournalIo)?;
        self.file
            .write_all(b"\n")
            .map_err(PlannerError::JournalIo)?;
        self.file.sync_data().map_err(PlannerError::JournalIo)?;
        self.lifecycle.apply(transition);
        self.next_sequence += 1;
        Ok(())
    }
}

/// Carried fold state of the journal lifecycle.
///
/// The lifecycle is a fold over a small state machine, so an append can be
/// validated against the state already reached rather than by re-walking the
/// whole committed history.
#[derive(Default)]
struct JournalLifecycle {
    count: usize,
    contract_persisted: bool,
    initialized: bool,
    completed: bool,
    asked: std::collections::BTreeSet<String>,
    accepted_parameters: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    pending: Option<(String, PendingStage)>,
}

/// Prospective effect of one validated event on `JournalLifecycle`.
#[derive(Default)]
struct Transition {
    contract_persisted: bool,
    initialized: bool,
    completed: bool,
    asked: Option<String>,
    accepted: Option<(String, BTreeMap<String, serde_json::Value>)>,
    pending: Option<Option<(String, PendingStage)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PendingStage {
    Asked,
    Suggested,
    BenchmarkStarted,
    Retrying,
    OutcomeRecorded,
    TellDispatched,
}

impl JournalLifecycle {
    /// Validate one event against the carried state without mutating it.
    ///
    /// The returned transition is installed with `apply` only once the record
    /// is durable, so an I/O failure cannot leave memory ahead of the journal.
    fn plan(&self, event: &JournalEvent) -> Result<Transition, PlannerError> {
        let mut t = Transition::default();
        if self.completed {
            return Err(PlannerError::JournalCorrupt);
        }
        match event {
            JournalEvent::SessionContractPersisted { .. }
                if !self.contract_persisted && !self.initialized && self.asked.is_empty() =>
            {
                t.contract_persisted = true;
            }
            JournalEvent::SessionContractPersisted { .. } => {
                return Err(PlannerError::JournalCorrupt);
            }
            JournalEvent::SessionInitialized { .. }
                if self.contract_persisted && !self.initialized && self.asked.is_empty() =>
            {
                t.initialized = true;
            }
            JournalEvent::SessionInitialized { .. } => return Err(PlannerError::JournalCorrupt),
            JournalEvent::AskIssued { trial_id }
                if self.initialized && self.pending.is_none() && !self.asked.contains(trial_id) =>
            {
                t.asked = Some(trial_id.clone());
                t.pending = Some(Some((trial_id.clone(), PendingStage::Asked)));
            }
            JournalEvent::SuggestionAccepted {
                trial_id,
                parameters,
            } if matches!(self.pending.as_ref(), Some((id, PendingStage::Asked)) if id == trial_id) =>
            {
                t.accepted = Some((trial_id.clone(), parameters.clone()));
                t.pending = Some(Some((trial_id.clone(), PendingStage::Suggested)));
            }
            JournalEvent::BenchmarkStarted { trial_id }
                if matches!(
                    self.pending.as_ref(),
                    Some((id, PendingStage::Suggested | PendingStage::Retrying)) if id == trial_id
                ) =>
            {
                t.pending = Some(Some((trial_id.clone(), PendingStage::BenchmarkStarted)));
            }
            JournalEvent::OutcomeRecorded {
                trial_id,
                parameters,
                ..
            } if matches!(
                self.pending.as_ref(),
                Some((id, PendingStage::Suggested | PendingStage::BenchmarkStarted | PendingStage::Retrying)) if id == trial_id
            ) && self.accepted_parameters.get(trial_id) == Some(parameters) =>
            {
                t.pending = Some(Some((trial_id.clone(), PendingStage::OutcomeRecorded)));
            }
            JournalEvent::TellDispatched { trial_id } if matches!(self.pending.as_ref(), Some((id, PendingStage::OutcomeRecorded)) if id == trial_id) =>
            {
                t.pending = Some(Some((trial_id.clone(), PendingStage::TellDispatched)));
            }
            JournalEvent::TellAcknowledged { trial_id } if matches!(self.pending.as_ref(), Some((id, PendingStage::TellDispatched)) if id == trial_id) =>
            {
                t.pending = Some(None);
            }
            JournalEvent::RetryDecided { trial_id, .. }
                if matches!(
                    self.pending.as_ref(),
                    Some((id, PendingStage::Suggested | PendingStage::BenchmarkStarted)) if id == trial_id
                ) =>
            {
                t.pending = Some(Some((trial_id.clone(), PendingStage::Retrying)));
            }
            JournalEvent::SearchCompleted { .. }
                if self.initialized
                    && matches!(self.pending.as_ref(), None | Some((_, PendingStage::Asked))) =>
            {
                t.completed = true
            }
            _ => return Err(PlannerError::JournalCorrupt),
        }
        let count = self.count + 1;
        // Defensive end-of-history invariants. The arms above already establish
        // both: a first event can only be the contract, and a second event can
        // only be initialization. Re-checking keeps the fold honest if an arm is
        // ever widened.
        if count > 0 && !(self.contract_persisted || t.contract_persisted) {
            return Err(PlannerError::JournalCorrupt);
        }
        if count > 1 && !(self.initialized || t.initialized) {
            return Err(PlannerError::JournalCorrupt);
        }
        Ok(t)
    }

    /// Install a transition produced by `plan` for the same event.
    fn apply(&mut self, t: Transition) {
        self.count += 1;
        self.contract_persisted |= t.contract_persisted;
        self.initialized |= t.initialized;
        self.completed |= t.completed;
        if let Some(id) = t.asked {
            self.asked.insert(id);
        }
        if let Some((id, parameters)) = t.accepted {
            self.accepted_parameters.insert(id, parameters);
        }
        if let Some(pending) = t.pending {
            self.pending = pending;
        }
    }

    /// Fold a complete committed history, rejecting a corrupt one.
    fn fold(events: &[JournalEvent]) -> Result<Self, PlannerError> {
        let mut lifecycle = Self::default();
        for event in events {
            let t = lifecycle.plan(event)?;
            lifecycle.apply(t);
        }
        Ok(lifecycle)
    }
}

fn read_bounded_journal_record(reader: &mut impl BufRead) -> Result<Option<Vec<u8>>, PlannerError> {
    let mut record = Vec::new();
    loop {
        let buffer = reader.fill_buf().map_err(PlannerError::JournalIo)?;
        if buffer.is_empty() {
            // A record is committed only after its newline is written and the
            // journal is synced.  EOF in a final unterminated line therefore
            // represents an interrupted append, not durable planner state.
            return Ok(None);
        }
        let take = buffer
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(buffer.len(), |index| index + 1);
        if record.len() + take > MAX_JOURNAL_RECORD_BYTES + 1 {
            return Err(PlannerError::JournalTooLarge);
        }
        record.extend_from_slice(&buffer[..take]);
        reader.consume(take);
        if record.last() == Some(&b'\n') {
            record.pop();
            return Ok(Some(record));
        }
    }
}

fn unterminated_final_record_length(file: &mut File) -> Result<Option<u64>, PlannerError> {
    let length = file.metadata().map_err(PlannerError::JournalIo)?.len();
    if length == 0 {
        return Ok(None);
    }
    file.seek(SeekFrom::End(-1))
        .map_err(PlannerError::JournalIo)?;
    let mut final_byte = [0_u8; 1];
    file.read_exact(&mut final_byte)
        .map_err(PlannerError::JournalIo)?;
    if final_byte == *b"\n" {
        return Ok(None);
    }

    let maximum_suffix = (MAX_JOURNAL_RECORD_BYTES + 1) as u64;
    let start = length.saturating_sub(maximum_suffix);
    file.seek(SeekFrom::Start(start))
        .map_err(PlannerError::JournalIo)?;
    let mut suffix = Vec::new();
    file.read_to_end(&mut suffix)
        .map_err(PlannerError::JournalIo)?;
    let committed_length = suffix
        .iter()
        .rposition(|byte| *byte == b'\n')
        .map(|offset| start + offset as u64 + 1);
    if committed_length.is_none() && start != 0 {
        return Err(PlannerError::JournalTooLarge);
    }
    let tail_offset = committed_length.map_or(0, |offset| (offset - start) as usize);
    let tail = &suffix[tail_offset..];
    let record: JournalRecord =
        serde_json::from_slice(tail).map_err(PlannerError::JournalDecode)?;
    if record.length
        != serde_json::to_vec(&record.event)
            .map_err(PlannerError::JournalEncode)?
            .len()
        || record.checksum != journal_checksum(record.sequence, &record.event)?
    {
        return Err(PlannerError::JournalCorrupt);
    }
    Ok(Some(committed_length.unwrap_or(0)))
}

fn no_follow_options() -> OpenOptions {
    #[cfg(unix)]
    let mut options = OpenOptions::new();
    #[cfg(not(unix))]
    let options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    options
}

fn ensure_regular_file(file: &File) -> Result<(), PlannerError> {
    if file
        .metadata()
        .map_err(PlannerError::JournalIo)?
        .file_type()
        .is_file()
    {
        Ok(())
    } else {
        Err(PlannerError::JournalNotRegular)
    }
}

fn journal_checksum(sequence: u64, event: &JournalEvent) -> Result<String, PlannerError> {
    let body = serde_json::to_vec(&(sequence, event)).map_err(PlannerError::JournalEncode)?;
    Ok(blake3::hash(&body).to_hex().to_string())
}

/// Owned stdio handles for one persistent private planner session.
pub struct PlannerSession {
    /// Supervised helper process.
    pub child: Child,
    /// Rust-to-helper request stream.
    pub stdin: ChildStdin,
    /// Helper-to-Rust response stream.
    pub stdout: BufReader<ChildStdout>,
}

impl PlannerSession {
    /// Send one bounded JSON object as exactly one newline-delimited protocol frame.
    pub async fn send_frame(&mut self, frame: &[u8]) -> Result<(), PlannerError> {
        if frame.len() > MAX_FRAME_BYTES {
            return Err(PlannerError::FrameTooLarge(frame.len()));
        }
        if frame.contains(&b'\n') || frame.contains(&b'\r') {
            return Err(PlannerError::EmbeddedNewline);
        }
        self.stdin
            .write_all(frame)
            .await
            .map_err(PlannerError::Write)?;
        self.stdin
            .write_all(b"\n")
            .await
            .map_err(PlannerError::Write)?;
        self.stdin.flush().await.map_err(PlannerError::Write)
    }

    /// Read one bounded newline-delimited helper response.
    pub async fn read_frame(&mut self) -> Result<Vec<u8>, PlannerError> {
        let mut frame = Vec::new();
        loop {
            let buffer = self.stdout.fill_buf().await.map_err(PlannerError::Read)?;
            if buffer.is_empty() {
                return Err(PlannerError::UnexpectedEof);
            }
            let take = buffer
                .iter()
                .position(|byte| *byte == b'\n')
                .map_or(buffer.len(), |index| index + 1);
            if frame.len() + take > MAX_FRAME_BYTES + 1 {
                let actual = frame.len() + take;
                let has_complete_tail = buffer.get(take.saturating_sub(1)) == Some(&b'\n');
                self.stdout.consume(take);
                if !has_complete_tail {
                    terminate_helper_group(&mut self.child)?;
                }
                return Err(PlannerError::FrameTooLarge(actual));
            }
            frame.extend_from_slice(&buffer[..take]);
            self.stdout.consume(take);
            if frame.last() == Some(&b'\n') {
                break;
            }
        }
        frame.pop();
        Ok(frame)
    }

    /// Reap the helper and all descendants in its dedicated process group.
    pub async fn teardown(&mut self) -> Result<(), PlannerError> {
        if self.child.try_wait().map_err(PlannerError::Wait)?.is_some() {
            return Ok(());
        }
        if let Ok(wait) = timeout(TEARDOWN_GRACE, self.child.wait()).await {
            return wait.map_err(PlannerError::Wait).map(|_| ());
        }
        terminate_helper_group(&mut self.child)?;
        if let Ok(wait) = timeout(TEARDOWN_GRACE, self.child.wait()).await {
            return wait.map_err(PlannerError::Wait).map(|_| ());
        }
        kill_helper_group(&mut self.child)?;
        self.child.wait().await.map_err(PlannerError::Wait)?;
        Ok(())
    }
}

#[cfg(unix)]
fn terminate_helper_group(child: &mut Child) -> Result<(), PlannerError> {
    signal_helper_group(child.id(), libc::SIGTERM)
}

#[cfg(not(unix))]
fn terminate_helper_group(child: &mut Child) -> Result<(), PlannerError> {
    child.start_kill().map_err(PlannerError::Wait)
}

#[cfg(unix)]
fn kill_helper_group(child: &mut Child) -> Result<(), PlannerError> {
    signal_helper_group(child.id(), libc::SIGKILL)
}

#[cfg(not(unix))]
fn kill_helper_group(child: &mut Child) -> Result<(), PlannerError> {
    child.start_kill().map_err(PlannerError::Wait)
}

#[cfg(unix)]
fn signal_helper_group(pid: Option<u32>, signal: i32) -> Result<(), PlannerError> {
    let pid = pid.ok_or(PlannerError::MissingChildPid)?;
    // SAFETY: negative pid targets only the dedicated helper process group.
    if unsafe { libc::kill(-(pid as i32), signal) } == 0 {
        Ok(())
    } else {
        Err(PlannerError::Signal(std::io::Error::last_os_error()))
    }
}

/// Native state machine for one correlated helper session.
pub struct PlannerClient {
    session: PlannerSession,
    session_id: String,
    next_request: u64,
    pending_trial: Option<String>,
    dimensions: Option<Vec<aiperf_core::planner_protocol::Dimension>>,
    observation_schema: Option<ObservationSchema>,
    initialized: bool,
    restoring: bool,
    search_completed: bool,
    faulted: bool,
}

/// The legal response to one native `ask` request.
#[derive(Debug, PartialEq)]
pub enum AskResponse {
    /// The helper proposed the Rust-allocated pending trial.
    Suggestion(SuggestionResponse),
    /// The helper has reached a policy terminal state.
    SearchComplete(SearchCompleteResponse),
}

impl PlannerClient {
    /// Bind a helper process to a Rust-generated opaque session identity.
    pub fn new(session: PlannerSession, session_id: String) -> Self {
        Self {
            session,
            session_id,
            next_request: 0,
            pending_trial: None,
            dimensions: None,
            observation_schema: None,
            initialized: false,
            restoring: false,
            search_completed: false,
            faulted: false,
        }
    }

    /// Initialize the helper before any restore or policy operation.
    pub async fn initialize(
        &mut self,
        mut init: InitRequest,
    ) -> Result<ReadyResponse, PlannerError> {
        self.require(
            !self.initialized && self.pending_trial.is_none(),
            "init is only legal once",
        )?;
        init.protocol_version = PROTOCOL_VERSION;
        init.request_id = self.request_id();
        init.session_id = self.session_id.clone();
        let request_id = init.request_id.clone();
        let dimensions = init.dimensions.clone();
        validate_observation_schema(&init.observation_schema).map_err(PlannerError::Protocol)?;
        let observation_schema = init.observation_schema.clone();
        match self
            .exchange(PlannerRequest::Init(init), &request_id)
            .await?
        {
            PlannerResponse::Ready(ready) => {
                self.initialized = true;
                self.dimensions = Some(dimensions);
                self.observation_schema = Some(observation_schema);
                Ok(ready)
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "ready",
                response_op(&response),
            )),
        }
    }

    /// Request exactly one suggestion while no accepted trial is outstanding.
    pub async fn ask(&mut self, trial_id: String) -> Result<AskResponse, PlannerError> {
        self.require(
            self.initialized
                && !self.restoring
                && !self.search_completed
                && self.pending_trial.is_none(),
            "ask requires an initialized session without a pending trial",
        )?;
        let request_id = self.request_id();
        match self
            .exchange(
                PlannerRequest::Ask(AskRequest {
                    protocol_version: PROTOCOL_VERSION,
                    request_id: request_id.clone(),
                    session_id: self.session_id.clone(),
                    trial_id: trial_id.clone(),
                }),
                &request_id,
            )
            .await?
        {
            PlannerResponse::Suggestion(suggestion) if suggestion.trial_id == trial_id => {
                let Some(dimensions) = self.dimensions.as_deref() else {
                    return self.fail(PlannerError::InvalidState(
                        "initialized planner session is missing its dimension contract",
                    ));
                };
                if let Err(error) = validate_suggestion(dimensions, &suggestion.parameters) {
                    return self.fail(PlannerError::Protocol(error));
                }
                self.pending_trial = Some(trial_id);
                Ok(AskResponse::Suggestion(suggestion))
            }
            PlannerResponse::SearchComplete(complete) => {
                self.search_completed = true;
                Ok(AskResponse::SearchComplete(complete))
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "suggestion or search_complete",
                response_op(&response),
            )),
        }
    }

    /// Supply the only terminal outcome for the accepted pending trial.
    pub async fn tell(
        &mut self,
        mut tell: TellRequest,
    ) -> Result<AcknowledgedResponse, PlannerError> {
        self.require(
            self.initialized && self.pending_trial.as_deref() == Some(tell.trial_id.as_str()),
            "tell must match the one pending trial",
        )?;
        tell.protocol_version = PROTOCOL_VERSION;
        tell.request_id = self.request_id();
        tell.session_id = self.session_id.clone();
        let schema = self
            .observation_schema
            .as_ref()
            .ok_or(PlannerError::InvalidState(
                "initialized planner session is missing its observation contract",
            ))?;
        validate_observations(
            schema,
            &tell.state,
            tell.objectives.as_ref(),
            tell.constraint_violations.as_ref(),
        )
        .map_err(PlannerError::Protocol)?;
        validate_trial_constraints(
            schema,
            &tell.state,
            tell.trial_constraint_violations.as_deref(),
        )
        .map_err(PlannerError::Protocol)?;
        let request_id = tell.request_id.clone();
        // Only the identity is needed after the request is moved into the
        // exchange; clone the one field instead of the whole request (its
        // objective and constraint maps) just to correlate the ack.
        let trial_id = tell.trial_id.clone();
        match self
            .exchange(PlannerRequest::Tell(tell), &request_id)
            .await?
        {
            PlannerResponse::Acknowledged(ack)
                if ack.trial_id.as_deref() == Some(trial_id.as_str()) =>
            {
                self.pending_trial = None;
                Ok(ack)
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "acknowledged",
                response_op(&response),
            )),
        }
    }

    /// Settle a suggestion that the native caller will not schedule.
    ///
    /// This preserves the helper's one-pending-trial protocol invariant so an
    /// otherwise successful private session can shut down orderly.
    pub async fn prune_pending_trial(&mut self) -> Result<AcknowledgedResponse, PlannerError> {
        let Some(trial_id) = self.pending_trial.clone() else {
            return self.fail(PlannerError::InvalidState(
                "pruning requires one pending trial",
            ));
        };
        self.tell(TellRequest {
            protocol_version: PROTOCOL_VERSION,
            request_id: String::new(),
            session_id: String::new(),
            trial_id,
            state: aiperf_core::planner_protocol::SearchCandidateState::Pruned,
            objectives: None,
            constraint_violations: None,
            trial_constraint_violations: None,
        })
        .await
    }

    /// Begin ordered replay of durable terminal history after `ready`.
    pub async fn restore_begin(&mut self) -> Result<AcknowledgedResponse, PlannerError> {
        self.require(
            self.initialized
                && !self.restoring
                && !self.search_completed
                && self.pending_trial.is_none(),
            "restore requires no pending trial",
        )?;
        let request_id = self.request_id();
        match self
            .exchange(
                PlannerRequest::RestoreBegin(self.session_request(request_id.clone())),
                &request_id,
            )
            .await?
        {
            PlannerResponse::Acknowledged(ack) if ack.trial_id.is_none() => {
                self.restoring = true;
                Ok(ack)
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "acknowledged",
                response_op(&response),
            )),
        }
    }

    /// Replay one already-terminal native trial in durable journal order.
    pub async fn restore_trial(
        &mut self,
        mut trial: RestoreTrialRequest,
    ) -> Result<AcknowledgedResponse, PlannerError> {
        self.require(
            self.initialized && self.restoring && self.pending_trial.is_none(),
            "restore trial requires an active recovery replay without a pending trial",
        )?;
        trial.protocol_version = PROTOCOL_VERSION;
        trial.request_id = self.request_id();
        trial.session_id = self.session_id.clone();
        let schema = self
            .observation_schema
            .as_ref()
            .ok_or(PlannerError::InvalidState(
                "initialized planner session is missing its observation contract",
            ))?;
        validate_observations(
            schema,
            &trial.state,
            trial.objectives.as_ref(),
            trial.constraint_violations.as_ref(),
        )
        .map_err(PlannerError::Protocol)?;
        validate_trial_constraints(
            schema,
            &trial.state,
            trial.trial_constraint_violations.as_deref(),
        )
        .map_err(PlannerError::Protocol)?;
        let request_id = trial.request_id.clone();
        // Recovery replays every durable trial, so cloning the whole request
        // (parameters, objectives and constraints) per replayed trial only to
        // correlate the acknowledgement is pure overhead.
        let trial_id = trial.trial_id.clone();
        match self
            .exchange(PlannerRequest::RestoreTrial(trial), &request_id)
            .await?
        {
            PlannerResponse::Acknowledged(ack)
                if ack.trial_id.as_deref() == Some(trial_id.as_str()) =>
            {
                Ok(ack)
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "acknowledged",
                response_op(&response),
            )),
        }
    }

    /// Finish recovery replay; Rust compares this digest with its journal before asking.
    pub async fn restore_complete(&mut self) -> Result<RestoreCompleteResponse, PlannerError> {
        self.require(
            self.initialized && self.restoring && self.pending_trial.is_none(),
            "restore completion requires an active recovery replay without a pending trial",
        )?;
        let request_id = self.request_id();
        match self
            .exchange(
                PlannerRequest::RestoreComplete(self.session_request(request_id.clone())),
                &request_id,
            )
            .await?
        {
            PlannerResponse::RestoreComplete(complete) => {
                self.restoring = false;
                Ok(complete)
            }
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "restore_complete",
                response_op(&response),
            )),
        }
    }

    /// Request orderly teardown after all accepted trials have terminal outcomes.
    pub async fn shutdown(&mut self) -> Result<AcknowledgedResponse, PlannerError> {
        self.require(
            self.initialized && self.pending_trial.is_none(),
            "shutdown requires no pending trial",
        )?;
        let request_id = self.request_id();
        match self
            .exchange(
                PlannerRequest::Shutdown(self.session_request(request_id.clone())),
                &request_id,
            )
            .await?
        {
            PlannerResponse::Acknowledged(ack) if ack.trial_id.is_none() => Ok(ack),
            PlannerResponse::Error(error) => Err(helper_error(error)),
            response => self.fail(PlannerError::UnexpectedResponse(
                "acknowledged",
                response_op(&response),
            )),
        }
    }

    /// Reap the supervised helper group after orderly shutdown or a fault.
    pub async fn teardown(&mut self) -> Result<(), PlannerError> {
        self.session.teardown().await
    }

    /// Shut down when the protocol state permits it, then always reap the helper.
    ///
    /// If both operations fail, the orderly-shutdown error is primary because
    /// it occurred first; teardown is still attempted unconditionally.
    pub async fn cleanup(&mut self) -> Result<(), PlannerError> {
        let shutdown_result =
            if self.initialized && !self.restoring && self.pending_trial.is_none() && !self.faulted
            {
                self.shutdown().await.map(|_| ())
            } else {
                Ok(())
            };
        let teardown_result = self.teardown().await;
        match shutdown_result {
            Err(error) => Err(error),
            Ok(()) => teardown_result,
        }
    }

    fn request_id(&mut self) -> String {
        self.next_request += 1;
        format!("{}:request:{}", self.session_id, self.next_request)
    }

    fn session_request(&self, request_id: String) -> SessionRequest {
        SessionRequest {
            protocol_version: PROTOCOL_VERSION,
            request_id,
            session_id: self.session_id.clone(),
        }
    }

    async fn exchange(
        &mut self,
        request: PlannerRequest,
        request_id: &str,
    ) -> Result<PlannerResponse, PlannerError> {
        self.require(!self.faulted, "planner protocol fault is latched")?;
        let frame = match encode_request(&request) {
            Ok(frame) => frame,
            Err(error) => return self.fail(PlannerError::Protocol(error)),
        };
        match timeout(CONTROL_TIMEOUT, self.session.send_frame(&frame)).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return self.fail(error),
            Err(_) => return self.fail(PlannerError::Timeout("write")),
        }
        let response_frame = match timeout(CONTROL_TIMEOUT, self.session.read_frame()).await {
            Ok(Ok(frame)) => frame,
            Ok(Err(error)) => return self.fail(error),
            Err(_) => return self.fail(PlannerError::Timeout("response")),
        };
        let response = match decode_response(&response_frame) {
            Ok(response) => response,
            Err(error) => return self.fail(PlannerError::Protocol(error)),
        };
        let (actual_request_id, actual_session_id) = response_ids(&response);
        if actual_request_id != request_id || actual_session_id != self.session_id {
            return self.fail(PlannerError::Correlation);
        }
        Ok(response)
    }

    fn require(&mut self, condition: bool, message: &'static str) -> Result<(), PlannerError> {
        if condition {
            Ok(())
        } else {
            self.fail(PlannerError::InvalidState(message))
        }
    }
    fn fail<T>(&mut self, error: PlannerError) -> Result<T, PlannerError> {
        self.faulted = true;
        Err(error)
    }
}

fn response_ids(response: &PlannerResponse) -> (&str, &str) {
    match response {
        PlannerResponse::Ready(value) => (&value.request_id, &value.session_id),
        PlannerResponse::Suggestion(value) => (&value.request_id, &value.session_id),
        PlannerResponse::Acknowledged(value) => (&value.request_id, &value.session_id),
        PlannerResponse::SearchComplete(value) => (&value.request_id, &value.session_id),
        PlannerResponse::RestoreComplete(value) => (&value.request_id, &value.session_id),
        PlannerResponse::Error(value) => (&value.request_id, &value.session_id),
    }
}

fn response_op(response: &PlannerResponse) -> &'static str {
    match response {
        PlannerResponse::Ready(_) => "ready",
        PlannerResponse::Suggestion(_) => "suggestion",
        PlannerResponse::Acknowledged(_) => "acknowledged",
        PlannerResponse::SearchComplete(_) => "search_complete",
        PlannerResponse::RestoreComplete(_) => "restore_complete",
        PlannerResponse::Error(_) => "error",
    }
}

/// Native-owned input to one bounded SciPy QMC materialization.
#[derive(Clone, Debug, PartialEq)]
pub struct QmcMaterializationRequest {
    pub sampler: QmcSampler,
    pub samples: usize,
    pub dimensions: usize,
    /// Canonical nonnegative decimal seed, preserving Python's arbitrary-size integer.
    pub seed: Option<String>,
    pub scramble: bool,
    pub optimization: Option<aiperf_core::planner_protocol::qmc::QmcOptimization>,
}

/// Unit-cube rows returned by SciPy plus the exact helper identity used.
#[derive(Clone, Debug, PartialEq)]
pub struct QmcMaterialization {
    pub rows: Vec<Vec<f64>>,
    pub build_identity: String,
    pub dependencies: BTreeMap<String, String>,
    pub digest: String,
    pub mode: aiperf_core::planner_protocol::qmc::QmcGenerationMode,
}

/// Launch the installed one-shot SciPy QMC helper through the same fixed
/// sibling interpreter and hostile-process supervision as planner/v2.
pub async fn launch_installed_qmc_helper() -> Result<PlannerSession, PlannerError> {
    let (invocation, command) = installed_qmc_helper_command()?;
    launch_helper(&invocation, command).await
}

/// Resolve the installed QMC helper off `current_exe()` and build the exact
/// command `launch_installed_qmc_helper` spawns, BLAS pins included.
fn installed_qmc_helper_command() -> Result<(ModuleInvocation, Command), PlannerError> {
    let executable = std::env::current_exe().map_err(PlannerError::CurrentExecutable)?;
    let invocation =
        sibling_module_invocation(&executable, sibling_python_name(), QMC_SHIM_MODULE)?;
    let command = qmc_helper_command(&invocation, std::env::vars_os());
    Ok((invocation, command))
}

/// Materialize a complete unit-cube design through one bounded SciPy helper.
///
/// This is intentionally one-shot: the helper owns no AIPerf session, graph,
/// artifact, or result state. Native callers map the returned rows into their
/// validated static plan.
pub async fn materialize_qmc(
    request: QmcMaterializationRequest,
) -> Result<QmcMaterialization, PlannerError> {
    let mut session = launch_installed_qmc_helper().await?;
    let request_id = format!(
        "qmc-{}",
        blake3::hash(
            format!(
                "{:?}:{}:{}:{:?}:{}:{:?}",
                request.sampler,
                request.samples,
                request.dimensions,
                request.seed,
                request.scramble,
                request.optimization
            )
            .as_bytes(),
        )
    );
    let protocol_request = QmcRequest {
        protocol_version: QMC_PROTOCOL_VERSION,
        op: QmcRequestOp::Sample,
        request_id,
        sampler: request.sampler,
        samples: request.samples,
        dimensions: request.dimensions,
        seed: request.seed,
        scramble: request.scramble,
        optimization: request.optimization,
    };
    let result = materialize_qmc_session(&mut session, protocol_request).await;
    let teardown = session.teardown().await;
    match (result, teardown) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
    }
}

async fn materialize_qmc_session(
    session: &mut PlannerSession,
    request: QmcRequest,
) -> Result<QmcMaterialization, PlannerError> {
    validate_qmc_request(&request).map_err(PlannerError::QmcProtocol)?;
    let request_id = request.request_id.clone();
    let frame = encode_qmc_request(&request).map_err(PlannerError::QmcProtocol)?;
    timeout(CONTROL_TIMEOUT, session.send_frame(&frame))
        .await
        .map_err(|_| PlannerError::Timeout("QMC request write"))??;

    let ready = match read_qmc_response(session).await? {
        QmcResponse::Ready(value) => value,
        QmcResponse::Error(value) => return Err(PlannerError::Helper(value.code)),
        response => {
            return Err(PlannerError::UnexpectedResponse(
                "qmc ready",
                qmc_response_op(&response),
            ));
        }
    };
    if ready.request_id != request_id {
        return Err(PlannerError::Correlation);
    }

    let mut rows = vec![vec![0.0; request.dimensions]; request.samples];
    let mut expected_offset = 0;
    let mut expected_dimension = 0;
    let mut active_count = None;
    let complete = loop {
        match read_qmc_response(session).await? {
            QmcResponse::Rows(chunk) => {
                let width = chunk.width;
                let dimension_offset = chunk.dimension_offset;
                let same_batch_count =
                    active_count.is_none_or(|expected_count| expected_count == chunk.count);
                if chunk.request_id != request_id
                    || chunk.offset != expected_offset
                    || chunk.count != chunk.rows.len()
                    || chunk.count == 0
                    || expected_offset
                        .checked_add(chunk.count)
                        .is_none_or(|end| end > request.samples)
                    || width == 0
                    || dimension_offset
                        .checked_add(width)
                        .is_none_or(|end| end > request.dimensions)
                    || dimension_offset != expected_dimension
                    || !same_batch_count
                    || chunk.rows.iter().any(|row| row.len() != width)
                {
                    return Err(PlannerError::QmcProtocol(
                        aiperf_core::planner_protocol::qmc::QmcProtocolError::InvalidResponse(
                            "QMC rows are unordered, oversized, or have the wrong width",
                        ),
                    ));
                }
                active_count.get_or_insert(chunk.count);
                for (row_index, row) in chunk.rows.into_iter().enumerate() {
                    rows[chunk.offset + row_index][dimension_offset..dimension_offset + width]
                        .copy_from_slice(&row);
                }
                expected_dimension = dimension_offset + width;
                if expected_dimension == request.dimensions {
                    expected_offset += chunk.count;
                    expected_dimension = 0;
                    active_count = None;
                }
            }
            QmcResponse::Complete(value) => {
                if value.request_id != request_id {
                    return Err(PlannerError::Correlation);
                }
                break value;
            }
            QmcResponse::Error(value) => return Err(PlannerError::Helper(value.code)),
            response => {
                return Err(PlannerError::UnexpectedResponse(
                    "qmc rows or complete",
                    qmc_response_op(&response),
                ));
            }
        }
    };
    if complete.count != request.samples
        || expected_offset != request.samples
        || expected_dimension != 0
    {
        return Err(PlannerError::QmcProtocol(
            aiperf_core::planner_protocol::qmc::QmcProtocolError::InvalidResponse(
                "terminal QMC count does not match ordered rows",
            ),
        ));
    }
    let expected_mode = match request.sampler {
        QmcSampler::Sobol if request.samples.is_power_of_two() => {
            aiperf_core::planner_protocol::qmc::QmcGenerationMode::RandomBase2
        }
        _ => aiperf_core::planner_protocol::qmc::QmcGenerationMode::Random,
    };
    if complete.mode != expected_mode || complete.digest != digest_rows(&rows) {
        return Err(PlannerError::QmcProtocol(
            aiperf_core::planner_protocol::qmc::QmcProtocolError::InvalidResponse(
                "terminal QMC mode or digest does not match rows",
            ),
        ));
    }
    Ok(QmcMaterialization {
        rows,
        build_identity: ready.build_identity,
        dependencies: ready.dependencies,
        digest: complete.digest,
        mode: complete.mode,
    })
}

async fn read_qmc_response(session: &mut PlannerSession) -> Result<QmcResponse, PlannerError> {
    let frame = timeout(CONTROL_TIMEOUT, session.read_frame())
        .await
        .map_err(|_| PlannerError::Timeout("QMC response read"))??;
    decode_qmc_response(&frame).map_err(PlannerError::QmcProtocol)
}

fn qmc_response_op(response: &QmcResponse) -> &'static str {
    match response {
        QmcResponse::Ready(_) => "ready",
        QmcResponse::Rows(_) => "rows",
        QmcResponse::Complete(_) => "complete",
        QmcResponse::Error(_) => "error",
    }
}

/// Resolve the private planner module through the interpreter next to `aiperf`.
fn installed_helper_invocation() -> Result<ModuleInvocation, PlannerError> {
    let executable = std::env::current_exe().map_err(PlannerError::CurrentExecutable)?;
    sibling_module_invocation(&executable, sibling_python_name(), PLANNER_SHIM_MODULE)
}

/// Launch the installed private helper module with a sanitized environment.
pub async fn launch_installed_helper() -> Result<PlannerSession, PlannerError> {
    let invocation = installed_helper_invocation()?;
    launch_helper(
        &invocation,
        helper_command(
            &invocation,
            sanitized_helper_environment(std::env::vars_os()),
        ),
    )
    .await
}

async fn launch_helper(
    invocation: &ModuleInvocation,
    mut command: Command,
) -> Result<PlannerSession, PlannerError> {
    let mut child = command.spawn().map_err(|error| PlannerError::Spawn {
        interpreter: invocation.interpreter.clone(),
        module: invocation.module,
        error,
    })?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or(PlannerError::MissingPipe("stderr"))?;
    let retained_diagnostic = Arc::new(Mutex::new(Vec::new()));
    tokio::spawn(async move {
        let mut buffer = [0_u8; 4096];
        while let Ok(bytes) = stderr.read(&mut buffer).await {
            if bytes == 0 {
                break;
            }
            let mut retained = retained_diagnostic
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if retained.is_empty() {
                let message = b"planner helper emitted redacted stderr";
                retained
                    .extend_from_slice(&message[..message.len().min(MAX_STDERR_DIAGNOSTIC_BYTES)]);
            }
        }
    });
    Ok(PlannerSession {
        stdin: child
            .stdin
            .take()
            .ok_or(PlannerError::MissingPipe("stdin"))?,
        stdout: BufReader::new(
            child
                .stdout
                .take()
                .ok_or(PlannerError::MissingPipe("stdout"))?,
        ),
        child,
    })
}

fn helper_command(
    invocation: &ModuleInvocation,
    environment: BTreeMap<OsString, OsString>,
) -> Command {
    let mut command = Command::new(&invocation.interpreter);
    command
        .arg("-I")
        .arg("-m")
        .arg(invocation.module)
        .env_clear()
        .envs(environment)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    configure_helper_process_group(&mut command);
    command
}

#[cfg(unix)]
fn configure_helper_process_group(command: &mut Command) {
    // SAFETY: this runs in the child between fork and exec and only invokes
    // async-signal-safe `setpgid` to create a dedicated helper process group.
    unsafe {
        command.pre_exec(|| {
            if libc::setpgid(0, 0) == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error())
            }
        });
    }
}

#[cfg(not(unix))]
fn configure_helper_process_group(_command: &mut Command) {}

#[cfg(windows)]
const fn sibling_python_name() -> &'static str {
    "python.exe"
}

#[cfg(not(windows))]
const fn sibling_python_name() -> &'static str {
    "python"
}

fn sibling_module_invocation(
    aiperf_executable: &Path,
    python_name: &str,
    module: &'static str,
) -> Result<ModuleInvocation, PlannerError> {
    if !aiperf_executable.is_absolute() {
        return Err(PlannerError::RelativeExecutable);
    }
    let parent = aiperf_executable
        .parent()
        .ok_or(PlannerError::MissingParent)?;
    Ok(ModuleInvocation {
        interpreter: parent.join(python_name),
        module,
    })
}

/// Map a helper policy rejection to a native error. The shim-owned
/// `candidate_generation_failed` code carries a fixed-shape diagnostic with
/// no reported values or keys, so its message is safe to surface; every other
/// helper rejection stays redacted to its stable code.
fn helper_error(error: PlannerErrorResponse) -> PlannerError {
    match error.code.as_str() {
        "candidate_generation_failed" => PlannerError::CandidateGeneration(error.message),
        _ => PlannerError::Helper(error.code),
    }
}

/// Native planner supervision failure.
#[derive(Debug, thiserror::Error)]
pub enum PlannerError {
    /// A durable journal could not be opened, appended, or fsynced.
    #[error("planner journal I/O failure: {0}")]
    JournalIo(std::io::Error),
    /// A durable journal record was not valid closed JSON.
    #[error("planner journal decode failure: {0}")]
    JournalDecode(serde_json::Error),
    /// A native journal event could not be canonicalized.
    #[error("planner journal encode failure: {0}")]
    JournalEncode(serde_json::Error),
    /// Sequence or checksum validation failed while reopening a journal.
    #[error("planner journal is corrupt")]
    JournalCorrupt,
    /// A journal descriptor did not reference a regular file.
    #[error("planner journal must be a regular file")]
    JournalNotRegular,
    /// A journal record exceeded the fixed native recovery bound.
    #[error("planner journal record exceeds the 1048576-byte limit")]
    JournalTooLarge,
    /// The helper emitted malformed or unsupported protocol JSON.
    #[error("planner protocol fault: {0}")]
    Protocol(#[from] aiperf_core::planner_protocol::ProtocolError),
    /// The one-shot SciPy QMC helper emitted malformed or unsupported JSON.
    #[error("QMC protocol fault: {0}")]
    QmcProtocol(#[from] aiperf_core::planner_protocol::qmc::QmcProtocolError),
    /// A helper policy rejection, with its stable redacted code.
    #[error("planner helper rejected the request: {0}")]
    Helper(String),
    /// A helper candidate-generation refusal, with the shim's bounded
    /// fixed-shape diagnostic (native-supplied identifiers only).
    #[error("planner helper could not generate a candidate: {0}")]
    CandidateGeneration(String),
    /// A response did not correspond to the request or session Rust issued.
    #[error("planner response request_id or session_id did not match the active request")]
    Correlation,
    /// A valid protocol response was not legal in the current state.
    #[error("planner expected {0}, received {1}")]
    UnexpectedResponse(&'static str, &'static str),
    /// The native control plane attempted an invalid session transition.
    #[error("invalid planner session state: {0}")]
    InvalidState(&'static str),
    /// A helper control operation exceeded its fixed deadline.
    #[error("planner helper timed out waiting for {0}")]
    Timeout(&'static str),
    #[error("could not read planner response: {0}")]
    Read(std::io::Error),
    #[error("private planner helper closed stdout before a complete response")]
    UnexpectedEof,
    /// A request exceeds the fixed planner frame bound.
    #[error("planner request frame has {0} bytes, exceeding the 1048576-byte limit")]
    FrameTooLarge(usize),
    /// A request would be split into multiple newline-delimited protocol frames.
    #[error("planner request frame contains an embedded newline")]
    EmbeddedNewline,
    /// Writing a request to the helper failed.
    #[error("could not write planner request: {0}")]
    Write(std::io::Error),
    /// Waiting for the helper process failed.
    #[error("could not wait for private planner helper: {0}")]
    Wait(std::io::Error),
    /// The helper process did not expose a process identifier for teardown.
    #[error("private planner helper did not expose a process identifier")]
    MissingChildPid,
    /// Signalling the private helper process group failed.
    #[error("could not signal private planner helper process group: {0}")]
    Signal(std::io::Error),
    /// A required helper stdio pipe was unavailable after spawn.
    #[error("private planner helper did not provide {0}")]
    MissingPipe(&'static str),
    /// The fixed-interpreter private helper module could not start.
    #[error(
        "could not start private planner helper {interpreter} -I -m {module}: {error}",
        interpreter = interpreter.display()
    )]
    Spawn {
        interpreter: PathBuf,
        module: &'static str,
        error: std::io::Error,
    },
    /// The running native executable could not be resolved.
    #[error("could not resolve the running native executable: {0}")]
    CurrentExecutable(std::io::Error),
    /// The native executable must be resolved before helper discovery.
    #[error("native executable path must be absolute")]
    RelativeExecutable,
    /// The native executable path did not name a location with a parent directory.
    #[error("native executable path has no parent directory")]
    MissingParent,
}

/// Build the fixed helper environment from only required locale and temporary-directory values.
pub fn sanitized_helper_environment(
    parent: impl IntoIterator<Item = (OsString, OsString)>,
) -> BTreeMap<OsString, OsString> {
    parent
        .into_iter()
        .filter(|(key, _)| {
            matches!(
                key.to_str(),
                Some("LANG" | "LC_ALL" | "LC_CTYPE" | "TMPDIR")
            )
        })
        .collect()
}

/// BLAS and OpenMP thread-pool variables the QMC helper pins to one thread.
///
/// Covers OpenBLAS, OpenMP, Intel MKL, Apple Accelerate (vecLib) and BLIS so no
/// supported numpy/SciPy build starts a parallel BLAS pool.
const QMC_BLAS_THREAD_VARIABLES: [&str; 5] = [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
];

// QMC needs no parallel BLAS pool. Its helper inherits the materializer's data
// limit, and one buffer pool per host CPU can exhaust that limit on large nodes
// during SciPy import, before numerical materialization can return a frame.
// The pins are applied after environment isolation, so operator-set values
// never reach the child.
fn qmc_helper_command(
    invocation: &ModuleInvocation,
    parent: impl IntoIterator<Item = (OsString, OsString)>,
) -> Command {
    let mut environment = sanitized_helper_environment(parent);
    for key in QMC_BLAS_THREAD_VARIABLES {
        environment.insert(OsString::from(key), OsString::from("1"));
    }
    helper_command(invocation, environment)
}

#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod integration_support;

#[cfg(test)]
mod tests {
    use std::ffi::{OsStr, OsString};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::process::Stdio;

    #[cfg(unix)]
    use super::QmcMaterialization;
    use super::{
        AskResponse, JournalEvent, PLANNER_SHIM_MODULE, PlannerClient, PlannerError,
        PlannerJournal, PlannerSession, sanitized_helper_environment, sibling_module_invocation,
    };
    #[cfg(unix)]
    use aiperf_core::planner_protocol::qmc::{
        QMC_PROTOCOL_VERSION, QmcGenerationMode, QmcOptimization, QmcRequest, QmcRequestOp,
        QmcSampler,
    };
    use aiperf_core::planner_protocol::{
        AskRequest, InitRequest, Objective, ObjectiveDirection, ObservationSchema, ObservationStat,
        PROTOCOL_VERSION, PlannerRequest,
    };
    use tokio::io::BufReader;
    use tokio::process::Command;

    #[test]
    fn qmc_helper_caps_only_its_blas_pools_after_environment_isolation() {
        let parent = [
            ("LANG", "C.UTF-8"),
            ("TMPDIR", "/owned-tmp"),
            ("OPENBLAS_NUM_THREADS", "192"),
            ("OMP_NUM_THREADS", "96"),
            ("MKL_NUM_THREADS", "64"),
            ("VECLIB_MAXIMUM_THREADS", "32"),
            ("BLIS_NUM_THREADS", "16"),
            ("PATH", "/host-tools"),
            ("PYTHONPATH", "/host-packages"),
            ("AWS_SESSION_TOKEN", "private-canary"),
        ]
        .map(|(key, value)| (OsString::from(key), OsString::from(value)));
        let shared = sanitized_helper_environment(parent.clone());
        assert_eq!(shared.len(), 2);
        for key in super::QMC_BLAS_THREAD_VARIABLES {
            assert!(!shared.contains_key(OsStr::new(key)));
        }
        let invocation = super::ModuleInvocation {
            interpreter: PathBuf::from("/owned/python"),
            module: super::QMC_SHIM_MODULE,
        };
        // Assert on the command `qmc_helper_command` builds from a hostile parent
        // environment; `installed_qmc_launch_command_pins_blas_pools` covers the
        // launch path that feeds it the real parent environment.
        let command = super::qmc_helper_command(&invocation, parent);
        let actual = command
            .as_std()
            .get_envs()
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(actual.len(), 7);
        assert_eq!(
            actual.get(OsStr::new("LANG")),
            Some(&Some(OsStr::new("C.UTF-8")))
        );
        assert_eq!(
            actual.get(OsStr::new("TMPDIR")),
            Some(&Some(OsStr::new("/owned-tmp")))
        );
        for key in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "BLIS_NUM_THREADS",
        ] {
            assert_eq!(
                actual.get(OsStr::new(key)),
                Some(&Some(OsStr::new("1"))),
                "{key} must be pinned to one thread"
            );
        }
        for key in ["PATH", "PYTHONPATH", "AWS_SESSION_TOKEN"] {
            assert!(!actual.contains_key(OsStr::new(key)), "{key} must not leak");
        }
    }

    #[test]
    fn installed_qmc_launch_command_pins_blas_pools() {
        // `launch_installed_qmc_helper` spawns exactly this command. Resolution
        // is path math off `current_exe()`, so no interpreter or process-env
        // mutation is needed: the pins must hold whatever the parent has.
        let (invocation, command) =
            super::installed_qmc_helper_command().expect("installed QMC helper command");
        assert_eq!(invocation.module, super::QMC_SHIM_MODULE);
        let actual = command
            .as_std()
            .get_envs()
            .collect::<std::collections::BTreeMap<_, _>>();
        for key in super::QMC_BLAS_THREAD_VARIABLES {
            assert_eq!(
                actual.get(OsStr::new(key)),
                Some(&Some(OsStr::new("1"))),
                "{key} must be pinned to one thread on the launch path"
            );
        }
    }

    fn test_contract_event() -> JournalEvent {
        JournalEvent::SessionContractPersisted {
            resume_fingerprint: "test-fingerprint".into(),
            planner: "optuna".into(),
            planner_config: std::collections::BTreeMap::new(),
            seed: 42,
            dimensions: Vec::new(),
            observation_schema: aiperf_core::planner_protocol::ObservationSchema {
                objectives: Vec::new(),
                constraints: Vec::new(),
            },
        }
    }

    fn append_test_contract(journal: &mut PlannerJournal) {
        journal
            .append(test_contract_event())
            .expect("durable resolved session contract");
    }

    fn test_init_request() -> InitRequest {
        InitRequest {
            protocol_version: PROTOCOL_VERSION,
            request_id: String::new(),
            session_id: String::new(),
            planner: "optuna".into(),
            planner_config: std::collections::BTreeMap::new(),
            seed: 42,
            dimensions: Vec::new(),
            observation_schema: ObservationSchema {
                objectives: vec![Objective {
                    name: "latency:avg".into(),
                    metric: "latency".into(),
                    stat: ObservationStat::Avg,
                    direction: ObjectiveDirection::Minimize,
                    threshold: None,
                }],
                constraints: Vec::new(),
            },
        }
    }

    fn scripted_planner_client(script: &str) -> PlannerClient {
        let mut command = Command::new("python3");
        command
            .arg("-c")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        super::configure_helper_process_group(&mut command);
        let mut child = command.spawn().expect("spawn scripted planner helper");
        let stdin = child.stdin.take().expect("helper stdin");
        let stdout = child.stdout.take().expect("helper stdout");
        PlannerClient::new(
            PlannerSession {
                child,
                stdin,
                stdout: BufReader::new(stdout),
            },
            "session-1".into(),
        )
    }

    #[tokio::test]
    async fn pending_suggestion_is_pruned_before_orderly_cleanup() {
        let mut client = scripted_planner_client(
            r#"import json, sys
def receive():
    return json.loads(sys.stdin.readline())
def send(op, request, **fields):
    print(json.dumps({"op": op, "protocol_version": 2, "request_id": request["request_id"], "session_id": request["session_id"], **fields}), flush=True)
request = receive()
assert request["op"] == "init"
send("ready", request, build_identity="fixture", dependencies={})
request = receive()
assert request["op"] == "ask"
send("suggestion", request, trial_id=request["trial_id"], parameters={})
request = receive()
assert request["op"] == "tell"
assert request["trial_id"] == "trial-1"
assert request["state"] == "pruned"
send("acknowledged", request, trial_id=request["trial_id"])
request = receive()
assert request["op"] == "shutdown"
send("acknowledged", request, trial_id=None)
"#,
        );
        client
            .initialize(test_init_request())
            .await
            .expect("initialize fixture planner");
        assert!(matches!(
            client.ask("trial-1".into()).await,
            Ok(AskResponse::Suggestion(_))
        ));

        client
            .prune_pending_trial()
            .await
            .expect("settle pending fixture suggestion");
        client.cleanup().await.expect("orderly cleanup");
        assert!(
            client
                .session
                .child
                .try_wait()
                .expect("inspect helper")
                .is_some(),
            "cleanup must reap the helper"
        );
    }

    #[tokio::test]
    async fn cleanup_reaps_the_helper_and_reports_shutdown_failure() {
        let mut client = scripted_planner_client(
            r#"import json, sys
def receive():
    return json.loads(sys.stdin.readline())
def send(op, request, **fields):
    print(json.dumps({"op": op, "protocol_version": 2, "request_id": request["request_id"], "session_id": request["session_id"], **fields}), flush=True)
request = receive()
send("ready", request, build_identity="fixture", dependencies={})
request = receive()
assert request["op"] == "shutdown"
send("error", request, code="shutdown_failed", message="fixture failure")
"#,
        );
        client
            .initialize(test_init_request())
            .await
            .expect("initialize fixture planner");

        assert!(matches!(
            client.cleanup().await,
            Err(PlannerError::Helper(code)) if code == "shutdown_failed"
        ));
        assert!(
            client
                .session
                .child
                .try_wait()
                .expect("inspect helper")
                .is_some(),
            "cleanup must reap after shutdown failure"
        );
    }

    #[tokio::test]
    async fn ask_surfaces_the_candidate_generation_diagnostic() {
        let mut client = scripted_planner_client(
            r#"import json, sys
def receive():
    return json.loads(sys.stdin.readline())
def send(op, request, **fields):
    print(json.dumps({"op": op, "protocol_version": 2, "request_id": request["request_id"], "session_id": request["session_id"], **fields}), flush=True)
request = receive()
send("ready", request, build_identity="fixture", dependencies={})
request = receive()
assert request["op"] == "ask"
send("error", request, code="candidate_generation_failed", message="candidate generation refused: no completed trial reported finite values for every constraint")
"#,
        );
        client
            .initialize(test_init_request())
            .await
            .expect("initialize fixture planner");

        assert!(matches!(
            client.ask("trial-1".into()).await,
            Err(PlannerError::CandidateGeneration(message))
                if message.contains("no completed trial reported finite values")
        ));
    }

    #[tokio::test]
    async fn ask_keeps_other_helper_rejections_redacted_to_the_code() {
        let mut client = scripted_planner_client(
            r#"import json, sys
def receive():
    return json.loads(sys.stdin.readline())
def send(op, request, **fields):
    print(json.dumps({"op": op, "protocol_version": 2, "request_id": request["request_id"], "session_id": request["session_id"], **fields}), flush=True)
request = receive()
send("ready", request, build_identity="fixture", dependencies={})
request = receive()
assert request["op"] == "ask"
send("error", request, code="invalid_state", message="untrusted helper text")
"#,
        );
        client
            .initialize(test_init_request())
            .await
            .expect("initialize fixture planner");

        assert!(matches!(
            client.ask("trial-1".into()).await,
            Err(PlannerError::Helper(code)) if code == "invalid_state"
        ));
    }

    #[test]
    fn helper_module_uses_the_fixed_unix_sibling_interpreter() {
        assert_eq!(
            sibling_module_invocation(
                Path::new("/opt/aiperf/bin/aiperf"),
                "python",
                PLANNER_SHIM_MODULE,
            )
            .expect("a native executable has a fixed sibling interpreter"),
            super::ModuleInvocation {
                interpreter: PathBuf::from("/opt/aiperf/bin/python"),
                module: PLANNER_SHIM_MODULE,
            }
        );
    }

    #[test]
    fn helper_module_uses_the_fixed_windows_sibling_interpreter() {
        assert_eq!(
            sibling_module_invocation(
                Path::new("/opt/aiperf/Scripts/aiperf.exe"),
                "python.exe",
                PLANNER_SHIM_MODULE,
            )
            .expect("a native executable has a fixed sibling interpreter"),
            super::ModuleInvocation {
                interpreter: PathBuf::from("/opt/aiperf/Scripts/python.exe"),
                module: PLANNER_SHIM_MODULE,
            }
        );
    }

    #[test]
    fn relative_native_binary_is_rejected_before_sibling_interpreter_resolution() {
        assert!(
            sibling_module_invocation(Path::new("aiperf"), "python", PLANNER_SHIM_MODULE).is_err()
        );
    }

    #[test]
    fn helper_environment_drops_python_and_authoring_authority() {
        let environment = sanitized_helper_environment([
            (OsString::from("LANG"), OsString::from("C.UTF-8")),
            (
                OsString::from("PYTHONPATH"),
                OsString::from("/host/injection"),
            ),
            (OsString::from("PYTHONHOME"), OsString::from("/host/python")),
            (
                OsString::from("AIPERF_EXEC_BIN"),
                OsString::from("/host/aiperf"),
            ),
        ]);

        assert_eq!(
            environment.get(OsStr::new("LANG")),
            Some(&OsString::from("C.UTF-8"))
        );
        assert!(!environment.contains_key(OsStr::new("PYTHONPATH")));
        assert!(!environment.contains_key(OsStr::new("PYTHONHOME")));
        assert!(!environment.contains_key(OsStr::new("AIPERF_EXEC_BIN")));
    }

    #[tokio::test]
    async fn transport_fault_latches_the_client_against_reuse() {
        let mut command = Command::new("python3");
        command
            .arg("-c")
            .arg("import sys; sys.stdin.readline(); sys.stdout.close()")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = command.spawn().expect("spawn transport fault helper");
        let stdin = child.stdin.take().expect("helper stdin");
        let stdout = child.stdout.take().expect("helper stdout");
        let session = PlannerSession {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };
        let mut client = PlannerClient::new(session, "session-1".into());
        let request = |request_id: &str| {
            PlannerRequest::Ask(AskRequest {
                protocol_version: PROTOCOL_VERSION,
                request_id: request_id.into(),
                session_id: "session-1".into(),
                trial_id: "trial-1".into(),
            })
        };

        assert!(matches!(
            client.exchange(request("request-1"), "request-1").await,
            Err(PlannerError::UnexpectedEof)
        ));
        assert!(matches!(
            client.exchange(request("request-2"), "request-2").await,
            Err(PlannerError::InvalidState(
                "planner protocol fault is latched"
            ))
        ));
        client.teardown().await.expect("reap fault helper");
    }

    #[tokio::test]
    async fn isolated_helper_module_ignores_hostile_working_directory_and_user_site() {
        let directory = tempfile::tempdir().expect("temporary Python fixture directory");
        let venv = directory.path().join("venv");
        let bootstrap_python = if cfg!(windows) { "python" } else { "python3" };
        // The fixture needs an isolated interpreter and site-packages, not pip.
        // Avoid ensurepip so minimal CI Python installations can create it.
        let bootstrap = std::process::Command::new(bootstrap_python)
            .arg("-m")
            .arg("venv")
            .arg("--without-pip")
            .arg(&venv)
            .output()
            .expect("Python is available for planner isolation tests");
        assert!(
            bootstrap.status.success(),
            "could not create the planner test venv: stdout={} stderr={}",
            String::from_utf8_lossy(&bootstrap.stdout),
            String::from_utf8_lossy(&bootstrap.stderr)
        );

        let interpreter = if cfg!(windows) {
            venv.join("Scripts/python.exe")
        } else {
            venv.join("bin/python")
        };
        let site_packages = std::process::Command::new(&interpreter)
            .arg("-c")
            .arg("import site; print(site.getsitepackages()[0])")
            .output()
            .expect("query venv site-packages");
        assert!(site_packages.status.success());
        let site_packages = PathBuf::from(
            String::from_utf8(site_packages.stdout)
                .expect("site-packages is UTF-8")
                .trim(),
        );
        let trusted_package = site_packages.join("aiperf");
        std::fs::create_dir_all(&trusted_package).expect("create trusted package");
        std::fs::write(trusted_package.join("__init__.py"), "")
            .expect("write trusted package marker");
        std::fs::write(
            trusted_package.join("planner_shim.py"),
            "print('trusted-planner-shim')\n",
        )
        .expect("write trusted planner module");

        let hostile_cwd = directory.path().join("hostile-cwd");
        let hostile_package = hostile_cwd.join("aiperf");
        std::fs::create_dir_all(&hostile_package).expect("create hostile CWD package");
        std::fs::write(hostile_package.join("__init__.py"), "")
            .expect("write hostile CWD package marker");
        std::fs::write(
            hostile_package.join("planner_shim.py"),
            "print('HIJACKED-FROM-CWD')\n",
        )
        .expect("write hostile CWD planner module");

        let hostile_user_base = directory.path().join("hostile-user-base");
        let user_site = std::process::Command::new(&interpreter)
            .env("PYTHONUSERBASE", &hostile_user_base)
            .arg("-c")
            .arg("import site; print(site.getusersitepackages())")
            .output()
            .expect("query hostile user site");
        assert!(user_site.status.success());
        let user_package = PathBuf::from(
            String::from_utf8(user_site.stdout)
                .expect("user site is UTF-8")
                .trim(),
        )
        .join("aiperf");
        std::fs::create_dir_all(&user_package).expect("create hostile user-site package");
        std::fs::write(user_package.join("__init__.py"), "")
            .expect("write hostile user-site package marker");
        std::fs::write(
            user_package.join("planner_shim.py"),
            "print('HIJACKED-FROM-USER-SITE')\n",
        )
        .expect("write hostile user-site planner module");

        let invocation = super::ModuleInvocation {
            interpreter,
            module: PLANNER_SHIM_MODULE,
        };
        let mut environment = std::collections::BTreeMap::new();
        environment.insert(
            OsString::from("PYTHONUSERBASE"),
            hostile_user_base.into_os_string(),
        );
        let output = super::helper_command(&invocation, environment)
            .current_dir(hostile_cwd)
            .output()
            .await
            .expect("launch planner module through the production command builder");

        assert!(output.status.success());
        let stdout = String::from_utf8(output.stdout).expect("planner output is UTF-8");
        assert_eq!(stdout.trim(), "trusted-planner-shim");
        assert!(!stdout.contains("HIJACKED"));
    }

    #[cfg(unix)]
    #[tokio::test]
    #[ignore = "requires AIPERF_TEST_PYTHON pointing at the pinned SciPy environment"]
    async fn real_qmc_shim_matches_pinned_scipy_vectors() {
        let python = std::env::var_os("AIPERF_TEST_PYTHON")
            .expect("set AIPERF_TEST_PYTHON to the pinned SciPy interpreter");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/aiperf/qmc_shim.py")
            .canonicalize()
            .expect("resolve the checked-out QMC shim");

        let cases = [
            (
                "sobol-plain",
                QmcRequest {
                    protocol_version: QMC_PROTOCOL_VERSION,
                    op: QmcRequestOp::Sample,
                    request_id: "sobol-plain".into(),
                    sampler: QmcSampler::Sobol,
                    samples: 4,
                    dimensions: 2,
                    seed: Some("7".into()),
                    scramble: false,
                    optimization: None,
                },
                vec![
                    vec![0.0, 0.0],
                    vec![0.5, 0.5],
                    vec![0.75, 0.25],
                    vec![0.25, 0.75],
                ],
                "blake3:a32ab813a14da90cb142590c4e1c5c110f3854e44ec619c2ed7caa3ca35707d1",
                QmcGenerationMode::RandomBase2,
            ),
            (
                "sobol-scrambled",
                QmcRequest {
                    protocol_version: QMC_PROTOCOL_VERSION,
                    op: QmcRequestOp::Sample,
                    request_id: "sobol-scrambled".into(),
                    sampler: QmcSampler::Sobol,
                    samples: 4,
                    dimensions: 2,
                    seed: Some("7".into()),
                    scramble: true,
                    optimization: None,
                },
                vec![
                    vec![0.5792599907144904, 0.7402846803888679],
                    vec![0.04158296622335911, 0.0006920695304870605],
                    vec![0.478844853118062, 0.7752583613619208],
                    vec![0.8924996918067336, 0.4837839603424072],
                ],
                "blake3:5c0843e6e347447d9da45d938fe11ea7b09ddbd6658b0508d0903947b9f2cc42",
                QmcGenerationMode::RandomBase2,
            ),
            (
                "lhs-none",
                QmcRequest {
                    protocol_version: QMC_PROTOCOL_VERSION,
                    op: QmcRequestOp::Sample,
                    request_id: "lhs-none".into(),
                    sampler: QmcSampler::LatinHypercube,
                    samples: 4,
                    dimensions: 2,
                    seed: Some("7".into()),
                    scramble: true,
                    optimization: None,
                },
                vec![
                    vec![0.09372613334883326, 0.27569654975760616],
                    vec![0.8060785774387016, 0.693698202502352],
                    vec![0.42495842877219364, 0.031611638650934526],
                    vec![0.7486836738586063, 0.7946928954043084],
                ],
                "blake3:dab447f3e117d62e3314a169e7264dcc20ccbc0d642cd89006d4baed34897e51",
                QmcGenerationMode::Random,
            ),
            (
                "lhs-random-cd",
                QmcRequest {
                    protocol_version: QMC_PROTOCOL_VERSION,
                    op: QmcRequestOp::Sample,
                    request_id: "lhs-random-cd".into(),
                    sampler: QmcSampler::LatinHypercube,
                    samples: 4,
                    dimensions: 2,
                    seed: Some("7".into()),
                    scramble: true,
                    optimization: Some(QmcOptimization::RandomCd),
                },
                vec![
                    vec![0.09372613334883326, 0.27569654975760616],
                    vec![0.8060785774387016, 0.693698202502352],
                    vec![0.7486836738586063, 0.031611638650934526],
                    vec![0.42495842877219364, 0.7946928954043084],
                ],
                "blake3:e4b8f8068542e0e9c84b05ba403e743bed3bc2238c0d306e0aa6e1df029e1e84",
                QmcGenerationMode::Random,
            ),
            (
                "lhs-lloyd",
                QmcRequest {
                    protocol_version: QMC_PROTOCOL_VERSION,
                    op: QmcRequestOp::Sample,
                    request_id: "lhs-lloyd".into(),
                    sampler: QmcSampler::LatinHypercube,
                    samples: 4,
                    dimensions: 2,
                    seed: Some("7".into()),
                    scramble: true,
                    optimization: Some(QmcOptimization::Lloyd),
                },
                vec![
                    vec![0.41724725614946234, 0.6194054281906238],
                    vec![0.8472722378576596, 0.09145800817758731],
                    vec![0.7731021597559956, 0.5490549455824671],
                    vec![0.7029406218449037, 0.5872576928003636],
                ],
                "blake3:4ed6a63c341ce1a901394be3c275baac6a4508c6fac763d228bf2dd7383cde99",
                QmcGenerationMode::Random,
            ),
        ];

        for (name, request, expected_rows, expected_digest, expected_mode) in cases {
            let result = run_real_qmc_shim(&python, &script, request)
                .await
                .unwrap_or_else(|error| panic!("{name} failed: {error}"));
            assert_eq!(result.rows, expected_rows, "{name} rows");
            assert_eq!(result.digest, expected_digest, "{name} digest");
            assert_eq!(result.mode, expected_mode, "{name} mode");
            assert!(
                result.build_identity.starts_with("sha256:")
                    && result.build_identity.len() == "sha256:".len() + 64,
                "{name} build identity: {}",
                result.build_identity
            );
            assert_eq!(
                result.dependencies.get("scipy").map(String::as_str),
                Some("1.18.1"),
                "{name} SciPy identity"
            );
            assert!(
                result.dependencies.contains_key("numpy"),
                "{name} NumPy identity"
            );
            assert!(
                result.dependencies.contains_key("python"),
                "{name} Python identity"
            );
            assert!(
                result.dependencies.contains_key("blake3"),
                "{name} blake3 identity"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    #[ignore = "requires AIPERF_TEST_PYTHON pointing at the pinned SciPy environment"]
    async fn real_qmc_shim_accepts_nullable_seed_without_assuming_random_values() {
        let python = std::env::var_os("AIPERF_TEST_PYTHON")
            .expect("set AIPERF_TEST_PYTHON to the pinned SciPy interpreter");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/aiperf/qmc_shim.py")
            .canonicalize()
            .expect("resolve the checked-out QMC shim");
        let result = run_real_qmc_shim(
            &python,
            &script,
            QmcRequest {
                protocol_version: QMC_PROTOCOL_VERSION,
                op: QmcRequestOp::Sample,
                request_id: "nullable-seed".into(),
                sampler: QmcSampler::Sobol,
                samples: 3,
                dimensions: 2,
                seed: None,
                scramble: true,
                optimization: None,
            },
        )
        .await
        .expect("nullable seed QMC request");

        assert_eq!(result.rows.len(), 3);
        assert!(result.rows.iter().all(|row| {
            row.len() == 2
                && row
                    .iter()
                    .all(|value| value.is_finite() && (0.0..1.0).contains(value))
        }));
        assert_eq!(result.mode, QmcGenerationMode::Random);
        assert!(result.digest.starts_with("blake3:"));
        assert!(result.build_identity.starts_with("sha256:"));
        assert_eq!(
            result.dependencies.get("scipy").map(String::as_str),
            Some("1.18.1")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    #[ignore = "requires AIPERF_TEST_PYTHON pointing at the pinned SciPy environment"]
    async fn real_qmc_shim_preserves_large_seed_and_sobol_dimension_domain() {
        let python = std::env::var_os("AIPERF_TEST_PYTHON")
            .expect("set AIPERF_TEST_PYTHON to the pinned SciPy interpreter");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../src/aiperf/qmc_shim.py")
            .canonicalize()
            .expect("resolve the checked-out QMC shim");
        let result = run_real_qmc_shim(
            &python,
            &script,
            QmcRequest {
                protocol_version: QMC_PROTOCOL_VERSION,
                op: QmcRequestOp::Sample,
                request_id: "large-seed-domain".into(),
                sampler: QmcSampler::Sobol,
                samples: 1,
                dimensions: 21_201,
                seed: Some(format!("1{}", "0".repeat(100))),
                scramble: true,
                optimization: None,
            },
        )
        .await
        .expect("large-seed and full Sobol dimension request");

        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0].len(), 21_201);
        assert!(
            result.rows[0]
                .iter()
                .all(|value| value.is_finite() && (0.0..1.0).contains(value))
        );
        assert_eq!(result.mode, QmcGenerationMode::RandomBase2);
        assert_eq!(
            result.digest,
            "blake3:ecaa4a5a49242e318ce538bc5bbafc46683a5ff6afcc4b6487752ed9ca6c43ca"
        );
        assert_eq!(
            result.dependencies.get("scipy").map(String::as_str),
            Some("1.18.1")
        );
    }

    #[cfg(unix)]
    async fn run_real_qmc_shim(
        python: &std::ffi::OsStr,
        script: &Path,
        request: QmcRequest,
    ) -> Result<QmcMaterialization, PlannerError> {
        let mut command = Command::new(python);
        command
            .arg("-I")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        super::configure_helper_process_group(&mut command);
        let mut child = command.spawn().expect("spawn real QMC shim");
        let stdin = child.stdin.take().expect("QMC shim stdin");
        let stdout = child.stdout.take().expect("QMC shim stdout");
        let mut session = PlannerSession {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };
        let result = super::materialize_qmc_session(&mut session, request).await;
        let teardown = session.teardown().await;
        match (result, teardown) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    #[test]
    fn journal_is_ordered_checksummed_and_replayable() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        journal
            .append(JournalEvent::SearchCompleted {
                reason: "converged".into(),
                exit_code: 0,
            })
            .expect("durable completion");
        drop(journal);

        let (_journal, events) = PlannerJournal::open(&path).expect("valid journal reopens");
        assert_eq!(
            events,
            vec![
                test_contract_event(),
                JournalEvent::SessionInitialized {
                    planner: "optuna".into(),
                    planner_config: std::collections::BTreeMap::new(),
                    helper_identity: "test-helper".into(),
                    helper_dependencies: std::collections::BTreeMap::new(),
                },
                JournalEvent::SearchCompleted {
                    reason: "converged".into(),
                    exit_code: 0,
                }
            ]
        );
    }

    #[test]
    fn journal_reopens_the_minimal_outcome_encoding() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let trial_id = "native-adaptive-00000000";
        let parameters = std::collections::BTreeMap::from([(
            "phases.profiling.concurrency".to_owned(),
            serde_json::Value::from(3),
        )]);
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        journal
            .append(JournalEvent::AskIssued {
                trial_id: trial_id.to_owned(),
            })
            .expect("durable ask");
        journal
            .append(JournalEvent::SuggestionAccepted {
                trial_id: trial_id.to_owned(),
                parameters: parameters.clone(),
            })
            .expect("durable suggestion");
        drop(journal);

        // The minimal encoding in declaration order: the infrastructure
        // marker and the optional recovery fields are absent. Literal bytes
        // avoid depending on serde_json map ordering.
        let minimal_event = format!(
            "{{\"event\":\"outcome_recorded\",\"trial_id\":\"{trial_id}\",\"parameters\":{{\"phases.profiling.concurrency\":3}},\"state\":\"complete\",\"exit_code\":0,\"objectives\":null,\"constraint_violations\":null,\"profile_results\":[]}}"
        );
        let encoded = minimal_event.as_bytes();
        let checksum_input = format!("[5,{minimal_event}]");
        let checksum = blake3::hash(checksum_input.as_bytes());
        let record = format!(
            "{{\"sequence\":5,\"length\":{},\"event\":{},\"checksum\":\"{}\"}}\n",
            encoded.len(),
            minimal_event,
            checksum.to_hex()
        );
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open journal for minimal record")
            .write_all(record.as_bytes())
            .expect("append minimal record");

        let (_, events) = PlannerJournal::open(&path).expect("minimal journal reopens");
        assert!(matches!(
            events.last(),
            Some(JournalEvent::OutcomeRecorded {
                profile_results,
                has_infrastructure_error: false,
                ..
            }) if profile_results.is_empty()
        ));
    }

    #[cfg(unix)]
    #[test]
    fn journal_replay_and_append_stay_on_one_open_inode_after_path_replacement() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let moved = directory.path().join("moved.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        drop(journal);

        let file = std::fs::OpenOptions::new()
            .read(true)
            .append(true)
            .open(&path)
            .expect("open pinned journal inode");
        std::fs::rename(&path, &moved).expect("move opened journal entry");
        std::fs::write(&path, b"replacement must remain unchanged")
            .expect("install replacement journal entry");

        let (mut journal, replay) = PlannerJournal::from_open_file(file)
            .expect("validate journal through the pinned descriptor");
        assert_eq!(replay, vec![test_contract_event()]);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("append through the same pinned inode");
        drop(journal);

        assert_eq!(
            std::fs::read(&path).expect("read replacement entry"),
            b"replacement must remain unchanged"
        );
        let (_, replay) = PlannerJournal::open(&moved).expect("reopen original inode by new name");
        assert!(matches!(
            replay.as_slice(),
            [
                JournalEvent::SessionContractPersisted { .. },
                JournalEvent::SessionInitialized { .. }
            ]
        ));
    }

    #[test]
    fn journal_records_search_completion_for_an_abandoned_ask() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        journal
            .append(JournalEvent::AskIssued {
                trial_id: "native-trial-00000000".into(),
            })
            .expect("durable ask");
        journal
            .append(JournalEvent::SearchCompleted {
                reason: "converged".into(),
                exit_code: 0,
            })
            .expect("durable completion after abandoned ask");
    }

    #[test]
    fn journal_rejects_a_checksummed_invalid_lifecycle() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        assert!(matches!(
            journal.append(JournalEvent::AskIssued {
                trial_id: "trial-without-session".into(),
            }),
            Err(super::PlannerError::JournalCorrupt)
        ));
    }

    #[test]
    fn oversized_append_leaves_committed_journal_recoverable() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        let committed = std::fs::read(&path).expect("read committed journal");

        let oversized = JournalEvent::SessionInitialized {
            planner: "optuna".into(),
            planner_config: std::collections::BTreeMap::from([(
                "oversized".into(),
                serde_json::Value::String("x".repeat(super::MAX_JOURNAL_RECORD_BYTES)),
            )]),
            helper_identity: "test-helper".into(),
            helper_dependencies: std::collections::BTreeMap::new(),
        };
        assert!(matches!(
            journal.append(oversized),
            Err(PlannerError::JournalTooLarge)
        ));
        assert_eq!(
            std::fs::read(&path).expect("read journal after rejected append"),
            committed,
            "oversized append must fail before writing any bytes"
        );

        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("rejected append leaves lifecycle and sequence unchanged");
        drop(journal);
        let (_journal, events) = PlannerJournal::open(&path).expect("committed journal reopens");
        assert!(matches!(
            events.as_slice(),
            [
                JournalEvent::SessionContractPersisted { .. },
                JournalEvent::SessionInitialized { .. }
            ]
        ));
    }

    #[test]
    fn journal_discards_only_an_unterminated_final_record() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        drop(journal);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open journal for interrupted append")
            .write_all(
                &serde_json::to_vec(&super::JournalRecord {
                    sequence: 3,
                    length: serde_json::to_vec(&JournalEvent::SearchCompleted {
                        reason: "interrupted-before-commit".into(),
                        exit_code: 0,
                    })
                    .expect("encode interrupted event")
                    .len(),
                    event: JournalEvent::SearchCompleted {
                        reason: "interrupted-before-commit".into(),
                        exit_code: 0,
                    },
                    checksum: super::journal_checksum(
                        3,
                        &JournalEvent::SearchCompleted {
                            reason: "interrupted-before-commit".into(),
                            exit_code: 0,
                        },
                    )
                    .expect("checksum interrupted event"),
                })
                .expect("encode interrupted record"),
            )
            .expect("write complete but uncommitted record");

        let (_journal, events) = PlannerJournal::open(&path).expect("reopen after torn append");
        assert!(matches!(
            events.as_slice(),
            [
                JournalEvent::SessionContractPersisted { .. },
                JournalEvent::SessionInitialized { .. }
            ]
        ));
    }

    #[test]
    fn journal_rejects_an_unprovable_unterminated_tail() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        drop(journal);
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("open journal for malformed tail")
            .write_all(b"{\"sequence\":3")
            .expect("write malformed tail");
        assert!(matches!(
            PlannerJournal::open(&path),
            Err(super::PlannerError::JournalDecode(_))
        ));
    }

    #[test]
    fn rejected_append_leaves_the_carried_lifecycle_state_usable() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        journal
            .append(JournalEvent::AskIssued {
                trial_id: "trial-a".into(),
            })
            .expect("durable ask");
        // A suggestion for a trial that was never asked is rejected...
        assert!(matches!(
            journal.append(JournalEvent::SuggestionAccepted {
                trial_id: "trial-b".into(),
                parameters: std::collections::BTreeMap::new(),
            }),
            Err(super::PlannerError::JournalCorrupt)
        ));
        // ...and the rejected event must not have advanced the carried state:
        // the pending ask is still the one that can be answered.
        journal
            .append(JournalEvent::SuggestionAccepted {
                trial_id: "trial-a".into(),
                parameters: std::collections::BTreeMap::new(),
            })
            .expect("durable suggestion for the pending ask");
    }

    #[test]
    fn journal_rejects_events_after_terminal_completion() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let path = directory.path().join("planner.journal");
        let mut journal = PlannerJournal::create(&path).expect("exclusive journal creation");
        append_test_contract(&mut journal);
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("durable session identity");
        journal
            .append(JournalEvent::SearchCompleted {
                reason: "converged".into(),
                exit_code: 0,
            })
            .expect("durable completion");
        assert!(matches!(
            journal.append(JournalEvent::AskIssued {
                trial_id: "late-trial".into(),
            }),
            Err(super::PlannerError::JournalCorrupt)
        ));
    }
}
