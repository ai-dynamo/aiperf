// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Imported session and ATIF discovery, acquisition and parsing contracts.
//!
//! Discovery names candidate paths; acquisition snapshots their descriptor-bound
//! bytes. A direct read set does not pin source inodes across those two calls.

mod adapter_support;
mod aiperf_trajectory;
mod atif;
mod claude_code;
mod codex;
mod discovery;
mod lowering;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};
use std::path::PathBuf;

use bytes::Bytes;

use aiperf_core::config::model::dataset::{AtifAggregatedStepPolicy, RecordedAgentSourceFormat};

pub use atif::{MAX_ATIF_DEPTH, MAX_ATIF_REPLAY_BYTES, MAX_ATIF_STEPS};
pub use claude_code::parse_claude_session;
pub use codex::parse_codex_session;
pub use discovery::{
    ATIF_MAX_BYTES, detect_imported_agent_source, discover_imported_agent_read_set,
};
pub use lowering::lower_imported_agent_sessions;

/// The provider-native session format selected for an imported recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedAgentSource {
    /// Codex CLI JSONL history.
    Codex,
    /// Claude Code JSONL history.
    ClaudeCode,
    /// A native `aiperf.trajectory/1` trial directory.
    AiperfTrajectory,
    /// Harbor ATIF JSON trajectory.
    HarborAtif,
}

impl Display for ImportedAgentSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Codex => "codex",
            Self::ClaudeCode => "claude_code",
            Self::AiperfTrajectory => "aiperf_trajectory",
            Self::HarborAtif => "harbor_atif",
        })
    }
}

/// The role a selected source file plays in a session family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedSessionFamily {
    /// A top-level session file.
    Session,
    /// A direct Claude Code subagent session file.
    Subagent,
    /// A non-session payload file a source needs beside its session log (the
    /// `aiperf.trajectory/1` blob index and content-addressed payload store).
    /// Payload files are carried by the read set so distributed workers
    /// receive them, and are never parsed as session records.
    Payload,
}

/// One canonical, root-contained source file selected for import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedAgentSourceFile {
    /// Canonical absolute source path.
    pub path: PathBuf,
    /// Slash-preserving path relative to the read-set root.
    pub relative_path: PathBuf,
    /// Whether this is a main session or direct subagent session.
    pub family: ImportedSessionFamily,
}

/// The complete exact source authority for an imported session request.
///
/// Distributed controllers materialize selected files in a private scratch root, so a
/// run can retain stable source paths without retaining full session histories in RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedAgentReadSet {
    /// Canonical root used to form each selected relative path.
    pub root: PathBuf,
    /// Canonical selected file or directory path.
    pub selected_path: PathBuf,
    /// The one provider format every selected file validated against.
    pub source: ImportedAgentSource,
    /// Ordered canonical source files. Directories may select no files.
    pub files: Vec<ImportedAgentSourceFile>,
}

/// Private immutable acquisition backing one imported-session selection.
pub struct AcquiredImportedAgentSelection {
    pub(crate) scratch: tempfile::TempDir,
    pub(crate) read_set: ImportedAgentReadSet,
}

/// A configuration-only request to acquire one imported session selection.
///
/// Constructing this request intentionally performs no filesystem inspection.
/// Acquisition opens every selected source exactly once and retains those
/// descriptors until their contents have been copied into private scratch.
pub struct ImportedAgentSelectionRequest {
    path: PathBuf,
    replay_root: Option<PathBuf>,
    source_format: RecordedAgentSourceFormat,
    include_subagents: Option<bool>,
}

impl ImportedAgentSelectionRequest {
    /// Validate source-format compatibility without reading the requested path.
    pub fn new(
        path: PathBuf,
        replay_root: Option<PathBuf>,
        source_format: RecordedAgentSourceFormat,
        include_subagents: Option<bool>,
    ) -> Result<Self, ImportedAgentError> {
        if matches!(
            source_format,
            RecordedAgentSourceFormat::MiniSweAgent
                | RecordedAgentSourceFormat::Hermes
                | RecordedAgentSourceFormat::ExoHermesSanityChecks
        ) {
            return Err(ImportedAgentError::new(
                &path,
                0,
                "unknown",
                "unknown",
                "selected source format is not an imported session source",
            ));
        }
        if include_subagents.is_some()
            && matches!(
                source_format,
                RecordedAgentSourceFormat::Codex
                    | RecordedAgentSourceFormat::AiperfTrajectory
                    | RecordedAgentSourceFormat::HarborAtif
            )
        {
            let source = match source_format {
                RecordedAgentSourceFormat::Codex => "codex",
                RecordedAgentSourceFormat::AiperfTrajectory => "aiperf_trajectory",
                RecordedAgentSourceFormat::HarborAtif => "harbor_atif",
                _ => "unknown",
            };
            return Err(ImportedAgentError::new(
                &path,
                0,
                source,
                "unknown",
                "include_subagents applies only to Claude Code sources",
            ));
        }
        Ok(Self {
            path,
            replay_root,
            source_format,
            include_subagents,
        })
    }

    /// Acquire into a private temporary directory.
    pub fn acquire(self) -> Result<AcquiredImportedAgentSelection, ImportedAgentError> {
        discovery::acquire_selection(self, None)
    }

    /// Acquire into a private temporary directory below `parent`.
    pub fn acquire_in(
        self,
        parent: &std::path::Path,
    ) -> Result<AcquiredImportedAgentSelection, ImportedAgentError> {
        discovery::acquire_selection(self, Some(parent))
    }
}

impl AcquiredImportedAgentSelection {
    /// Return the scratch-backed exact source authority.
    pub fn read_set(&self) -> &ImportedAgentReadSet {
        debug_assert!(self.read_set.root.starts_with(self.scratch.path()));
        &self.read_set
    }
}

/// A privacy-safe imported-session diagnostic.
///
/// Displayed errors contain only a path, line coordinate, fixed source kind,
/// fixed record label, and structural step or payload-sequence coordinates.
/// The detail is a fixed refusal string, except for `with_owned_detail`, which
/// names a recorded tool function; recorded message content is never retained.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedAgentError {
    // Boxed so one Result arm stays small; the path is set once at
    // construction and never mutated.
    path: Box<std::path::Path>,
    line: usize,
    source: &'static str,
    record_label: &'static str,
    detail: Box<str>,
    aggregated_step: Option<(usize, u64)>,
    step_index: Option<usize>,
    blob_seq: Option<u32>,
}

impl ImportedAgentError {
    pub(crate) fn new(
        path: &std::path::Path,
        line: usize,
        source: &'static str,
        record_label: &'static str,
        detail: &'static str,
    ) -> Self {
        Self {
            path: path.into(),
            line,
            source,
            record_label,
            detail: detail.into(),
            aggregated_step: None,
            step_index: None,
            blob_seq: None,
        }
    }

    /// Construct one error with an owned detail (a computed refusal naming
    /// source content, such as an unmapped tool function).
    pub(crate) fn with_owned_detail(
        path: &std::path::Path,
        line: usize,
        source: &'static str,
        record_label: &'static str,
        detail: String,
    ) -> Self {
        Self {
            path: path.into(),
            line,
            source,
            record_label,
            detail: detail.into_boxed_str(),
            aggregated_step: None,
            step_index: None,
            blob_seq: None,
        }
    }

    /// Refuse a complete trajectory when a step aggregates multiple calls.
    pub fn aggregated_step(&self) -> Option<(usize, u64)> {
        self.aggregated_step
    }

    /// The zero-based index of the ATIF step a refusal names, when the refusal
    /// is step-scoped.
    pub fn step_index(&self) -> Option<usize> {
        self.step_index
    }

    /// True once discovery has started reading session records (a positive
    /// line number), as opposed to a selection-stage rejection that never
    /// opened session content (candidate scan, format policy, filesystem
    /// preflight).
    pub fn is_record_level(&self) -> bool {
        self.line > 0 || self.step_index.is_some() || self.aggregated_step.is_some()
    }

    /// Name the payload-store sequence number a refusal refers to.
    pub(crate) fn with_blob_seq(mut self, blob_seq: u32) -> Self {
        self.blob_seq = Some(blob_seq);
        self
    }
}

impl Display for ImportedAgentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}: line {}: source {}: record {}: {}",
            self.path.display(),
            self.line,
            self.source,
            self.record_label,
            self.detail
        )?;
        if let Some((index, count)) = self.aggregated_step {
            write!(formatter, " (step index {index}, llm_call_count={count})")?;
        } else if let Some(index) = self.step_index {
            write!(formatter, " (step index {index})")?;
        }
        if let Some(blob_seq) = self.blob_seq {
            write!(formatter, " (payload blob_seq {blob_seq})")?;
        }
        Ok(())
    }
}

impl Error for ImportedAgentError {}

/// One canonical JSON request-history message retained as immutable wire bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawJsonMessage {
    /// The validated provider-neutral message role.
    pub role: String,
    /// Canonical serialized JSON object for the message.
    pub wire: Bytes,
}

/// One session's canonical request messages and per-call window boundaries.
///
/// Each call captures a `[start, end)` window into the shared message vector.
/// Sources with a monotonically growing context (Codex, Claude) capture from
/// zero, so every call sees the full prefix so far. Harbor ATIF context
/// boundaries (`extra.context_management.boundary = "replace"`) reset the
/// window start: post-boundary calls must not see pre-boundary steps (pinned
/// ATIF RFC, "Normative context boundary rule").
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportedRequestHistory {
    messages: Vec<RawJsonMessage>,
    call_start_offsets: Vec<usize>,
    call_end_offsets: Vec<usize>,
}

impl ImportedRequestHistory {
    pub(crate) fn push(&mut self, message: RawJsonMessage) {
        self.messages.push(message);
    }

    pub(crate) fn len(&self) -> usize {
        self.messages.len()
    }

    pub(crate) fn capture_call(&mut self) {
        self.capture_call_from(0);
    }

    pub(crate) fn capture_call_from(&mut self, start: usize) {
        self.call_start_offsets.push(start);
        self.call_end_offsets.push(self.messages.len());
    }

    pub(crate) fn truncate_after_last_call(&mut self) {
        let retained_len = self.call_end_offsets.last().copied().unwrap_or(0);
        self.messages.truncate(retained_len);
    }

    fn messages_for_call(&self, call_index: usize) -> Option<&[RawJsonMessage]> {
        let start = *self.call_start_offsets.get(call_index)?;
        let end = *self.call_end_offsets.get(call_index)?;
        self.messages.get(start..end)
    }

    /// The shared-history window one call replays, as global message indices.
    ///
    /// Every call replays a prefix of the one message vector, so a consumer
    /// that caches per-message work keys it by these indices rather than by the
    /// call-local offset, which repeats across calls.
    pub(crate) fn message_window(&self, call_index: usize) -> Option<(usize, usize)> {
        Some((
            *self.call_start_offsets.get(call_index)?,
            *self.call_end_offsets.get(call_index)?,
        ))
    }

    /// Total bytes of the retained message wires.
    ///
    /// This is the exact upper bound on the input a consumer that tokenizes
    /// each retained message once will encode.
    pub(crate) fn wire_bytes(&self) -> usize {
        self.messages.iter().map(|message| message.wire.len()).sum()
    }

    fn uses_per_call_history(&self) -> bool {
        self.messages.is_empty() && self.call_end_offsets.is_empty()
    }
}

/// The parent main-session identity for a linked imported subagent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedSubagentParent {
    /// Validated parent session identifier.
    pub session_id: String,
    /// Validated parent tool-use identifier.
    pub tool_use_id: String,
}

/// One inferred model invocation extracted from provider-native history.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedModelCall {
    /// Privacy-safe source coordinate for this inferred invocation.
    pub source_id: String,
    /// Per-call request history used by direct construction when shared session history is absent.
    pub request_messages: Vec<RawJsonMessage>,
    /// Provider model identifier when the source provided one.
    pub model: Option<String>,
    /// Observed tool-bundle duration in microseconds when available.
    pub delay_after_previous_us: Option<f64>,
    /// Whether the source captured the tool schema.
    pub tool_schema_available: bool,
    /// Provider-reported generated token count when available.
    pub output_tokens: Option<u64>,
    /// Whether this call reconstructs an aggregated ATIF step
    /// (`llm_call_count > 1`) under the lossy opt-in. Lossy imports never count
    /// toward the acceptance bar.
    pub aggregated_step: bool,
    /// Exact request-plane payloads recorded with the call by a native
    /// `aiperf.trajectory/1` source; absent for provider-native imports.
    pub wire: Option<ImportedCallWire>,
    /// The tool invocations this call's settled message declared, with their
    /// recorded lifecycles; empty for request-only sources.
    pub actions: Vec<ImportedToolAction>,
    /// The call's planning timestamp in injected-clock nanoseconds, when the
    /// source records it (native trajectories).
    pub started_at_ns: Option<i64>,
    /// The call's settlement timestamp in injected-clock nanoseconds, when
    /// the source records it.
    pub settled_at_ns: Option<i64>,
}

/// One recorded tool invocation with its lifecycle facts.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedToolAction {
    /// The invocation identity.
    pub call_id: String,
    /// The tool name recorded by the agent program (`bash`, `bash_poll`,
    /// `submit`, ...).
    pub tool: String,
    /// The shell command, when the invocation is shell-shaped.
    pub command: Option<String>,
    /// The planning timestamp in injected-clock nanoseconds.
    pub planned_at_ns: Option<i64>,
    /// The completion timestamp in injected-clock nanoseconds.
    pub completed_at_ns: Option<i64>,
    /// The recorded wall duration.
    pub duration_ns: Option<u64>,
    /// How the recorded call terminated.
    pub termination: Option<ImportedToolTermination>,
    /// The recorded exit code, when the call completed with one.
    pub exit_code: Option<i32>,
    /// BLAKE3 hex of the recorded output bytes, when the trajectory retained
    /// them; divergence compares digests, never content.
    pub output_blake3: Option<String>,
}

/// How one recorded tool invocation terminated (the trajectory's own
/// `tool_call_completed` taxonomy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportedToolTermination {
    /// The command exited with a code.
    Exited {
        /// The process exit code.
        code: i32,
    },
    /// The command hit its deadline with proven process-group termination.
    TimedOut {
        /// The deadline that fired.
        after_ns: u64,
    },
    /// The observation window ended while the supervised command remains
    /// live: this is a poll observation window on the same command.
    Running {
        /// The observation window that elapsed.
        after_ns: u64,
    },
    /// The call was denied before execution.
    Denied,
    /// The harness answered the call with the submit-confirmation prompt
    /// instead of executing or settling it (the shell presets' double-confirm,
    /// native `confirmation_answered` or the ATIF export's
    /// `aiperf_termination` label): the playback continued. Never a submission.
    ConfirmationAnswered,
    /// The call was interrupted by the session's stop latch.
    Interrupted,
    /// The sandbox was lost beneath the call.
    SandboxLost,
    /// The trajectory proves completion (a correlated observation result was
    /// retained) but records no exit code. ATIF observations carry content,
    /// never process facts.
    Completed,
}

/// The exact request-plane payloads one recorded model call carried.
///
/// These are the bytes the live agent's request plane serialized (the
/// `aiperf.trajectory/1` `model_call_planned` blobs), retained verbatim so the
/// replayed request is a pure function of the recording plus the endpoint
/// profile's resolved overrides.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedCallWire {
    /// The serialized request `tools` array offered with the call, when tools
    /// were offered (the `tools_wire` blob's exact bytes).
    pub tools_wire: Option<Bytes>,
    /// The serialized additional request-body object carrying the recorded
    /// sampling's `temperature`, or `{}` when the request omitted it to select
    /// the server default.
    pub additional_body_wire: Option<Bytes>,
    /// The recorded output cap. `None` preserves request-field omission and
    /// the server default, rather than selecting the replay profile's fallback.
    pub max_output_tokens: Option<u64>,
}

/// ATIF-only provenance and optional recorded tool definitions.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedAtifFidelity {
    /// Exact supported ATIF schema version.
    pub source_version: String,
    /// True when one or more agent-step call counts were absent.
    pub call_count_inferred: bool,
    /// Serialized OpenAI tool definitions, only when recorded by the producer.
    pub tool_definitions: Option<Bytes>,
    /// Steps with `llm_call_count > 1` lowered to one reconstructed call under
    /// the lossy opt-in (zero on exact imports).
    pub aggregated_steps: u64,
    /// Steps marked `is_copied_context` that contributed context without a call.
    pub copied_context_steps: u64,
    /// Observation results without a `source_call_id` projected as
    /// environment-feedback user messages.
    pub non_tool_observations: u64,
    /// Observation results carrying only subagent trajectory references; the
    /// referenced trajectories import as their own selected files.
    pub subagent_trajectory_refs: u64,
    /// Whether the trajectory declares a continuation file.
    pub continued_trajectory_ref_present: bool,
    /// Honored `context_management.boundary = "replace"` context resets. Each
    /// post-boundary call replays only the boundary step's observation content
    /// and later turns, never the pre-boundary steps (pinned ATIF RFC).
    pub context_boundaries_honored: u64,
}

/// One provider-native session normalized into the non-executable import IR.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedAgentSession {
    /// Validated provider session identifier.
    pub session_id: String,
    /// Provider-native source selected during exact discovery.
    pub source: ImportedAgentSource,
    /// Canonical source file path.
    pub source_path: PathBuf,
    /// Lowercase BLAKE3 digest over exact source file bytes.
    pub source_digest: String,
    /// Provider model identifier when present.
    pub model: Option<String>,
    /// Source-specific ATIF fidelity metadata, absent for JSONL sources.
    pub atif: Option<ImportedAtifFidelity>,
    /// Codex base instruction message when present.
    pub system_prompt: Option<RawJsonMessage>,
    /// Whether the source recorded a working directory, without retaining it.
    pub cwd_present: bool,
    /// Whether the source recorded a git branch, without retaining it.
    pub git_branch_present: bool,
    /// Optional parent link for imported subagent files.
    pub parent: Option<ImportedSubagentParent>,
    /// Shared canonical request history for parser-produced calls.
    ///
    /// `Default::default()` selects each call's own `request_messages` vector.
    pub request_history: ImportedRequestHistory,
    /// Inferred model calls in source order.
    pub calls: Vec<ImportedModelCall>,
    /// Number of observed function-call records.
    pub observed_tool_count: u64,
    /// Number of observed tool uses with a correlated result.
    pub completed_tool_count: u64,
    /// Number of ignored additive records, unsupported content blocks, and
    /// non-projected transformation metadata (an ATIF `replace` boundary
    /// step's descriptive message is metadata, never model input).
    pub ignored_record_count: u64,
    /// Number of omitted reasoning records.
    pub omitted_reasoning_count: u64,
    /// Whether every retained tool bundle included all results.
    pub tool_results_complete: bool,
    /// The session's recorded stop reason (native trajectories): the
    /// recorded outcome the replay's terminal classification must honor —
    /// a trajectory that stopped without submitting never verifies as a
    /// completed session, however many calls the replay executed.
    pub stop_reason: Option<aiperf_core::model::agent::stop::AgentStopReason>,
}

impl ImportedAgentSession {
    /// Borrow the exact request-message prefix for one inferred model call.
    pub fn request_messages(&self, call_index: usize) -> Option<&[RawJsonMessage]> {
        let call = self.calls.get(call_index)?;
        if self.request_history.uses_per_call_history() {
            return Some(call.request_messages.as_slice());
        }
        self.request_history.messages_for_call(call_index)
    }
}

/// Parse the discovered source set into deterministically ordered sessions.
///
/// Pass an acquired scratch-backed read set when the source must remain stable
/// across discovery and parsing; direct caller-path read sets are not snapshots.
/// Claude main sessions are parsed before direct subagent sessions. A subagent is
/// accepted only when its stable parent tool-use identifier resolves to exactly
/// one `Task` call in its declared parent session.
///
/// `atif_aggregated_steps` is consumed only by Harbor ATIF parsing; every other
/// source ignores it.
pub fn parse_imported_agent_sessions(
    read_set: &ImportedAgentReadSet,
    atif_aggregated_steps: AtifAggregatedStepPolicy,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    match read_set.source {
        ImportedAgentSource::Codex => parse_codex_read_set(read_set),
        ImportedAgentSource::ClaudeCode => parse_claude_read_set(read_set),
        ImportedAgentSource::AiperfTrajectory => {
            self::aiperf_trajectory::parse_aiperf_trajectory_read_set(read_set, &BTreeMap::new())
        }
        ImportedAgentSource::HarborAtif => {
            atif::parse_atif_read_set(read_set, atif_aggregated_steps)
        }
    }
}

/// Parse the discovered source set, reusing bytes a caller already read.
///
/// `preloaded` maps a canonical selected source path to its exact bytes. Only
/// `aiperf_trajectory` sources consume it: an eval-run seal check has already
/// read that trial's session log, and the parser would otherwise reopen the
/// same file. Every other source reopens its selected files, and a preloaded
/// entry that names no selected session file is simply unused.
pub fn parse_imported_agent_sessions_with_preloaded(
    read_set: &ImportedAgentReadSet,
    atif_aggregated_steps: AtifAggregatedStepPolicy,
    preloaded: &BTreeMap<PathBuf, Vec<u8>>,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    match read_set.source {
        ImportedAgentSource::AiperfTrajectory => {
            self::aiperf_trajectory::parse_aiperf_trajectory_read_set(read_set, preloaded)
        }
        ImportedAgentSource::Codex
        | ImportedAgentSource::ClaudeCode
        | ImportedAgentSource::HarborAtif => {
            parse_imported_agent_sessions(read_set, atif_aggregated_steps)
        }
    }
}

fn parse_codex_read_set(
    read_set: &ImportedAgentReadSet,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    let mut sessions = Vec::with_capacity(read_set.files.len());
    for file in &read_set.files {
        match file.family {
            ImportedSessionFamily::Session => sessions.push(parse_codex_session(file)?),
            ImportedSessionFamily::Subagent => {
                return Err(ImportedAgentError::new(
                    &file.path,
                    0,
                    "codex",
                    "message",
                    "subagent files are invalid for Codex session imports",
                ));
            }
            ImportedSessionFamily::Payload => {
                return Err(ImportedAgentError::new(
                    &file.path,
                    0,
                    "codex",
                    "message",
                    "payload files are invalid for Codex session imports",
                ));
            }
        }
    }
    validate_unique_session_ids(sessions)
}

fn parse_claude_read_set(
    read_set: &ImportedAgentReadSet,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    let mut main_files = Vec::new();
    let mut subagent_files = Vec::new();
    for file in &read_set.files {
        match file.family {
            ImportedSessionFamily::Session => main_files.push(file),
            ImportedSessionFamily::Subagent => subagent_files.push(file),
            ImportedSessionFamily::Payload => {
                return Err(ImportedAgentError::new(
                    &file.path,
                    0,
                    "claude_code",
                    "message",
                    "payload files are invalid for Claude Code session imports",
                ));
            }
        }
    }

    let mut sessions = Vec::with_capacity(read_set.files.len());
    let mut task_parents = HashMap::new();
    let mut observed_tool_parents = HashSet::new();
    for file in main_files {
        let parsed = claude_code::parse_claude_session_details(file)?;
        let session_id = parsed.session.session_id.clone();
        let task_ids = parsed.task_tool_use_ids;
        for tool_use_id in &parsed.all_tool_use_ids {
            observed_tool_parents.insert((session_id.clone(), tool_use_id.clone()));
        }
        for tool_use_id in task_ids {
            let key = (session_id.clone(), tool_use_id);
            *task_parents.entry(key).or_insert(0_usize) += 1;
        }
        sessions.push(parsed.session);
    }

    let mut linked_parents = HashSet::new();
    for file in subagent_files {
        let parsed = claude_code::parse_claude_session_details(file)?;
        let mut session = parsed.session;
        let parent = session
            .parent
            .as_ref()
            .ok_or_else(|| read_set_error(file, "missing parent tool-use identifier"))?;
        let parent_key = (session.session_id.clone(), parent.tool_use_id.clone());
        match task_parents.get(&parent_key).copied() {
            Some(1) => {}
            Some(_) => {
                return Err(read_set_error(
                    file,
                    "parent tool-use identifier matches multiple main sessions",
                ));
            }
            None => {
                let detail = if observed_tool_parents.contains(&parent_key) {
                    "parent tool-use does not identify a Task call"
                } else {
                    "parent tool-use identifier not found"
                };
                return Err(read_set_error(file, detail));
            }
        }
        if !linked_parents.insert(parent_key.clone()) {
            return Err(read_set_error(
                file,
                "multiple subagent files identify one parent Task call",
            ));
        }
        let sibling_id = format!("{}#sa#{}", parent_key.0, parent_key.1);
        if !is_valid_identifier(&sibling_id) {
            return Err(read_set_error(
                file,
                "derived subagent session identifier is invalid",
            ));
        }
        session.session_id = sibling_id;
        session.parent = Some(ImportedSubagentParent {
            session_id: parent_key.0,
            tool_use_id: parent_key.1,
        });
        sessions.push(session);
    }
    validate_unique_session_ids(sessions)
}

fn validate_unique_session_ids(
    sessions: Vec<ImportedAgentSession>,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    let mut session_ids = HashSet::new();
    for session in &sessions {
        if !session_ids.insert(&session.session_id) {
            let source = match session.source {
                ImportedAgentSource::Codex => "codex",
                ImportedAgentSource::ClaudeCode => "claude_code",
                ImportedAgentSource::AiperfTrajectory => "aiperf_trajectory",
                ImportedAgentSource::HarborAtif => "harbor_atif",
            };
            return Err(ImportedAgentError::new(
                &session.source_path,
                0,
                source,
                "message",
                "duplicate imported session identifier",
            ));
        }
    }
    Ok(sessions)
}

fn read_set_error(file: &ImportedAgentSourceFile, detail: &'static str) -> ImportedAgentError {
    ImportedAgentError::new(&file.path, 0, "claude_code", "message", detail)
}

fn is_valid_identifier(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 256
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'#' | b'-')
        })
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::{ImportedRequestHistory, RawJsonMessage};

    #[test]
    fn imported_request_history_retains_one_message_vector_and_call_end_offsets() {
        let mut history = ImportedRequestHistory::default();
        history.capture_call();
        for index in 0..1_024 {
            history.push(RawJsonMessage {
                role: "user".to_owned(),
                wire: Bytes::from(format!(r#"{{"role":"user","content":"{index}"}}"#)),
            });
            history.capture_call();
        }

        assert_eq!(history.messages.len(), 1_024);
        assert_eq!(history.call_end_offsets.len(), 1_025);
        assert_eq!(history.call_end_offsets[0], 0);
        assert_eq!(history.call_end_offsets[1], 1);
        assert_eq!(history.call_end_offsets[1_024], 1_024);
        assert_eq!(
            history.messages_for_call(1_024).expect("last prefix")[0].wire,
            Bytes::from_static(b"{\"role\":\"user\",\"content\":\"0\"}")
        );
        assert_eq!(
            history.messages_for_call(1_024).expect("last prefix")[1_023].wire,
            Bytes::from_static(b"{\"role\":\"user\",\"content\":\"1023\"}")
        );

        let mut incomplete = ImportedRequestHistory::default();
        incomplete.push(RawJsonMessage {
            role: "user".to_owned(),
            wire: Bytes::from_static(b"{\"role\":\"user\",\"content\":\"x\"}"),
        });
        assert!(!incomplete.uses_per_call_history());
        assert!(incomplete.messages_for_call(0).is_none());
    }

    #[test]
    fn imported_request_history_windows_slice_from_the_call_start_offset() {
        let mut history = ImportedRequestHistory::default();
        for index in 0..4 {
            history.push(RawJsonMessage {
                role: "user".to_owned(),
                wire: Bytes::from(format!(r#"{{"role":"user","content":"{index}"}}"#)),
            });
        }
        // A pre-boundary call captured from zero, then a context reset, then a
        // post-boundary call captured from the reset point.
        history.capture_call_from(0);
        history.push(RawJsonMessage {
            role: "user".to_owned(),
            wire: Bytes::from_static(b"{\"role\":\"user\",\"content\":\"post\"}"),
        });
        history.capture_call_from(4);

        let pre: Vec<&[u8]> = history
            .messages_for_call(0)
            .expect("pre-boundary call")
            .iter()
            .map(|message| message.wire.as_ref())
            .collect();
        assert_eq!(pre.len(), 4);
        let post: Vec<&[u8]> = history
            .messages_for_call(1)
            .expect("post-boundary call")
            .iter()
            .map(|message| message.wire.as_ref())
            .collect();
        assert_eq!(
            post,
            [b"{\"role\":\"user\",\"content\":\"post\"}".as_slice()]
        );
        // A start offset beyond the vector fails closed instead of panicking.
        let mut invalid = ImportedRequestHistory::default();
        invalid.capture_call_from(9);
        assert!(invalid.messages_for_call(0).is_none());
    }
}
