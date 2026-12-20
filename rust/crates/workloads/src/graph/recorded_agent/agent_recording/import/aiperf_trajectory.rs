// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native `aiperf.trajectory/1` trial-directory imports.
//!
//! A native trajectory is the agent workload's own record: every
//! `model_call_planned` event carries the exact request-plane blobs (newly
//! appended history wires, the `tools` array, the sampling payload), so the
//! replayed request is a pure function of the recording plus the endpoint
//! profile's resolved overrides. Import is the hostile-input boundary: the
//! log is strictly decoded record by record (the record type's canonical-form,
//! unknown-field and duplicate-member rejections apply), the trial's records
//! must form one dense sequence in file order (the writer's append-time guard,
//! re-enforced here because import is the enforcement point), every stored
//! payload reference is resolved through the digest-verifying resolver, and a
//! redacted trajectory (any elided payload, or a redacted replay header) is
//! refused whole rather than replayed as empty bodies.
//!
//! Each session path in the log folds into one [`ImportedAgentSession`]; a
//! non-root path links to its parent session through its `started` event's
//! `parent_call`, mirroring the Claude Code subagent rule (exactly one
//! matching tool call in the parent session).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use bytes::Bytes;
use serde_json::Value;

use crate::agent::blobs::{BlobResolver, FileBlobResolver};
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::MAX_INLINE_RECORD_BYTES;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::exchange::wire::ToolCallId;

use super::{
    ImportedAgentError, ImportedAgentReadSet, ImportedAgentSession, ImportedAgentSource,
    ImportedAgentSourceFile, ImportedCallWire, ImportedModelCall, ImportedRequestHistory,
    ImportedSessionFamily, ImportedSubagentParent, ImportedToolAction, ImportedToolTermination,
    RawJsonMessage,
};

/// The fixed source label for diagnostics and provenance.
const SOURCE: &str = "aiperf_trajectory";

/// Parse an exact discovered trajectory read set into sessions: one per
/// session path per trial directory, trial directories in deterministic
/// path order. This is the parse order; the shared lowering re-orders
/// programs by `(session_id, source_path)`, so replay order is not path
/// order.
///
/// `preloaded` maps a canonical selected source path to bytes the caller has
/// already read; a session log found there is parsed from those bytes instead
/// of reopening the file. The bytes are still bounded and strictly decoded, and
/// the log digest is still computed over them.
pub(super) fn parse_aiperf_trajectory_read_set(
    read_set: &ImportedAgentReadSet,
    preloaded: &BTreeMap<PathBuf, Vec<u8>>,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    // BTreeMap ordering keeps trial directories in deterministic path order.
    let mut attempt_logs: BTreeMap<PathBuf, &ImportedAgentSourceFile> = BTreeMap::new();
    for file in &read_set.files {
        match file.family {
            ImportedSessionFamily::Session => {
                let trial_dir = file.path.parent().ok_or_else(|| {
                    error(
                        &file.path,
                        0,
                        "unknown",
                        "trajectory log has no parent directory",
                    )
                })?;
                if attempt_logs.insert(trial_dir.to_path_buf(), file).is_some() {
                    return Err(error(
                        &file.path,
                        0,
                        "unknown",
                        "attempt directory holds multiple trajectory logs",
                    ));
                }
            }
            ImportedSessionFamily::Payload => {}
            ImportedSessionFamily::Subagent => {
                return Err(error(
                    &file.path,
                    0,
                    "unknown",
                    "subagent files are invalid for trajectory imports",
                ));
            }
        }
    }
    let mut sessions = Vec::new();
    for (trial_dir, log) in attempt_logs {
        sessions.extend(parse_attempt(
            &trial_dir,
            log,
            preloaded.get(&log.path).map(Vec::as_slice),
        )?);
    }
    super::validate_unique_session_ids(sessions)
}

/// Parse one trial directory: the log plus its digest-verified payload
/// store. `log` is the scratch-materialized copy selected by discovery;
/// `preloaded` carries bytes the caller already read for that exact log, and
/// is `None` when the parser must open the file itself.
fn parse_attempt(
    trial_dir: &Path,
    log: &ImportedAgentSourceFile,
    preloaded: Option<&[u8]>,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    // Read and scan the log first: a redacted trajectory is named redacted
    // even when its payload store is absent (the elision scan runs before the
    // resolver open).
    let (records, source_digest) = read_log(log, preloaded)?;
    // The resolver's bounded no-follow open requires the Full-mode layout
    // (blobs.idx + blobs/); Summary and Off trajectories store no payloads
    // and are not replayable.
    let resolver = FileBlobResolver::open(trial_dir).map_err(|_| {
        error(
            &log.path,
            0,
            "unknown",
            "trajectory payload store is missing or invalid (only full-mode trajectories replay)",
        )
    })?;
    // File order is deterministic, so insertion order is; AgentPath is
    // hash-keyed (it carries no Ord).
    let mut paths: HashMap<AgentPath, SessionFold> = HashMap::new();
    let mut order: Vec<AgentPath> = Vec::new();
    for (line, record) in records {
        let path = record.path.clone();
        if !paths.contains_key(&path) {
            order.push(path.clone());
        }
        let fold = paths.entry(path).or_default();
        fold.accept(record, line, log, &resolver)?;
    }
    let root = paths
        .get(&AgentPath::root())
        .ok_or_else(|| error(&log.path, 0, "unknown", "trajectory has no root session"))?;
    if root.session_id.is_none() {
        return Err(error(
            &log.path,
            0,
            "started",
            "trajectory has no root session",
        ));
    }
    // A child lifecycle event must name a session path the log actually
    // starts: the fold accepts the event on the parent's stream, so the
    // cross-check lands here where every path is known.
    for fold in paths.values() {
        for (child, line) in &fold.child_refs {
            let started = paths
                .get(child)
                .is_some_and(|fold| fold.session_id.is_some());
            if !started {
                return Err(error(
                    &log.path,
                    *line,
                    "child_started",
                    "a child event names a session path missing from the trajectory",
                ));
            }
        }
    }
    let mut sessions = Vec::with_capacity(paths.len());
    let unfolded = || {
        error(
            &log.path,
            0,
            "started",
            "an ordered session path has no folded state",
        )
    };
    for path in &order {
        // Any straggling actions settle onto their declaring call before the
        // session is built.
        paths
            .get_mut(path)
            .ok_or_else(unfolded)?
            .drain_pending_actions();
        let fold = paths.get(path).ok_or_else(unfolded)?;
        sessions.push(fold.build(path, log, &source_digest, &paths)?);
    }
    Ok(sessions)
}

/// Read and strictly decode one trajectory log, returning its records in file
/// order, each with its 1-based line number, and the BLAKE3 digest over its
/// exact bytes.
///
/// `preloaded` is the caller's already-read copy of exactly this log; when
/// present it is parsed in place instead of reopening the file, so a seal check
/// and the parse share one read. The per-line bound below still applies.
fn read_log(
    log: &ImportedAgentSourceFile,
    preloaded: Option<&[u8]>,
) -> Result<(Vec<(usize, TrajectoryRecord)>, String), ImportedAgentError> {
    let mut reader: Box<dyn BufRead> = match preloaded {
        Some(bytes) => Box::new(std::io::Cursor::new(bytes)),
        None => {
            let file = std::fs::File::open(&log.path)
                .map_err(|_| error(&log.path, 0, "unknown", "cannot read source file"))?;
            Box::new(BufReader::new(file))
        }
    };
    let mut hasher = blake3::Hasher::new();
    let mut records = Vec::new();
    let mut bytes = Vec::new();
    let mut line = 0;
    let mut expected_seq = 0_u64;
    loop {
        bytes.clear();
        // Bound the buffer before the newline scan: a line longer than the
        // inline-record bound is refused instead of buffered without limit.
        let read = reader
            .by_ref()
            .take(MAX_INLINE_RECORD_BYTES as u64 + 1)
            .read_until(b'\n', &mut bytes)
            .map_err(|_| error(&log.path, line.max(1), "unknown", "cannot read source file"))?;
        if read == 0 {
            break;
        }
        hasher.update(&bytes);
        line += 1;
        // The bound precedes the whitespace skip: an over-bound line is
        // refused even when it is all padding, so a chunked read can never
        // split padding into "empty" lines and shift the numbering.
        if bytes.len() > MAX_INLINE_RECORD_BYTES {
            return Err(error(
                &log.path,
                line,
                "unknown",
                "trajectory record exceeds the inline byte bound",
            ));
        }
        if bytes.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let record = match serde_json::from_slice::<TrajectoryRecord>(&bytes) {
            Ok(record) => record,
            Err(_) => {
                if let Some(detail) = replay_header_refusal(&bytes) {
                    return Err(error(&log.path, line, "replay_started", detail));
                }
                return Err(error(
                    &log.path,
                    line,
                    "unknown",
                    "invalid trajectory record",
                ));
            }
        };
        // Import re-enforces the writer's append-time guard: the trial's
        // records form one dense sequence in file order. The state machine's
        // per-session fold is not the enforcement point.
        if record.seq != expected_seq {
            return Err(error(
                &log.path,
                line,
                record.event.kind_name(),
                "attempt sequence numbers are not dense",
            ));
        }
        expected_seq += 1;
        // A redacted trajectory never replays as empty bodies: any elided
        // payload reference refuses the import whole.
        if record.persistence.is_some() {
            return Err(error(
                &log.path,
                line,
                record.event.kind_name(),
                "env-sourced redacted persistence is non-byte-exact and cannot replay the original conversation",
            ));
        }
        if record
            .blobs()
            .iter()
            .any(|blob| matches!(blob.reference(), BlobRef::Elided { .. }))
        {
            return Err(error(
                &log.path,
                line,
                record.event.kind_name(),
                "redacted trajectory payloads are elided and not replayable",
            ));
        }
        records.push((line, record));
    }
    Ok((records, hasher.finalize().to_hex().to_string()))
}

/// Name a replay-produced header the strict record decode cannot represent.
/// A `replay_started` record is not accepted: a redacted one is refused by
/// name and any other fails closed as unsupported.
fn replay_header_refusal(bytes: &[u8]) -> Option<&'static str> {
    let value: Value = serde_json::from_slice(bytes).ok()?;
    let event = value.get("event")?.as_object()?;
    if event.len() != 1 {
        return None;
    }
    let (tag, body) = event.iter().next()?;
    if tag != "replay_started" {
        return None;
    }
    let mode = body.get("mode").and_then(Value::as_str);
    Some(if mode == Some("redacted") {
        "redacted trajectory is not replayable"
    } else {
        "replay-started trajectories are not supported by this importer"
    })
}

/// Extract the shell command from a declared invocation's resolved argument
/// payload, when the tool is shell-shaped. Non-shell tools carry no command;
/// the disposition registry decides their executability at lowering.
fn extract_shell_command(
    tool: &str,
    args: &Bytes,
    path: &Path,
    line: usize,
) -> Result<Option<String>, ImportedAgentError> {
    if tool != "bash" {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_slice(args).map_err(|_| {
        error(
            path,
            line,
            "model_call_completed",
            "a bash invocation's argument payload is not valid JSON",
        )
    })?;
    let command = value
        .get("command")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            error(
                path,
                line,
                "model_call_completed",
                "a bash invocation lacks its command string",
            )
        })?;
    if command.is_empty() {
        return Err(error(
            path,
            line,
            "model_call_completed",
            "a bash invocation has an empty command",
        ));
    }
    Ok(Some(command.to_owned()))
}

/// One session path's fold over its records in file order.
#[derive(Default)]
struct SessionFold {
    session_id: Option<String>,
    parent_call: Option<ToolCallId>,
    /// The started record's 1-based line, anchoring session-level refusals.
    started_line: Option<usize>,
    history: ImportedRequestHistory,
    /// The window base for the next call's capture: zero until a
    /// `context_compaction` record replaces the history prefix (Harbor
    /// terminus_2 summarize-and-continue parity), then the re-pushed retained
    /// prefix's start.
    context_base: usize,
    calls: Vec<ImportedModelCall>,
    /// Per planned call: settled (completed, failed or format-rejected) and
    /// first-token flags, index-addressed.
    settled: Vec<bool>,
    first_tokens: Vec<bool>,
    /// The previous call's settlement timestamp: the next call's gap anchor.
    last_settlement_ns: Option<i64>,
    /// The previous record's timestamp on this path: the per-path
    /// monotonicity anchor.
    last_at_ns: Option<i64>,
    /// Every tool-call identifier declared in a completion header, for
    /// header uniqueness and child-parent linkage.
    declared_tool_call_ids: HashSet<String>,
    /// The latest completed call's declared invocations (id to name and
    /// resolved argument bytes), for the plan-mismatch check.
    latest_declared: HashMap<String, (String, Bytes)>,
    planned_tool_call_ids: HashSet<String>,
    completed_tool_call_ids: HashSet<String>,
    /// Child paths named by this session's child lifecycle events, with
    /// their record lines; cross-checked against the trial's started
    /// sessions after the fold.
    child_refs: Vec<(AgentPath, usize)>,
    observed_tool_count: u64,
    completed_tool_count: u64,
    stopped: bool,
    /// The session's recorded stop reason, retained for terminal
    /// classification: a trajectory that stopped without submitting never
    /// verifies as a completed session.
    stop_reason: Option<aiperf_core::model::agent::stop::AgentStopReason>,
    /// The model call whose completion declared the actions currently in
    /// `pending_actions`.
    latest_declared_call: Option<usize>,
    /// Declared invocations in declaration order awaiting their lifecycle
    /// records; drained into the owning call when the next model call
    /// settles or at fold end.
    pending_actions: Vec<ImportedToolAction>,
}

impl SessionFold {
    fn accept(
        &mut self,
        record: TrajectoryRecord,
        line: usize,
        log: &ImportedAgentSourceFile,
        resolver: &FileBlobResolver,
    ) -> Result<(), ImportedAgentError> {
        if self.stopped {
            return Err(error(
                &log.path,
                line,
                record.event.kind_name(),
                "records follow the session's terminal stop",
            ));
        }
        // One path's records carry non-decreasing timestamps: the writer
        // stamps events as they occur, so a regression is foreign editing.
        if let Some(previous) = self.last_at_ns
            && record.at_ns < previous
        {
            return Err(error(
                &log.path,
                line,
                record.event.kind_name(),
                "non-monotonic trajectory timestamps",
            ));
        }
        self.last_at_ns = Some(record.at_ns);
        match record.event {
            TrajectoryEvent::Started(event) => {
                if self.session_id.is_some() || !self.calls.is_empty() {
                    return Err(error(&log.path, line, "started", "session started twice"));
                }
                if !super::is_valid_identifier(&event.session_id) {
                    return Err(error(
                        &log.path,
                        line,
                        "started",
                        "session identifier is invalid",
                    ));
                }
                if record.path.is_root() && event.parent_call.is_some() {
                    return Err(error(
                        &log.path,
                        line,
                        "started",
                        "the root session carries a parent call",
                    ));
                }
                if !record.path.is_root() && event.parent_call.is_none() {
                    return Err(error(
                        &log.path,
                        line,
                        "started",
                        "a child session carries no parent call",
                    ));
                }
                self.parent_call = event.parent_call;
                self.started_line = Some(line);
                self.session_id = Some(event.session_id);
            }
            TrajectoryEvent::ModelCallPlanned(event) => {
                self.require_started(log, line, "model_call_planned")?;
                let expected = u32::try_from(self.calls.len()).map_err(|_| {
                    error(
                        &log.path,
                        line,
                        "model_call_planned",
                        "a session exceeds the model-call index range",
                    )
                })?;
                if event.call.get() != expected {
                    return Err(error(
                        &log.path,
                        line,
                        "model_call_planned",
                        "model call indices are not dense",
                    ));
                }
                if expected > 0 && !self.settled.last().copied().unwrap_or(false) {
                    return Err(error(
                        &log.path,
                        line,
                        "model_call_planned",
                        "a model call was planned before its predecessor settled",
                    ));
                }
                if event.max_output_tokens == Some(0) {
                    return Err(error(
                        &log.path,
                        line,
                        "model_call_planned",
                        "a model call has a zero output-token cap",
                    ));
                }
                let gap = if expected == 0 {
                    None
                } else {
                    // The previous call settled before this plan (checked
                    // above), so the anchor exists, and per-path monotonicity
                    // (checked on every record) keeps the gap non-negative.
                    let anchor = self.last_settlement_ns.ok_or_else(|| {
                        error(
                            &log.path,
                            line,
                            "model_call_planned",
                            "a settled predecessor call recorded no settlement time",
                        )
                    })?;
                    let gap_ns = record.at_ns.checked_sub(anchor).ok_or_else(|| {
                        error(
                            &log.path,
                            line,
                            "model_call_planned",
                            "non-monotonic trajectory timestamps",
                        )
                    })?;
                    Some(gap_ns as f64 / 1_000.0)
                };
                // Host sidecars are opaque to the native-message replay IR,
                // but their independent integrity remains an import boundary.
                for blob in &event.policy_records {
                    resolve_payload(
                        resolver,
                        blob.reference(),
                        line,
                        log,
                        "model_call_planned policy record",
                    )?;
                }
                let mut appended = Vec::with_capacity(event.appended.len());
                for blob in &event.appended {
                    appended.push(resolve_payload(
                        resolver,
                        blob.reference(),
                        line,
                        log,
                        "model_call_planned",
                    )?);
                }
                for wire in appended {
                    self.history.push(parse_message_wire(&wire, line, log)?);
                }
                self.history.capture_call_from(self.context_base);
                let tools_wire = event
                    .tools
                    .as_ref()
                    .map(|blob| {
                        let wire = resolve_payload(
                            resolver,
                            blob.reference(),
                            line,
                            log,
                            "model_call_planned",
                        )?;
                        validate_tools_wire(&wire, line, log)?;
                        Ok(wire)
                    })
                    .transpose()?;
                let sampling_wire = resolve_payload(
                    resolver,
                    event.sampling.reference(),
                    line,
                    log,
                    "model_call_planned",
                )?;
                let sampling = decode_sampling_wire(&sampling_wire, line, log)?;
                // The write-ahead record is internally consistent: the
                // sampling payload's cap is the planned call's cap.
                if sampling.max_tokens != event.max_output_tokens {
                    return Err(error(
                        &log.path,
                        line,
                        "model_call_planned",
                        "the recorded sampling payload disagrees with the planned call",
                    ));
                }
                let additional_body_wire = sampling.additional_body_wire;
                self.calls.push(ImportedModelCall {
                    source_id: format!("trajectory-record-{}", record.seq),
                    request_messages: Vec::new(),
                    model: None,
                    delay_after_previous_us: gap,
                    tool_schema_available: tools_wire.is_some(),
                    output_tokens: None,
                    aggregated_step: false,
                    wire: Some(ImportedCallWire {
                        tools_wire,
                        additional_body_wire: Some(additional_body_wire),
                        max_output_tokens: event.max_output_tokens.map(u64::from),
                    }),
                    actions: Vec::new(),
                    started_at_ns: Some(record.at_ns),
                    settled_at_ns: None,
                });
                self.settled.push(false);
                self.first_tokens.push(false);
            }
            TrajectoryEvent::ModelCallFirstToken(event) => {
                let call =
                    self.settleable_call(event.call.get(), line, log, "model_call_first_token")?;
                if self.first_tokens[call] {
                    return Err(error(
                        &log.path,
                        line,
                        "model_call_first_token",
                        "a model call recorded two first tokens",
                    ));
                }
                self.first_tokens[call] = true;
            }
            TrajectoryEvent::ModelCallCompleted(event) => {
                let call =
                    self.settleable_call(event.call.get(), line, log, "model_call_completed")?;
                // Every recorded payload resolves at import: a corrupt or
                // missing blob refuses the whole trajectory here rather than
                // surfacing mid-run.
                resolve_payload(
                    resolver,
                    event.message.reference(),
                    line,
                    log,
                    "model_call_completed",
                )?;
                // Declared tool-call ids are session-unique; a plan must
                // answer the latest completed call's declaration with the same
                // name and argument bytes (the fold's own rule).
                self.latest_declared.clear();
                // Actions the previous cycle declared belong to their
                // declaring call; the new cycle's declarations start empty.
                self.drain_pending_actions();
                self.latest_declared_call = Some(call);
                for header in &event.tool_calls {
                    let args = resolve_payload(
                        resolver,
                        header.args.reference(),
                        line,
                        log,
                        "model_call_completed",
                    )?;
                    if !self
                        .declared_tool_call_ids
                        .insert(header.call_id.as_str().to_owned())
                        || self
                            .latest_declared
                            .insert(
                                header.call_id.as_str().to_owned(),
                                (header.name.clone(), args.clone()),
                            )
                            .is_some()
                    {
                        return Err(error(
                            &log.path,
                            line,
                            "model_call_completed",
                            "a tool-call identifier was reused",
                        ));
                    }
                    self.pending_actions.push(ImportedToolAction {
                        call_id: header.call_id.as_str().to_owned(),
                        tool: header.name.clone(),
                        command: extract_shell_command(&header.name, &args, &log.path, line)?,
                        planned_at_ns: None,
                        completed_at_ns: None,
                        duration_ns: None,
                        termination: None,
                        exit_code: None,
                        output_blake3: None,
                    });
                }
                self.calls[call].output_tokens = Some(u64::from(event.usage.completion_tokens));
                self.calls[call].settled_at_ns = Some(record.at_ns);
                self.settled[call] = true;
                self.last_settlement_ns = Some(record.at_ns);
            }
            TrajectoryEvent::ModelCallFailed(event) => {
                let call =
                    self.settleable_call(event.call.get(), line, log, "model_call_failed")?;
                self.settled[call] = true;
                self.last_settlement_ns = Some(record.at_ns);
            }
            TrajectoryEvent::FormatError(event) => {
                let call = self.settleable_call(event.call.get(), line, log, "format_error")?;
                // Every recorded payload resolves at import — the retained
                // rejected assembly's included: a corrupt or missing blob
                // refuses the whole trajectory here rather than surfacing
                // mid-run. The declared calls are never registered: rejected
                // output is never planned, and a retry may redeclare the same
                // provider-minted id (the fold's own rule).
                if let Some(message) = &event.message {
                    resolve_payload(resolver, message.reference(), line, log, "format_error")?;
                }
                for header in &event.tool_calls {
                    resolve_payload(resolver, header.args.reference(), line, log, "format_error")?;
                }
                self.settled[call] = true;
                self.last_settlement_ns = Some(record.at_ns);
            }
            TrajectoryEvent::BudgetRefused(_) => {
                self.require_started(log, line, "budget_refused")?;
            }
            TrajectoryEvent::ContextCompaction(event) => {
                self.require_started(log, line, "context_compaction")?;
                // The provider-rejected call settles here: the session
                // recovered by compaction instead of stopping, so a later
                // plan may follow.
                if let Some(call) = event.call {
                    let call = self.settleable_call(call.get(), line, log, "context_compaction")?;
                    self.settled[call] = true;
                    self.last_settlement_ns = Some(record.at_ns);
                }
                // The record carries the complete post-compaction native history;
                // its retained count must fit inside it, then every message is
                // re-pushed verbatim and the next call captures from the new base.
                let retained = event.retained as usize;
                if retained > event.history.len() {
                    return Err(error(
                        &log.path,
                        line,
                        "context_compaction",
                        "the retained count exceeds the recorded post-compaction history",
                    ));
                }
                for blob in &event.policy_records {
                    resolve_payload(
                        resolver,
                        blob.reference(),
                        line,
                        log,
                        "context_compaction policy record",
                    )?;
                }
                let mut wires = Vec::with_capacity(event.history.len());
                for blob in &event.history {
                    wires.push(resolve_payload(
                        resolver,
                        blob.reference(),
                        line,
                        log,
                        "context_compaction",
                    )?);
                }
                self.context_base = self.history.len();
                for wire in wires {
                    self.history.push(parse_message_wire(&wire, line, log)?);
                }
            }
            TrajectoryEvent::ToolCallPlanned(event) => {
                self.require_started(log, line, "tool_call_planned")?;
                let args = resolve_payload(
                    resolver,
                    event.args.reference(),
                    line,
                    log,
                    "tool_call_planned",
                )?;
                let declared = self
                    .latest_declared
                    .get(event.call_id.as_str())
                    .ok_or_else(|| {
                        error(
                            &log.path,
                            line,
                            "tool_call_planned",
                            "a tool call was planned without a declaration",
                        )
                    })?;
                if declared.0 != event.tool || declared.1 != args {
                    return Err(error(
                        &log.path,
                        line,
                        "tool_call_planned",
                        "a tool call plan disagrees with its declaration",
                    ));
                }
                if !self
                    .planned_tool_call_ids
                    .insert(event.call_id.as_str().to_owned())
                {
                    return Err(error(
                        &log.path,
                        line,
                        "tool_call_planned",
                        "a tool call was planned twice",
                    ));
                }
                if let Some(action) = self
                    .pending_actions
                    .iter_mut()
                    .find(|action| action.call_id == event.call_id.as_str())
                {
                    action.planned_at_ns = Some(record.at_ns);
                }
                self.observed_tool_count += 1;
            }
            TrajectoryEvent::ToolCallCompleted(event) => {
                self.require_started(log, line, "tool_call_completed")?;
                let output = resolve_payload(
                    resolver,
                    event.output.reference(),
                    line,
                    log,
                    "tool_call_completed",
                )?;
                if !self.planned_tool_call_ids.contains(event.call_id.as_str()) {
                    return Err(error(
                        &log.path,
                        line,
                        "tool_call_completed",
                        "a tool call completed without being planned",
                    ));
                }
                if !self
                    .completed_tool_call_ids
                    .insert(event.call_id.as_str().to_owned())
                {
                    return Err(error(
                        &log.path,
                        line,
                        "tool_call_completed",
                        "a tool call completed twice",
                    ));
                }
                if let Some(action) = self
                    .pending_actions
                    .iter_mut()
                    .find(|action| action.call_id == event.call_id.as_str())
                {
                    action.completed_at_ns = Some(record.at_ns);
                    action.duration_ns = Some(event.duration_ns);
                    action.output_blake3 = Some(blake3::hash(&output).to_hex().to_string());
                    (action.termination, action.exit_code) = match event.termination {
                        aiperf_core::model::agent::tool::ToolTermination::Exited { code } => {
                            (Some(ImportedToolTermination::Exited { code }), Some(code))
                        }
                        aiperf_core::model::agent::tool::ToolTermination::TimedOut { after_ns } => {
                            (Some(ImportedToolTermination::TimedOut { after_ns }), None)
                        }
                        aiperf_core::model::agent::tool::ToolTermination::Running { after_ns } => {
                            (Some(ImportedToolTermination::Running { after_ns }), None)
                        }
                        aiperf_core::model::agent::tool::ToolTermination::Denied { .. } => {
                            (Some(ImportedToolTermination::Denied), None)
                        }
                        aiperf_core::model::agent::tool::ToolTermination::ConfirmationAnswered => {
                            (Some(ImportedToolTermination::ConfirmationAnswered), None)
                        }
                        aiperf_core::model::agent::tool::ToolTermination::Interrupted => {
                            (Some(ImportedToolTermination::Interrupted), None)
                        }
                        aiperf_core::model::agent::tool::ToolTermination::SandboxLost => {
                            (Some(ImportedToolTermination::SandboxLost), None)
                        }
                    };
                }
                self.completed_tool_count += 1;
            }
            TrajectoryEvent::Waited(_) => {
                self.require_started(log, line, "waited")?;
            }
            TrajectoryEvent::ChildStarted(event) => {
                self.require_started(log, line, "child_started")?;
                self.child_refs.push((event.child, line));
            }
            TrajectoryEvent::ChildStopped(event) => {
                self.require_started(log, line, "child_stopped")?;
                self.child_refs.push((event.child, line));
            }
            TrajectoryEvent::Stopped(event) => {
                self.require_started(log, line, "stopped")?;
                self.stopped = true;
                self.stop_reason = Some(event.stop);
            }
        }
        Ok(())
    }

    fn require_started(
        &self,
        log: &ImportedAgentSourceFile,
        line: usize,
        label: &'static str,
    ) -> Result<(), ImportedAgentError> {
        if self.session_id.is_none() {
            return Err(error(
                &log.path,
                line,
                label,
                "the session's first record is not its started event",
            ));
        }
        Ok(())
    }

    /// Move every pending action onto its declaring model call, preserving
    /// declaration order.
    fn drain_pending_actions(&mut self) {
        if let Some(owner) = self.latest_declared_call {
            let mut drained: Vec<ImportedToolAction> = std::mem::take(&mut self.pending_actions);
            if let Some(call) = self.calls.get_mut(owner) {
                call.actions.append(&mut drained);
            }
        }
    }

    fn settleable_call(
        &self,
        call: u32,
        line: usize,
        log: &ImportedAgentSourceFile,
        label: &'static str,
    ) -> Result<usize, ImportedAgentError> {
        let index = call as usize;
        if index >= self.calls.len() {
            return Err(error(
                &log.path,
                line,
                label,
                "a model call settled without being planned",
            ));
        }
        if self.settled[index] {
            return Err(error(&log.path, line, label, "a model call settled twice"));
        }
        Ok(index)
    }

    /// Build the imported session. `paths` holds every fold in the trial
    /// for parent linkage.
    fn build(
        &self,
        path: &AgentPath,
        log: &ImportedAgentSourceFile,
        source_digest: &str,
        paths: &HashMap<AgentPath, SessionFold>,
    ) -> Result<ImportedAgentSession, ImportedAgentError> {
        let line = self.started_line.unwrap_or(0);
        let session_id = self.session_id.clone().ok_or_else(|| {
            error(
                &log.path,
                line,
                "started",
                "the session's first record is not its started event",
            )
        })?;
        if self.calls.is_empty() {
            return Err(error(&log.path, line, "started", "no inferred model calls"));
        }
        let parent = if path.is_root() {
            None
        } else {
            let parent_path = path.parent().ok_or_else(|| {
                error(
                    &log.path,
                    line,
                    "started",
                    "a child session has no parent path",
                )
            })?;
            let parent_fold = paths.get(&parent_path).ok_or_else(|| {
                error(
                    &log.path,
                    line,
                    "started",
                    "a child session's parent is missing from the trajectory",
                )
            })?;
            let parent_session_id = parent_fold.session_id.clone().ok_or_else(|| {
                error(
                    &log.path,
                    line,
                    "started",
                    "a child session's parent is missing from the trajectory",
                )
            })?;
            // The started arm refuses a non-root session without a parent
            // call, so a fold that reaches build always carries one.
            let parent_call = self.parent_call.as_ref().ok_or_else(|| {
                error(
                    &log.path,
                    line,
                    "started",
                    "a child session carries no parent call",
                )
            })?;
            // Mirror the Claude Code subagent rule: the parent call resolves
            // to exactly one tool call in the parent session.
            if !parent_fold
                .declared_tool_call_ids
                .contains(parent_call.as_str())
            {
                return Err(error(
                    &log.path,
                    line,
                    "started",
                    "a child session's parent call is not a parent tool call",
                ));
            }
            Some(ImportedSubagentParent {
                session_id: parent_session_id,
                tool_use_id: parent_call.as_str().to_owned(),
            })
        };
        Ok(ImportedAgentSession {
            session_id,
            source: ImportedAgentSource::AiperfTrajectory,
            source_path: log.path.clone(),
            source_digest: source_digest.to_owned(),
            model: None,
            atif: None,
            system_prompt: None,
            cwd_present: false,
            git_branch_present: false,
            parent,
            request_history: self.history.clone(),
            calls: self.calls.clone(),
            observed_tool_count: self.observed_tool_count,
            completed_tool_count: self.completed_tool_count,
            ignored_record_count: 0,
            omitted_reasoning_count: 0,
            tool_results_complete: self.observed_tool_count == self.completed_tool_count,
            stop_reason: self.stop_reason,
        })
    }
}

/// Resolve one stored payload through the digest-verifying resolver.
fn resolve_payload(
    resolver: &FileBlobResolver,
    reference: BlobRef,
    line: usize,
    log: &ImportedAgentSourceFile,
    label: &'static str,
) -> Result<Bytes, ImportedAgentError> {
    resolver.resolve(&reference).map_err(|_| {
        let failure = error(
            &log.path,
            line,
            label,
            "a referenced payload is missing or failed integrity verification",
        );
        // The sequence number is non-content metadata: it locates the payload
        // without echoing it.
        match reference {
            BlobRef::Stored { blob_seq, .. } => failure.with_blob_seq(blob_seq),
            BlobRef::Elided { .. } => failure,
        }
    })
}

/// Parse one recorded request-message wire: a JSON object with a non-empty
/// string `role`. The exact bytes are retained verbatim; only the role is
/// inspected.
fn parse_message_wire(
    wire: &Bytes,
    line: usize,
    log: &ImportedAgentSourceFile,
) -> Result<RawJsonMessage, ImportedAgentError> {
    let value: Value = serde_json::from_slice(wire)
        .map_err(|_| error(&log.path, line, "model_call_planned", "invalid JSON"))?;
    let role = value
        .as_object()
        .and_then(|object| object.get("role"))
        .and_then(Value::as_str)
        .filter(|role| !role.is_empty())
        .ok_or_else(|| {
            error(
                &log.path,
                line,
                "model_call_planned",
                "a recorded request message has no role",
            )
        })?;
    Ok(RawJsonMessage {
        role: role.to_owned(),
        wire: wire.clone(),
    })
}

/// Validate one recorded `tools` array: every entry is an object with
/// `type: "function"` and an object `function` member, matching the
/// request-plane serializer's output shape.
fn validate_tools_wire(
    wire: &Bytes,
    line: usize,
    log: &ImportedAgentSourceFile,
) -> Result<(), ImportedAgentError> {
    let value: Value = serde_json::from_slice(wire)
        .map_err(|_| error(&log.path, line, "model_call_planned", "invalid JSON"))?;
    let entries = value.as_array().ok_or_else(|| {
        error(
            &log.path,
            line,
            "model_call_planned",
            "the recorded tools payload is not an array",
        )
    })?;
    let valid = entries.iter().all(|entry| {
        entry
            .as_object()
            .is_some_and(|object| object.get("type").and_then(Value::as_str) == Some("function"))
            && entry.get("function").is_some_and(Value::is_object)
    });
    if !valid {
        return Err(error(
            &log.path,
            line,
            "model_call_planned",
            "the recorded tools payload is not a function array",
        ));
    }
    Ok(())
}

/// The recorded sampling payload; absent fields select provider defaults.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SamplingWire {
    #[serde(default, deserialize_with = "sampling_value")]
    max_tokens: Option<u32>,
    #[serde(default, deserialize_with = "sampling_value")]
    temperature: Option<f64>,
}

fn sampling_value<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// A validated sampling blob and its replay projection.
struct DecodedSampling {
    /// The recorded cap, cross-checked against the planned call's cap; `None`
    /// preserves the recorded server default without a replay fallback.
    max_tokens: Option<u32>,
    /// The replay's additional request body: `{"temperature":…}` when authored,
    /// otherwise `{}` to preserve omission. The per-call token cap lowers
    /// separately onto the node's own `max_tokens`.
    additional_body_wire: Bytes,
}

/// Decode the sampling blob, requiring the request-plane serializer's exact
/// optional-key shape and finite values.
fn decode_sampling_wire(
    wire: &Bytes,
    line: usize,
    log: &ImportedAgentSourceFile,
) -> Result<DecodedSampling, ImportedAgentError> {
    let invalid = || {
        error(
            &log.path,
            line,
            "model_call_planned",
            "the recorded sampling payload is invalid",
        )
    };
    let sampling: SamplingWire = serde_json::from_slice(wire).map_err(|_| invalid())?;
    if sampling.max_tokens == Some(0)
        || sampling
            .temperature
            .is_some_and(|value| !value.is_finite() || value < 0.0)
    {
        return Err(invalid());
    }
    let mut body = serde_json::Map::new();
    if let Some(temperature) = sampling.temperature {
        body.insert("temperature".to_owned(), Value::from(temperature));
    }
    // An empty or one-key object of a finite f64 cannot fail to serialize.
    let additional_body_wire =
        Bytes::from(serde_json::to_vec(&Value::Object(body)).map_err(|_| invalid())?);
    Ok(DecodedSampling {
        max_tokens: sampling.max_tokens,
        additional_body_wire,
    })
}

/// Create an `ImportedAgentError` pinned to the trajectory source.
fn error(
    path: &Path,
    line: usize,
    record_label: &'static str,
    detail: &'static str,
) -> ImportedAgentError {
    ImportedAgentError::new(path, line, SOURCE, record_label, detail)
}
