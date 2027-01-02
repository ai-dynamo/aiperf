// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded Harbor ATIF string-content projection into recorded-agent graph.
//!
//! Pinned Harbor @ bf991e49: its trajectory, step, agent, tool_call,
//! observation, observation_result, metrics, content, and
//! subagent_trajectory_ref models. The DTO key sets mirror Harbor's
//! `extra = "forbid"` models with their explicit `extra` members.

use std::collections::HashSet;
use std::io::Read;

use bytes::Bytes;
use chrono::{DateTime, NaiveDate, NaiveDateTime};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use aiperf_core::config::model::dataset::AtifAggregatedStepPolicy;

use super::{
    ImportedAgentError, ImportedAgentReadSet, ImportedAgentSession, ImportedAgentSource,
    ImportedAtifFidelity, ImportedModelCall, ImportedRequestHistory, ImportedSessionFamily,
    ImportedToolAction, RawJsonMessage,
};

/// The reader's step budget; a written document over it is refused on import.
pub const MAX_ATIF_STEPS: usize = 4_096;
/// The reader's JSON nesting depth budget.
pub const MAX_ATIF_DEPTH: usize = 64;
/// The reader's cumulative replayed-window byte budget.
pub const MAX_ATIF_REPLAY_BYTES: usize = 64 * 1024 * 1024;

// Harbor descriptive fields are decoded for schema admission but not sent to the endpoint.
// `schema_version` is decoded as a defaulted Value so an absent or
// non-string marker is refused with a named diagnostic instead of a generic
// DTO failure; `step` Value fields get the same treatment for the same reason.
#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trajectory {
    #[serde(default)]
    schema_version: Value,
    session_id: Option<String>,
    trajectory_id: Option<String>,
    agent: Agent,
    steps: Vec<Step>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    final_metrics: Option<Map<String, Value>>,
    #[serde(default)]
    continued_trajectory_ref: Option<String>,
    #[serde(default)]
    extra: Option<Map<String, Value>>,
    #[serde(default)]
    subagent_trajectories: Option<Vec<Value>>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Agent {
    name: String,
    version: String,
    model_name: Option<String>,
    tool_definitions: Option<Vec<Value>>,
    #[serde(default)]
    extra: Option<Map<String, Value>>,
}

// `source`, `message`, `step_id` and `llm_call_count` decode as Values so the
// validator names the violated contract instead of surfacing a generic DTO
// type error.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Step {
    step_id: Value,
    source: Value,
    message: Value,
    #[serde(default)]
    llm_call_count: Option<Value>,
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    observation: Option<Observation>,
    #[serde(default)]
    metrics: Option<Value>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    timestamp: Option<String>,
    #[serde(default)]
    is_copied_context: Option<bool>,
    #[serde(default)]
    extra: Option<Map<String, Value>>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolCall {
    tool_call_id: String,
    function_name: String,
    arguments: Map<String, Value>,
    #[serde(default)]
    extra: Option<Map<String, Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    results: Vec<ObservationResult>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationResult {
    source_call_id: Option<String>,
    content: Option<Value>,
    #[serde(default)]
    subagent_trajectory_ref: Option<Vec<Value>>,
    #[serde(default)]
    extra: Option<Map<String, Value>>,
}

/// Whether the result carries the aiperf export's `confirmation_answered`
/// termination label (`extra.aiperf_termination`): the shell presets'
/// double-confirm answer to a first `submit`, which never settled. Only that
/// label changes completion semantics; other labels describe outcomes the
/// content-only projection cannot reconstruct (a denial's reason, a
/// timeout's window) and still prove the recorded observation exists.
fn confirmation_labelled(result: &ObservationResult) -> bool {
    result
        .extra
        .as_ref()
        .and_then(|extra| extra.get("aiperf_termination"))
        .and_then(Value::as_str)
        == Some("confirmation_answered")
}

struct AtifStepCounts {
    aggregated_steps: u64,
    copied_context_steps: u64,
    non_tool_observations: u64,
    subagent_trajectory_refs: u64,
    context_boundaries_honored: u64,
}

/// The RFC context-management boundary carried by a system step's
/// `extra.context_management` marker (pinned ATIF RFC, "Context Management
/// Convention").
#[derive(Clone, Copy, PartialEq, Eq)]
enum ContextBoundary {
    /// The boundary step's observation content replaces all prior context.
    Replace,
    /// The step's content is added to the existing context.
    Append,
}

/// Validate a step's `context_management` marker, when present.
///
/// The convention is defined for system steps only; a marker anywhere else is
/// refused. `truncate` is refused because the trimmed remainder is not
/// recoverable from the trajectory, and unknown `type`/`boundary` values fail
/// closed rather than guessing at the producer's reset semantics. Marker
/// values are producer-controlled strings, so refusals name the violated
/// contract, never the value.
fn parse_context_boundary(
    path: &std::path::Path,
    index: usize,
    extra: Option<&Map<String, Value>>,
    source: &str,
) -> Result<Option<ContextBoundary>, ImportedAgentError> {
    let Some(marker) = extra.and_then(|extra| extra.get("context_management")) else {
        return Ok(None);
    };
    if source != "system" {
        return Err(step_err(
            path,
            index,
            "ATIF context_management marker on a non-system step",
        ));
    }
    let marker = marker
        .as_object()
        .ok_or_else(|| step_err(path, index, "invalid ATIF context_management marker"))?;
    let kind = marker
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| step_err(path, index, "invalid ATIF context_management marker"))?;
    if !matches!(kind, "compaction" | "pruning" | "injection") {
        return Err(step_err(
            path,
            index,
            "unsupported ATIF context_management type",
        ));
    }
    match marker.get("boundary").and_then(Value::as_str) {
        Some("replace") => Ok(Some(ContextBoundary::Replace)),
        Some("append") => Ok(Some(ContextBoundary::Append)),
        Some("truncate") => Err(step_err(
            path,
            index,
            "ATIF truncate context boundaries are unsupported",
        )),
        _ => Err(step_err(
            path,
            index,
            "unsupported ATIF context_management boundary",
        )),
    }
}

/// Return whether a decoded document carries the supported ATIF discovery shape.
pub(super) fn has_supported_atif_trajectory_shape(value: &Value) -> bool {
    value
        .get("schema_version")
        .and_then(Value::as_str)
        .is_some_and(is_supported_atif_schema_version)
        && value.get("agent").is_some_and(Value::is_object)
        && value.get("steps").is_some_and(Value::is_array)
}

fn is_supported_atif_schema_version(version: &str) -> bool {
    matches!(version, "ATIF-v1.6" | "ATIF-v1.7" | "ATIF-v1.8")
}

/// Parse every selected ATIF document into the provider-neutral session IR.
///
/// A refused step refuses the whole trajectory: the function returns an error
/// before any call history is emitted, so a replayed history is never silently
/// incomplete.
pub(super) fn parse_atif_read_set(
    read_set: &ImportedAgentReadSet,
    policy: AtifAggregatedStepPolicy,
) -> Result<Vec<ImportedAgentSession>, ImportedAgentError> {
    let mut sessions = Vec::with_capacity(read_set.files.len());
    for file in &read_set.files {
        if file.family != ImportedSessionFamily::Session {
            return Err(ImportedAgentError::new(
                &file.path,
                0,
                "harbor_atif",
                "message",
                "payload and subagent files are invalid for Harbor ATIF imports",
            ));
        }
        sessions.push(parse_atif_trajectory(read_set, file, policy)?);
    }
    // ATIF scopes session_id to the logical run: continuation segments and
    // embedded-sibling exports of one run may share it. Distinct files keep
    // distinct traces, so colliding identities gain a deterministic
    // content-keyed suffix rather than refusing the selection.
    let mut counts = std::collections::HashMap::<String, usize>::new();
    for session in &sessions {
        *counts.entry(session.session_id.clone()).or_default() += 1;
    }
    let duplicated: HashSet<String> = counts
        .into_iter()
        .filter(|(_, count)| *count > 1)
        .map(|(id, _)| id)
        .collect();
    for session in &mut sessions {
        if duplicated.contains(&session.session_id) {
            let suffixed = format!("{}#{}", session.session_id, &session.source_digest[..8]);
            // The authored identity already passed the identifier alphabet
            // check (ASCII-only), so byte-capping the prefix is char-safe and
            // keeps the suffixed trace id inside the same 256-byte bound.
            if super::is_valid_identifier(&suffixed) {
                session.session_id = suffixed;
            } else {
                let cap = 256 - 9;
                session.session_id = format!(
                    "{}#{}",
                    &session.session_id[..cap],
                    &session.source_digest[..8]
                );
            }
        }
    }
    super::validate_unique_session_ids(sessions)
}

fn parse_atif_trajectory(
    read_set: &ImportedAgentReadSet,
    file: &super::ImportedAgentSourceFile,
    policy: AtifAggregatedStepPolicy,
) -> Result<ImportedAgentSession, ImportedAgentError> {
    let mut bytes = Vec::new();
    super::discovery::open_atif_read_set_file(read_set, file)?
        .take(super::discovery::ATIF_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| err(&file.path, "cannot read ATIF source"))?;
    if bytes.len() as u64 > super::discovery::ATIF_MAX_BYTES {
        return Err(err(
            &file.path,
            "ATIF byte budget exceeded (8 MiB per trajectory)",
        ));
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|source| {
        // serde's own recursion limit (128) is deeper than the 64-level
        // budget, so a document tripping it certainly exceeds the budget;
        // name the budget rather than serde's limit. serde_json exposes no
        // typed recursion accessor, so match its stable Display prefix (the
        // >128-level test pins the pinned dependency's wording).
        if source.to_string().starts_with("recursion limit exceeded") {
            err(&file.path, "ATIF depth budget exceeded (64 levels)")
        } else {
            err(&file.path, "invalid ATIF JSON")
        }
    })?;
    refuse_beyond_depth(&file.path, &value)?;
    if value
        .get("steps")
        .and_then(Value::as_array)
        .is_some_and(|steps| steps.len() > MAX_ATIF_STEPS)
    {
        return Err(err(&file.path, "ATIF step budget exceeded (4096 steps)"));
    }
    let trajectory: Trajectory = serde_json::from_value(value)
        .map_err(|_| err(&file.path, "invalid ATIF trajectory fields"))?;
    let source_version = match &trajectory.schema_version {
        Value::Null => return Err(err(&file.path, "missing ATIF schema_version")),
        // ATIF-v1.6 is admitted on the Harbor oracle's own evidence: the
        // vendored terminus-2 goldens (upstream's recorded producer output)
        // declare it and import with identical step/observation semantics.
        // Later versions stay fail-closed — their semantics are unverified.
        Value::String(version) if is_supported_atif_schema_version(version) => version.clone(),
        Value::String(_) => {
            return Err(err(
                &file.path,
                "unsupported ATIF schema_version (expected ATIF-v1.6 through ATIF-v1.8)",
            ));
        }
        _ => return Err(err(&file.path, "invalid ATIF schema_version")),
    };
    if trajectory.steps.is_empty() {
        return Err(err(&file.path, "ATIF trajectory has no steps"));
    }
    if trajectory.steps.len() > MAX_ATIF_STEPS {
        return Err(err(&file.path, "ATIF step budget exceeded (4096 steps)"));
    }
    if trajectory
        .subagent_trajectories
        .as_ref()
        .is_some_and(|subagents| !subagents.is_empty())
    {
        // Embedded subagent trajectories carry their own steps and call counts;
        // importing only the parent would silently drop delegated work.
        return Err(err(
            &file.path,
            "ATIF embedded subagent trajectories are not imported",
        ));
    }
    if trajectory
        .agent
        .model_name
        .as_ref()
        .is_some_and(|name| name.len() > 256)
    {
        return Err(err(&file.path, "ATIF model name exceeds 256 bytes"));
    }
    let digest = blake3::hash(&bytes).to_hex().to_string();
    // Harbor documents trajectory_id as the per-document unique key and
    // session_id as the run-scoped shared identity; the replay trace id is a
    // per-document identity, so trajectory_id wins when both are present.
    let session_id = trajectory
        .trajectory_id
        .or(trajectory.session_id)
        .unwrap_or_else(|| format!("atif-{}", &digest[..16]));
    if !super::is_valid_identifier(&session_id) {
        return Err(err(&file.path, "invalid ATIF session identifier"));
    }
    let tools = project_tool_definitions(&file.path, trajectory.agent.tool_definitions)?;
    let agent_model_name = trajectory.agent.model_name;
    let continued_trajectory_ref = trajectory.continued_trajectory_ref.is_some();
    // ATIF-v1.6 records anonymous observation results (no source_call_id):
    // the terminus producer correlates them positionally within the step.
    let mut projection = StepProjection::new(tools, source_version == "ATIF-v1.6");
    for (index, step) in trajectory.steps.into_iter().enumerate() {
        projection.accept(&file.path, index, step, policy)?;
    }
    projection.finish(
        file,
        agent_model_name,
        continued_trajectory_ref,
        session_id,
        digest,
        source_version,
    )
}

/// Iterative JSON depth budget (the serde recursion limit is only a backstop).
fn refuse_beyond_depth(path: &std::path::Path, value: &Value) -> Result<(), ImportedAgentError> {
    let mut pending = vec![(value, 1_usize)];
    while let Some((item, depth)) = pending.pop() {
        if depth > MAX_ATIF_DEPTH {
            return Err(err(path, "ATIF depth budget exceeded (64 levels)"));
        }
        match item {
            Value::Array(items) => pending.extend(items.iter().map(|item| (item, depth + 1))),
            Value::Object(items) => pending.extend(items.values().map(|item| (item, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

/// Project recorded tool definitions verbatim, only when present.
///
/// ATIF types `agent.tool_definitions` as arbitrary objects following OpenAI's
/// function-calling schema; the importer forwards the recorded array unchanged
/// and refuses only entries that are not objects at all. An empty recorded
/// array projects as absent.
fn project_tool_definitions(
    path: &std::path::Path,
    definitions: Option<Vec<Value>>,
) -> Result<Option<Bytes>, ImportedAgentError> {
    let Some(definitions) = definitions else {
        return Ok(None);
    };
    if definitions.iter().any(|tool| !tool.is_object()) {
        return Err(err(path, "ATIF tool definition is not an object"));
    }
    if definitions.is_empty() {
        return Ok(None);
    }
    serde_json::to_vec(&definitions)
        .map(|wire| Some(Bytes::from(wire)))
        .map_err(|_| err(path, "cannot serialize ATIF tool definitions"))
}

struct StepProjection {
    tools: Option<Bytes>,
    history: ImportedRequestHistory,
    /// Window start for the next captured call: zero until a `replace`
    /// context boundary moves it past the pre-boundary steps.
    context_base: usize,
    /// `byte_prefix[i]` is the serialized byte total of `messages[..i]`, so a
    /// call window's replayed bytes are a subtraction, not a rescan.
    byte_prefix: Vec<usize>,
    replay_bytes: usize,
    calls: Vec<ImportedModelCall>,
    seen_tool_ids: HashSet<String>,
    /// ATIF-v1.6 positional observation correlation (anonymous results match
    /// the step's single unmatched call); v1.7+ correlate by source_call_id.
    positional_observations: bool,
    observed_tool_count: u64,
    completed_tool_count: u64,
    omitted_reasoning_count: u64,
    tool_results_complete: bool,
    has_inferred_call_count: bool,
    ignored_empty_results: u64,
    counts: AtifStepCounts,
}

impl StepProjection {
    fn new(tools: Option<Bytes>, positional_observations: bool) -> Self {
        Self {
            tools,
            positional_observations,
            history: ImportedRequestHistory::default(),
            context_base: 0,
            byte_prefix: vec![0],
            replay_bytes: 0,
            calls: Vec::new(),
            seen_tool_ids: HashSet::new(),
            observed_tool_count: 0,
            completed_tool_count: 0,
            omitted_reasoning_count: 0,
            tool_results_complete: true,
            has_inferred_call_count: false,
            ignored_empty_results: 0,
            counts: AtifStepCounts {
                aggregated_steps: 0,
                copied_context_steps: 0,
                non_tool_observations: 0,
                subagent_trajectory_refs: 0,
                context_boundaries_honored: 0,
            },
        }
    }

    fn accept(
        &mut self,
        path: &std::path::Path,
        index: usize,
        mut step: Step,
        policy: AtifAggregatedStepPolicy,
    ) -> Result<(), ImportedAgentError> {
        if step.step_id.as_u64() != Some((index + 1) as u64) {
            return Err(step_err(
                path,
                index,
                "ATIF step_id must be sequential from 1",
            ));
        }
        let source = step
            .source
            .as_str()
            .ok_or_else(|| step_err(path, index, "invalid ATIF step source"))?;
        let message = step.message.as_str().ok_or_else(|| {
            step_err(
                path,
                index,
                "ATIF multimodal message content is unsupported",
            )
        })?;
        if step
            .model_name
            .as_ref()
            .is_some_and(|name| name.len() > 256)
        {
            return Err(step_err(path, index, "ATIF model name exceeds 256 bytes"));
        }
        if let Some(timestamp) = step.timestamp.as_deref() {
            // Harbor validates with datetime.fromisoformat; accept its shapes,
            // including second-less naive datetimes and date-only values.
            let is_valid = DateTime::parse_from_rfc3339(timestamp).is_ok()
                || NaiveDateTime::parse_from_str(timestamp, "%Y-%m-%dT%H:%M:%S%.f").is_ok()
                || NaiveDateTime::parse_from_str(timestamp, "%Y-%m-%dT%H:%M").is_ok()
                || NaiveDateTime::parse_from_str(timestamp, "%Y-%m-%d %H:%M:%S%.f").is_ok()
                || NaiveDateTime::parse_from_str(timestamp, "%Y-%m-%d %H:%M").is_ok()
                || NaiveDate::parse_from_str(timestamp, "%Y-%m-%d").is_ok();
            if !is_valid {
                return Err(step_err(path, index, "invalid ATIF ISO timestamp"));
            }
        }
        if step
            .reasoning_effort
            .as_ref()
            .is_some_and(|effort| !matches!(effort, Value::String(_) | Value::Number(_)))
            || step
                .metrics
                .as_ref()
                .is_some_and(|metrics| !metrics.is_object())
        {
            return Err(step_err(
                path,
                index,
                "invalid ATIF reasoning effort or metrics",
            ));
        }
        let boundary = parse_context_boundary(path, index, step.extra.as_ref(), source)?;
        let llm_call_count = match step.llm_call_count.as_ref() {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_u64()
                    .ok_or_else(|| step_err(path, index, "invalid ATIF llm_call_count"))?,
            ),
        };
        // Copied context (ATIF v1.5) was recorded by a previous trajectory and
        // is context for this one; an explicit count always wins over the
        // inference from the copy marker.
        let is_copied_context = step.is_copied_context == Some(true);
        if is_copied_context {
            self.counts.copied_context_steps += 1;
        }
        if step.reasoning_content.is_some() {
            self.omitted_reasoning_count += 1;
        }
        let count = match llm_call_count {
            Some(count) => count,
            None if is_copied_context => 0,
            None if source == "agent" => {
                self.has_inferred_call_count = true;
                1
            }
            None => 0,
        };
        if source != "agent"
            && (count != 0
                || step.tool_calls.is_some()
                || step.metrics.is_some()
                || step.reasoning_content.is_some()
                || step.model_name.is_some()
                || step.reasoning_effort.is_some())
        {
            if count > 1 {
                // The lossy opt-in reconstructs aggregated agent steps only; a
                // non-agent step can never carry a multi-call count.
                let mut error = step_err(path, index, "non-agent ATIF step has llm_call_count > 1");
                error.aggregated_step = Some((index, count));
                return Err(error);
            }
            return Err(step_err(
                path,
                index,
                "non-agent ATIF step has model-only fields",
            ));
        }
        if count > 1 && policy.is_refuse() {
            let mut error = step_err(
                path,
                index,
                "aggregated ATIF step refuses whole trajectory (opt in to lossy replay with dataset.graph.atif_aggregated_steps=reconstruct or --graph-atif-aggregated-steps reconstruct)",
            );
            error.aggregated_step = Some((index, count));
            return Err(error);
        }
        if count == 0 && source == "agent" && llm_call_count == Some(0) {
            // Harbor forbids metrics/reasoning on a deterministic dispatch.
            if step.metrics.is_some() || step.reasoning_content.is_some() {
                return Err(step_err(
                    path,
                    index,
                    "zero-call ATIF step has model-only fields",
                ));
            }
        }
        match source {
            "user" | "system" => {
                if boundary == Some(ContextBoundary::Replace) {
                    // RFC normative context boundary rule: a post-boundary
                    // step's context is the boundary step's observation
                    // content plus the later turns; the pre-boundary steps
                    // stay in the trajectory for auditability but never enter
                    // a post-boundary request window. The boundary step's own
                    // descriptive message is transformation metadata, not
                    // model input, so it is counted as ignored rather than
                    // projected. The tool-call identity namespace resets with
                    // the replaced context: a post-boundary step that
                    // re-presents retained messages redeclares their calls,
                    // and correlation only ever lives within one window.
                    self.context_base = self.history.len();
                    self.seen_tool_ids.clear();
                    self.counts.context_boundaries_honored += 1;
                    self.ignored_empty_results += 1;
                    if let Some(observation) = step.observation {
                        self.accept_observation(path, index, observation, &HashSet::new())?;
                    }
                } else {
                    self.push_message(
                        path,
                        index,
                        source,
                        json!({"role": source, "content": message}),
                    )?;
                    if let Some(observation) = step.observation {
                        self.accept_observation(path, index, observation, &HashSet::new())?;
                    }
                }
            }
            "agent" => {
                let is_call = count >= 1;
                let is_aggregated = count > 1;
                if is_aggregated {
                    self.counts.aggregated_steps += 1;
                }
                if is_call {
                    if self.history.len() == self.context_base {
                        return Err(step_err(
                            path,
                            index,
                            "ATIF model call has an empty request history",
                        ));
                    }
                    let window_bytes =
                        self.byte_prefix[self.history.len()] - self.byte_prefix[self.context_base];
                    self.replay_bytes = self
                        .replay_bytes
                        .checked_add(window_bytes)
                        .and_then(|bytes| {
                            bytes.checked_add(self.tools.as_ref().map_or(0, Bytes::len))
                        })
                        .ok_or_else(|| {
                            step_err(
                                path,
                                index,
                                "ATIF cumulative replay budget exceeded (64 MiB)",
                            )
                        })?;
                    if self.replay_bytes > MAX_ATIF_REPLAY_BYTES {
                        return Err(step_err(
                            path,
                            index,
                            "ATIF cumulative replay budget exceeded (64 MiB)",
                        ));
                    }
                    self.history.capture_call_from(self.context_base);
                    self.calls.push(ImportedModelCall {
                        source_id: format!("step_{}", index + 1),
                        request_messages: Vec::new(),
                        model: step.model_name.take(),
                        delay_after_previous_us: None,
                        tool_schema_available: self.tools.is_some(),
                        output_tokens: step
                            .metrics
                            .as_ref()
                            .and_then(|metrics| metrics.get("completion_tokens"))
                            .and_then(Value::as_u64),
                        aggregated_step: is_aggregated,
                        wire: None,
                        actions: Vec::new(),
                        started_at_ns: None,
                        settled_at_ns: None,
                    });
                }
                let mut wire = json!({"role": "assistant", "content": message});
                let mut current_ids = HashSet::new();
                if let Some(tool_calls) = step.tool_calls {
                    let mut projected = Vec::with_capacity(tool_calls.len());
                    let mut actions = Vec::with_capacity(tool_calls.len());
                    for call in tool_calls {
                        if call.function_name.is_empty()
                            || call.function_name.len() > 64
                            || call.tool_call_id.is_empty()
                            || call.tool_call_id.len() > 256
                        {
                            return Err(step_err(path, index, "invalid ATIF tool call"));
                        }
                        if !self.seen_tool_ids.insert(call.tool_call_id.clone()) {
                            return Err(step_err(
                                path,
                                index,
                                "duplicate ATIF tool call identifier",
                            ));
                        }
                        current_ids.insert(call.tool_call_id.clone());
                        projected.push(json!({
                            "id": call.tool_call_id, "type": "function",
                            "function": {"name": call.function_name,
                                "arguments": serde_json::to_string(&call.arguments)
                                    .map_err(|_| step_err(path, index, "invalid ATIF tool arguments"))?}
                        }));
                        // The replay action carries only what ATIF records:
                        // identity, function, and the shell command when the
                        // invocation is shell-shaped. ATIF has no per-tool
                        // timing or termination facts; the replacement timing
                        // model labels that evidence unknown rather than
                        // measuring a synthetic zero.
                        actions.push(ImportedToolAction {
                            call_id: call.tool_call_id.clone(),
                            tool: call.function_name.clone(),
                            command: call
                                .arguments
                                .get("command")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                            planned_at_ns: None,
                            completed_at_ns: None,
                            duration_ns: None,
                            termination: None,
                            exit_code: None,
                            output_blake3: None,
                        });
                        self.observed_tool_count += 1;
                    }
                    if !projected.is_empty() {
                        wire["tool_calls"] = Value::Array(projected);
                    }
                    // Replay actions belong to the step's own model call. A
                    // zero-call step's tool declarations stay context-only:
                    // they project the assistant/tool messages but never
                    // create replay tool nodes.
                    if is_call && !actions.is_empty() {
                        let call = self.calls.last_mut().ok_or_else(|| {
                            step_err(path, index, "a calling step recorded no model call")
                        })?;
                        call.actions = actions;
                    }
                }
                self.push_message(path, index, "assistant", wire)?;
                if let Some(observation) = step.observation {
                    self.accept_observation(path, index, observation, &current_ids)?;
                } else if !current_ids.is_empty() {
                    self.tool_results_complete = false;
                }
            }
            _ => return Err(step_err(path, index, "unsupported ATIF step source")),
        }
        Ok(())
    }

    /// Project one step's observation results.
    ///
    /// A result correlated to a same-step tool call becomes a `tool` message.
    /// A result without a `source_call_id` is environment feedback and becomes
    /// a `user` message; a result carrying only subagent trajectory references
    /// contributes no message (the referenced trajectories import on their own)
    /// and is counted. Missing results never invent a body: they mark the
    /// trajectory `tool_results_complete=false` instead, and a correlated
    /// result that recorded no content refuses the trajectory rather than
    /// inventing one. A record holding neither content nor a reference is
    /// empty and counted as ignored.
    fn accept_observation(
        &mut self,
        path: &std::path::Path,
        index: usize,
        observation: Observation,
        current_ids: &HashSet<String>,
    ) -> Result<(), ImportedAgentError> {
        let mut matched = HashSet::new();
        for result in observation.results {
            if let Some(refs) = result.subagent_trajectory_ref.as_ref() {
                self.counts.subagent_trajectory_refs += refs.len() as u64;
                if result.content.is_none() && result.source_call_id.is_none() {
                    continue;
                }
            }
            if result.content.is_none() {
                if result.source_call_id.is_some() {
                    return Err(step_err(
                        path,
                        index,
                        "ATIF tool observation has no recorded content",
                    ));
                }
                self.ignored_empty_results += 1;
                continue;
            }
            let content = match result.content.as_ref() {
                Some(Value::String(content)) => content.as_str(),
                Some(Value::Array(_)) => {
                    return Err(step_err(
                        path,
                        index,
                        "ATIF multimodal observation content is unsupported",
                    ));
                }
                _ => {
                    return Err(step_err(
                        path,
                        index,
                        "ATIF observation content must be a string",
                    ));
                }
            };
            if let Some(id) = result.source_call_id.as_ref() {
                if !current_ids.contains(id) {
                    return Err(step_err(
                        path,
                        index,
                        "ATIF observation references an unknown tool call",
                    ));
                }
                if !matched.insert(id.clone()) {
                    return Err(step_err(path, index, "duplicate ATIF tool observation"));
                }
                // A matched observation proves completion without recording
                // an exit code, so the action completes as `Completed` and
                // the disposition becomes execute (or submit), never
                // interrupted. The observation content is an agent-rendered
                // view (the Harbor terminus producer wraps it in terminal
                // decorations — `New Terminal Output:\n\nroot@...# <cmd>`),
                // never raw stdout, so no output digest is retained and no
                // divergence is claimed: unknown is not a mismatch. One
                // exception: the aiperf export labels a non-settling
                // termination on the result (`extra.aiperf_termination`), and
                // the shell presets' confirmation-answered submit (the
                // double-confirm answer) is no completion — the playback
                // continued, so the replay must not stop at it.
                if let Some(action) = self
                    .calls
                    .last_mut()
                    .and_then(|call| call.actions.iter_mut().find(|a| a.call_id == *id))
                    && action.termination.is_none()
                {
                    action.termination = Some(match confirmation_labelled(&result) {
                        true => super::ImportedToolTermination::ConfirmationAnswered,
                        false => super::ImportedToolTermination::Completed,
                    });
                }
                self.completed_tool_count += 1;
                self.push_message(
                    path,
                    index,
                    "tool",
                    json!({"role": "tool", "tool_call_id": id, "content": content}),
                )?;
            } else {
                // ATIF-v1.6 records anonymous results: within one step an
                // anonymous result correlates to the step's single
                // still-unmatched call (the Harbor terminus producer's
                // one-call-one-result shape). A step with several unmatched
                // calls stays uncorrelated — the result projects as
                // environment feedback and the step's completion is unknown,
                // never a guessed match.
                let positional_match = if self.positional_observations {
                    let mut unmatched = current_ids.iter().filter(|id| !matched.contains(*id));
                    match (unmatched.next(), unmatched.next()) {
                        (Some(id), None) => Some(id.clone()),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(id) = positional_match {
                    matched.insert(id.clone());
                    if let Some(action) = self
                        .calls
                        .last_mut()
                        .and_then(|call| call.actions.iter_mut().find(|a| a.call_id == id))
                        && action.termination.is_none()
                    {
                        action.termination = Some(super::ImportedToolTermination::Completed);
                    }
                    self.completed_tool_count += 1;
                    self.push_message(
                        path,
                        index,
                        "tool",
                        json!({"role": "tool", "tool_call_id": id, "content": content}),
                    )?;
                } else {
                    self.counts.non_tool_observations += 1;
                    self.push_message(
                        path,
                        index,
                        "user",
                        json!({"role": "user", "content": content}),
                    )?;
                }
            }
        }
        if matched.len() != current_ids.len() {
            self.tool_results_complete = false;
        }
        Ok(())
    }

    fn push_message(
        &mut self,
        path: &std::path::Path,
        index: usize,
        role: &str,
        message: Value,
    ) -> Result<(), ImportedAgentError> {
        let wire = serde_json::to_vec(&message)
            .map_err(|_| step_err(path, index, "cannot serialize ATIF message"))?;
        let total = self
            .byte_prefix
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(wire.len())
            .ok_or_else(|| {
                step_err(
                    path,
                    index,
                    "ATIF cumulative replay budget exceeded (64 MiB)",
                )
            })?;
        self.byte_prefix.push(total);
        self.history.push(RawJsonMessage {
            role: role.to_owned(),
            wire: Bytes::from(wire),
        });
        Ok(())
    }

    fn finish(
        mut self,
        file: &super::ImportedAgentSourceFile,
        agent_model_name: Option<String>,
        continued_trajectory_ref: bool,
        session_id: String,
        digest: String,
        source_version: String,
    ) -> Result<ImportedAgentSession, ImportedAgentError> {
        if self.calls.is_empty() {
            return Err(err(&file.path, "ATIF trajectory contains no model calls"));
        }
        self.history.truncate_after_last_call();
        Ok(ImportedAgentSession {
            session_id,
            source: ImportedAgentSource::HarborAtif,
            source_path: file.path.clone(),
            source_digest: digest,
            model: agent_model_name,
            atif: Some(ImportedAtifFidelity {
                source_version,
                call_count_inferred: self.has_inferred_call_count,
                tool_definitions: self.tools,
                aggregated_steps: self.counts.aggregated_steps,
                copied_context_steps: self.counts.copied_context_steps,
                non_tool_observations: self.counts.non_tool_observations,
                subagent_trajectory_refs: self.counts.subagent_trajectory_refs,
                continued_trajectory_ref_present: continued_trajectory_ref,
                context_boundaries_honored: self.counts.context_boundaries_honored,
            }),
            system_prompt: None,
            cwd_present: false,
            git_branch_present: false,
            parent: None,
            request_history: self.history,
            calls: self.calls,
            observed_tool_count: self.observed_tool_count,
            completed_tool_count: self.completed_tool_count,
            ignored_record_count: self.ignored_empty_results,
            omitted_reasoning_count: self.omitted_reasoning_count,
            tool_results_complete: self.tool_results_complete,
            stop_reason: None,
        })
    }
}

fn err(path: &std::path::Path, detail: &'static str) -> ImportedAgentError {
    ImportedAgentError::new(path, 0, "harbor_atif", "trajectory", detail)
}

/// A step-scoped refusal names the zero-based step index it fired on.
fn step_err(path: &std::path::Path, index: usize, detail: &'static str) -> ImportedAgentError {
    let mut error = err(path, detail);
    error.step_index = Some(index);
    error
}
