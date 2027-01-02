// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure lowering from validated recorded-agent DTOs into executable graph.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

use bytes::Bytes;
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::body::{decode_additional_body_wire, validate_additional_body};
use aiperf_core::model::graph::driver::{ReplayTraceMetadata, TraceDriverSpec};
use aiperf_core::model::graph::input::{
    GraphInputBundle, GraphInputMetadata, GraphInputWarning, RECORD_CORRELATION_ID_METADATA,
    REQUEST_REPLAY_NODE_METADATA,
};
use aiperf_core::model::graph::model::{
    ChannelSpec, ChannelType, END_NODE_ID, ExecutableGraphNode, GraphRecord, GraphTracePlan,
    GraphTraceProgram, LlmNode, LlmRequestSpec, ReducerName, START_NODE_ID, ToolNode, TraceRecord,
};
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};

use super::discovery::{ValidatedRecordedAgentCorpus, ValidatedRecordedAgentTrace};
use super::hermes::ValidatedHermesReplayCorpus;
use super::schema::{
    RecordedAgentEvent, RecordedMessageRole, RecordedUsage, ReplayTaskIdentity,
    normalized_assistant_response_wire, recorded_message_role, recorded_response_usage,
};

const DEFAULT_FALLBACK_MAX_TOKENS: usize = 32_768;

/// Pure resolved request policy for one replay task.
#[derive(Clone, Debug)]
pub struct ReplayRequestProfile {
    /// Stable profile identifier carried in replay provenance.
    pub identity: String,
    /// Resolved streaming behavior.
    pub streaming: bool,
    /// Fallback generation cap when source completion usage is absent or zero.
    pub fallback_max_tokens: usize,
    /// Whether eligible source tool commands become executable tool nodes.
    pub execute_tools: bool,
    /// Whether the recorded model is allowed to override the run model.
    pub use_recorded_model: bool,
    /// Whether recorded temperature and top-p may replace profile fields.
    pub use_recorded_sampling: bool,
    /// Whether this is the standard comparable scenario, which never takes
    /// sampling from the recording.
    pub is_standard_scenario: bool,
    /// Non-owned request fields selected by profile resolution.
    pub additional_body: Map<String, Value>,
    /// Non-fatal profile facts retained by pure lowering for the adapter boundary.
    pub warning_facts: Vec<GraphInputWarning>,
}

/// Resolve typed request policy without reading recordings or external state.
pub trait ReplayRequestProfileResolver: Send + Sync {
    /// Resolve one profile for a validated replay task identity.
    fn resolve(
        &self,
        task: &ReplayTaskIdentity,
    ) -> Result<ReplayRequestProfile, RecordedAgentLoweringError>;
}

/// Stock pure profile resolver used by the native `agent_recording` adapter.
#[derive(Clone, Debug)]
pub struct BuiltinReplayRequestProfileResolver {
    streaming: bool,
    fallback_max_tokens: usize,
    execute_tools: bool,
    use_recorded_model: bool,
    use_recorded_sampling: bool,
    is_standard_scenario: bool,
}

impl Default for BuiltinReplayRequestProfileResolver {
    fn default() -> Self {
        Self {
            streaming: true,
            fallback_max_tokens: DEFAULT_FALLBACK_MAX_TOKENS,
            execute_tools: false,
            use_recorded_model: false,
            use_recorded_sampling: false,
            is_standard_scenario: false,
        }
    }
}

impl BuiltinReplayRequestProfileResolver {
    /// Construct the stock resolver from already validated runner options.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        streaming: bool,
        fallback_max_tokens: usize,
        execute_tools: bool,
        use_recorded_model: bool,
        use_recorded_sampling: bool,
        is_standard_scenario: bool,
    ) -> Result<Self, RecordedAgentLoweringError> {
        if fallback_max_tokens == 0 {
            return Err(RecordedAgentLoweringError(
                "recorded-agent fallback_max_tokens must be positive".into(),
            ));
        }
        Ok(Self {
            streaming,
            fallback_max_tokens,
            execute_tools,
            use_recorded_model,
            use_recorded_sampling,
            is_standard_scenario,
        })
    }
}

impl ReplayRequestProfileResolver for BuiltinReplayRequestProfileResolver {
    fn resolve(
        &self,
        task: &ReplayTaskIdentity,
    ) -> Result<ReplayRequestProfile, RecordedAgentLoweringError> {
        let mut additional_body = Map::new();
        let mut warning_facts = Vec::new();
        match task.adapter.as_str() {
            "swebench" => {
                additional_body.insert("temperature".into(), Value::from(0.7));
                additional_body.insert("top_p".into(), Value::from(0.8));
                additional_body.insert("top_k".into(), Value::from(20));
                additional_body.insert("min_p".into(), Value::from(0));
                additional_body.insert("repeat_penalty".into(), Value::from(1.05));
                additional_body.insert("parallel_tool_calls".into(), Value::Bool(true));
            }
            "pinchbench" | "codex" | "claude_code" | "aiperf_trajectory" | "harbor_atif" => {}
            adapter => {
                warning_facts.push(GraphInputWarning::new(
                    "agent_recording_unknown_adapter",
                    BTreeMap::from([("adapter".into(), adapter.into())]),
                ));
            }
        }
        Ok(ReplayRequestProfile {
            identity: format!("recorded-agent:{}", task.adapter),
            streaming: self.streaming,
            fallback_max_tokens: self.fallback_max_tokens,
            execute_tools: self.execute_tools,
            use_recorded_model: self.use_recorded_model,
            use_recorded_sampling: self.use_recorded_sampling,
            is_standard_scenario: self.is_standard_scenario,
            additional_body,
            warning_facts,
        })
    }
}

/// Lowering error with source trace and event context where available.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedAgentLoweringError(pub String);

impl Display for RecordedAgentLoweringError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for RecordedAgentLoweringError {}

impl From<aiperf_core::segment_store::SegmentError> for RecordedAgentLoweringError {
    fn from(error: aiperf_core::segment_store::SegmentError) -> Self {
        Self(error.to_string())
    }
}

impl From<serde_json::Error> for RecordedAgentLoweringError {
    fn from(error: serde_json::Error) -> Self {
        Self(error.to_string())
    }
}

/// Prefix of every request-only call's wire and record correlation identity.
const REQUEST_REPLAY_CORRELATION_PREFIX: &str = "request-replay";

/// Lower a validated Hermès/EXO corpus into one graph trace per recorded call.
///
/// Every call is independent: it sends its exact recorded history (never the
/// recorded tool schemas or tool choice) with an output cap equal to its
/// recorded completion-token count, so each becomes its own single-node trace
/// and the graph runtime owns admission. The trace identity, and therefore the
/// `X-Correlation-ID` and record correlation identity, is
/// `request-replay:{trace_identity}:{call_index}` (pinned on the node, since a
/// static trace runs under per-instance ids); `turn_index` carries the
/// global call index and the record conversation is the recorded trace. Source
/// provenance and the recorded reply ride on node metadata for the
/// request-replay artifacts and are never sent.
pub fn lower_hermes_request_replay_corpus(
    corpus: &ValidatedHermesReplayCorpus,
    streaming: bool,
    store: &mut LayeredSegmentBuilder,
) -> Result<GraphInputBundle, RecordedAgentLoweringError> {
    if corpus.calls.is_empty() {
        return Err(RecordedAgentLoweringError(
            "Hermès request replay corpus contains no calls".into(),
        ));
    }
    if corpus.calls.iter().any(|call| !call.request_only) {
        return Err(RecordedAgentLoweringError(
            "Hermès request replay corpus contains a non-request-only call".into(),
        ));
    }
    let corpus_provenance = serde_json::json!({
        "source_format": corpus.source_format,
        "exo_manifest_digest": corpus.exo_manifest_digest,
        "source_digests": corpus.source_digests.iter().map(|digest| serde_json::json!({
            "source_name": digest.source_name,
            "blake3": digest.blake3,
        })).collect::<Vec<_>>(),
    });
    let mut programs = Vec::with_capacity(corpus.calls.len());
    for (call_index, call) in corpus.calls.iter().enumerate() {
        programs.push(lower_hermes_call(
            call_index,
            call,
            &corpus_provenance,
            streaming,
            store,
        )?);
    }
    let frozen = std::mem::replace(store, LayeredSegmentBuilder::new()).freeze()?;
    Ok(GraphInputBundle {
        metadata: GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: programs.len(),
            node_count: programs.len(),
            warning_facts: Vec::new(),
        },
        programs,
        segments: Arc::new(frozen),
        concurrent_windows: None,
    })
}

fn lower_hermes_call(
    call_index: usize,
    call: &super::hermes::ValidatedHermesReplayCall,
    corpus_provenance: &Value,
    streaming: bool,
    store: &mut LayeredSegmentBuilder,
) -> Result<GraphTraceProgram, RecordedAgentLoweringError> {
    let call_error = |detail: &str| {
        RecordedAgentLoweringError(format!(
            "Hermès request replay call {call_index} (trace {:?}): {detail}",
            call.trace_identity
        ))
    };
    if call.trace_identity.trim().is_empty() {
        return Err(call_error("trace identity is empty"));
    }
    let messages = call.messages.as_ref();
    if messages.is_empty() {
        return Err(call_error("messages are empty"));
    }
    if call.recorded_completion_tokens == 0 {
        return Err(RecordedAgentLoweringError(format!(
            "request replay output cap must be positive at call {call_index}"
        )));
    }
    let max_tokens = usize::try_from(call.recorded_completion_tokens)
        .map_err(|_| call_error("recorded completion-token count exceeds usize"))?;

    let mut builder = ProgramBuilder::new();
    let mut program = ProgramId::EMPTY;
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .filter(|role| !role.is_empty())
            .ok_or_else(|| call_error("a recorded message lacks a role"))?;
        let wire = Bytes::from(serde_json::to_vec(message)?);
        let handle = store.intern_message(role, wire, Vec::<u32>::new())?;
        program = builder.node(
            Some(program),
            &[PromptItem::Seg(store.view(handle)?)],
            0,
            0,
            store,
        )?;
    }

    let source = &call.source_provenance;
    let trace_id = format!(
        "{REQUEST_REPLAY_CORRELATION_PREFIX}:{}:{call_index}",
        call.trace_identity
    );
    let mut metadata = BTreeMap::new();
    metadata.insert("turn_index".into(), Value::from(call_index as u64));
    metadata.insert(
        "artifact_conversation_id".into(),
        Value::from(call.trace_identity.as_ref()),
    );
    metadata.insert(
        RECORD_CORRELATION_ID_METADATA.into(),
        Value::from(trace_id.clone()),
    );
    metadata.insert(
        REQUEST_REPLAY_NODE_METADATA.into(),
        serde_json::json!({
            "call_index": call_index,
            "trace_identity": call.trace_identity.as_ref(),
            "max_output_tokens": call.recorded_completion_tokens,
            "messages": messages,
            "recorded_response": source.output_message.as_ref(),
            "source": {
                "corpus": corpus_provenance,
                "source_timing": {
                    "prefill_s": call.source_timing.prefill_s,
                    "decode_s": call.source_timing.decode_s,
                },
                "source": {
                    "source_name": source.source_name,
                    "config": source.config,
                    "model": source.model,
                    "hardware": source.hardware,
                    "engine": source.engine,
                    "harness": source.harness,
                    "task_id": source.task_id,
                    "trial": source.trial,
                    "score": source.score,
                    "speculative": source.speculative,
                    "tools": source.tools,
                    "totals": source.totals,
                    "prompt_tokens": source.prompt_tokens,
                    "uncached_prompt_tokens": source.uncached_prompt_tokens,
                },
            },
        }),
    );

    let node_id = "llm_0";
    let output = "llm_output_0".to_owned();
    let mut graph = GraphRecord::default();
    Arc::make_mut(&mut graph.state).insert(
        output.clone(),
        ChannelSpec {
            channel_type: ChannelType::Messages,
            reducer: ReducerName::AddMessages,
            unused_output: false,
        },
    );
    Arc::make_mut(&mut graph.nodes).insert(
        node_id.into(),
        ExecutableGraphNode::Llm(LlmNode {
            output,
            streaming,
            inputs: Vec::new(),
            min_start_delay_us: None,
            max_tokens: Some(max_tokens),
            program,
            request: Some(LlmRequestSpec::raw_messages(None, None, None)),
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        }),
    );
    super::graph_build::add_edge(&mut graph, START_NODE_ID, node_id, None);
    super::graph_build::add_edge(&mut graph, node_id, END_NODE_ID, None);
    graph.programs = builder.finish();
    Ok(GraphTraceProgram {
        report_session_num: None,
        // The wire identity is pinned on the node, so it survives the static
        // path's per-instance trace ids.
        request_identity: None,
        profiling: GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: trace_id,
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        },
        warmup: None,
        environment: None,
        // An ordinary static trace: a request-only call has no tools,
        // environment, warmup or recorded-stop evidence for the recorded-agent
        // replay driver to own.
        replay: None,
        driver: TraceDriverSpec::static_graph(),
    })
}

/// Lower a fully validated recording corpus without filesystem, clock, or process effects.
pub fn lower_recorded_agent_corpus(
    corpus: &ValidatedRecordedAgentCorpus,
    resolver: &dyn ReplayRequestProfileResolver,
    store: &mut LayeredSegmentBuilder,
) -> Result<GraphInputBundle, RecordedAgentLoweringError> {
    let mut programs = Vec::with_capacity(corpus.traces.len());
    let mut warning_facts = BTreeSet::new();
    // The manifest's extra request body is one corpus-wide value. Decode it
    // once here rather than once per trace: every trace shares the same bytes,
    // and a corpus can carry thousands of them.
    let manifest_extra = decode_manifest_extra_request_body(corpus)?;
    for (ordinal, trace) in corpus.traces.iter().enumerate() {
        programs.push(lower_trace(
            trace,
            ordinal,
            corpus,
            resolver,
            store,
            &mut warning_facts,
            manifest_extra.as_ref(),
        )?);
    }
    let frozen = std::mem::replace(store, LayeredSegmentBuilder::new()).freeze()?;
    let metadata = GraphInputMetadata {
        format: "agent_recording".into(),
        root_count: programs.len(),
        node_count: programs
            .iter()
            .map(|program| program.profiling.graph.llm_node_count())
            .sum(),
        warning_facts: warning_facts.into_iter().collect(),
    };
    Ok(GraphInputBundle {
        programs,
        segments: Arc::new(frozen),
        metadata,
        concurrent_windows: None,
    })
}

/// Decode the manifest-wide extra request body once for the whole corpus.
///
/// The value is identical for every trace, so decoding it per trace repeats the
/// same work once per recording. `None` when the corpus has no manifest.
fn decode_manifest_extra_request_body(
    corpus: &ValidatedRecordedAgentCorpus,
) -> Result<Option<ValidatedRawRequestBody<'_>>, RecordedAgentLoweringError> {
    corpus
        .manifest
        .as_ref()
        .map(|manifest| {
            let raw = manifest.defaults.extra_request_body.as_ref();
            let fields =
                decode_additional_body_wire(raw.get().as_bytes(), "manifest extra_request_body")
                    .map_err(|error| RecordedAgentLoweringError(error.to_string()))?;
            Ok(ValidatedRawRequestBody { raw, fields })
        })
        .transpose()
}

/// Per-trace interning memo for content that repeats across retained histories.
///
/// A recorded history is a sliding window, so the same system, assistant and
/// tool message wire appears in many model calls of one trace, and the tool
/// array is identical across every call. Strict message validation and the
/// segment store's content hash are deterministic on those exact bytes, so
/// they run once per distinct wire instead of once per occurrence. The memo
/// returns the same handle the store's own content dedup would produce, so the
/// lowered program is unchanged.
#[derive(Default)]
struct TraceInternMemo<'a> {
    messages: HashMap<&'a str, Handle>,
    tools: HashMap<&'a str, Handle>,
}

#[allow(clippy::too_many_arguments)]
fn lower_trace(
    trace: &ValidatedRecordedAgentTrace,
    ordinal: usize,
    corpus: &ValidatedRecordedAgentCorpus,
    resolver: &dyn ReplayRequestProfileResolver,
    store: &mut LayeredSegmentBuilder,
    warning_facts: &mut BTreeSet<GraphInputWarning>,
    manifest_extra: Option<&ValidatedRawRequestBody<'_>>,
) -> Result<GraphTraceProgram, RecordedAgentLoweringError> {
    let identity = trace
        .identity
        .clone()
        .unwrap_or_else(|| ReplayTaskIdentity {
            adapter: trace
                .recording
                .metadata
                .benchmark
                .clone()
                .unwrap_or_else(|| "unknown".into()),
            family: "standalone".into(),
            task_id: trace.trace_id.clone(),
            primary_role: None,
        });
    let profile = resolver.resolve(&identity)?;
    warning_facts.extend(profile.warning_facts.iter().cloned());
    if profile.fallback_max_tokens == 0 {
        return Err(trace_error(
            trace,
            None,
            "resolved request profile has a zero fallback_max_tokens",
        ));
    }
    validate_additional_body(&profile.additional_body, "request profile")
        .map_err(|error| RecordedAgentLoweringError(error.to_string()))?;
    let fallback_max_tokens = corpus
        .manifest
        .as_ref()
        .map(|manifest| usize::try_from(manifest.defaults.fallback_max_output_tokens))
        .transpose()
        .map_err(|_| {
            trace_error(
                trace,
                None,
                "manifest fallback_max_output_tokens exceeds usize",
            )
        })?
        .unwrap_or(profile.fallback_max_tokens);
    let mut graph = GraphRecord::default();
    // Every model call contributes at most one inbound and one outbound edge,
    // plus the start and end edges; reserve once instead of growing per push.
    let model_call_count = trace
        .recording
        .events
        .iter()
        .filter(|event| event.event_type == "model_call")
        .count();
    graph
        .edges
        .reserve(model_call_count.saturating_mul(2).saturating_add(2));
    let mut programs = ProgramBuilder::new();
    let mut intern_memo = TraceInternMemo::default();
    let mut previous_llm: Option<RecordedLlm> = None;
    let mut previous_node: Option<String> = None;
    let mut pending_tools = Vec::new();
    let execute_trace_tools = profile.execute_tools && trace.contract.permits_tool_nodes();
    let model_action_dispatch_ids = trace.model_action_dispatch_ids();
    let mut llm_count = 0_usize;
    let mut tool_count = 0_usize;
    let mut target_output_tokens = Vec::with_capacity(model_call_count);
    let mut completed_tool_count = 0_u64;
    let mut unknown_think_time = false;

    for (event_index, event) in trace.recording.events.iter().enumerate() {
        if event.event_type != "model_call" {
            continue;
        }
        let request = event.provider_request.as_ref().ok_or_else(|| {
            trace_error(
                trace,
                Some(event),
                "model call lacks provider_request after validation",
            )
        })?;
        let messages = request.messages.as_ref().ok_or_else(|| {
            trace_error(
                trace,
                Some(event),
                "model call lacks provider_request.messages after validation",
            )
        })?;
        let node_id = format!("llm_{llm_count}");
        llm_count += 1;

        if let (Some(previous), Some(previous_node_id)) = (&previous_llm, &previous_node) {
            if execute_trace_tools && !pending_tools.is_empty() {
                tool_count += 1;
                let tool_id = format!("tool_{tool_count}");
                add_tool_node(&mut graph, &tool_id, std::mem::take(&mut pending_tools));
                // The recorded gap is tool-inclusive: live tool execution
                // replaces the recorded tool interval, and only the residual
                // think/harness delay is retained as pacing. Absent per-gap
                // timing evidence is unknown, never a measured zero: the
                // transition replays with no synthetic delay and the trace is
                // labelled.
                let think_us = recorded_think_time_us(
                    &trace.recording.events,
                    previous.event_index,
                    event_index,
                    previous.event,
                    event,
                );
                if think_us.is_none() {
                    unknown_think_time = true;
                    warning_facts.insert(GraphInputWarning::new(
                        "unknown_think_time",
                        BTreeMap::from([("trace_id".into(), trace.trace_id.clone())]),
                    ));
                }
                super::graph_build::add_edge(&mut graph, previous_node_id, &tool_id, None);
                super::graph_build::add_edge(&mut graph, &tool_id, &node_id, think_us);
            } else {
                let gap_us = relative_gap_us(previous.event, event);
                super::graph_build::add_edge(&mut graph, previous_node_id, &node_id, gap_us);
                pending_tools.clear();
            }
        } else {
            super::graph_build::add_edge(&mut graph, START_NODE_ID, &node_id, None);
        }

        // One recorded-usage read per model call; both the generation cap and
        // the retained prompt-token fact come from the same probe.
        let usage = event
            .response_message
            .as_ref()
            .map(|response| recorded_response_usage(response))
            .unwrap_or_default();
        let node = lower_llm_node(
            trace,
            event,
            messages,
            &profile,
            manifest_extra,
            fallback_max_tokens,
            usage,
            store,
            &mut programs,
            &mut intern_memo,
        )?;
        target_output_tokens.push(usage.completion_tokens.unwrap_or(0));
        Arc::make_mut(&mut graph.state).insert(
            node.output.clone(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes).insert(node_id.clone(), ExecutableGraphNode::Llm(node));
        previous_llm = Some(RecordedLlm { event, event_index });
        previous_node = Some(node_id);
        let actions = trace.model_actions().get(event_index).ok_or_else(|| {
            trace_error(
                trace,
                Some(event),
                "validated action sequence is not aligned with source events",
            )
        })?;
        let dispatch_ids = model_action_dispatch_ids.get(event_index).ok_or_else(|| {
            trace_error(
                trace,
                Some(event),
                "validated dispatch identities are not aligned with source events",
            )
        })?;
        if actions.len() != dispatch_ids.len() {
            return Err(trace_error(
                trace,
                Some(event),
                "validated action and dispatch identity counts differ",
            ));
        }
        completed_tool_count = completed_tool_count.saturating_add(actions.len() as u64);
        pending_tools = actions
            .iter()
            .zip(dispatch_ids)
            .map(|(action, dispatch_id)| (action.command.clone(), dispatch_id.clone()))
            .collect();
    }

    let Some(previous_node) = previous_node else {
        return Err(trace_error(
            trace,
            None,
            "recording contains no model calls",
        ));
    };
    let terminal_node = if execute_trace_tools && !pending_tools.is_empty() {
        tool_count += 1;
        let tool_id = format!("tool_{tool_count}");
        add_tool_node(&mut graph, &tool_id, pending_tools);
        super::graph_build::add_edge(&mut graph, &previous_node, &tool_id, None);
        tool_id
    } else {
        previous_node
    };
    super::graph_build::add_edge(&mut graph, &terminal_node, END_NODE_ID, None);

    graph.programs = programs.finish();
    Ok(GraphTraceProgram {
        report_session_num: None,
        request_identity: None,
        profiling: GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: trace.trace_id.clone(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        },
        warmup: None,
        environment: None,
        replay: Some(ReplayTraceMetadata {
            manifest_ordinal: ordinal,
            identity,
            source_digest: trace.digest.clone(),
            normalization_target_digest: None,
            target_output_tokens,
            expected_llm_node_count: llm_count as u64,
            expected_tool_node_count: completed_tool_count,
            request_profile_identity: profile.identity,
            comparability_annotations: {
                let mut annotations = trace.contract.comparability_annotations();
                if unknown_think_time {
                    annotations.insert("unknown_think_time".into(), Value::Bool(true));
                }
                annotations
            },
        }),
        driver: TraceDriverSpec::recorded_replay(),
    })
}

struct RecordedLlm<'a> {
    event: &'a RecordedAgentEvent,
    event_index: usize,
}

/// The residual think/harness delay retained for one tool-executing
/// transition, in microseconds: the recorded tool-inclusive gap minus the
/// union of the recorded tool intervals inside it. `None` is unknown
/// evidence — a missing gap, an incomplete tool interval, or executed work
/// with no recorded interval at all — never a measured zero (which is
/// `Some(0.0)`).
fn recorded_think_time_us(
    events: &[RecordedAgentEvent],
    previous_index: usize,
    current_index: usize,
    previous: &RecordedAgentEvent,
    current: &RecordedAgentEvent,
) -> Option<f64> {
    let gap_us = relative_gap_us(previous, current)?;
    let gap_start_s = previous.timestamp;
    let gap_end_s = current.timestamp - current.duration_ns.unwrap_or_default() as f64 / 1e9;
    let mut windows: Vec<(f64, f64)> = Vec::new();
    for event in &events[previous_index + 1..current_index] {
        // Only replay-eligible calls are replaced by live execution; other
        // recorded tool events stay in the retained think/harness residual.
        if !is_replay_eligible_tool_call(event) {
            continue;
        }
        let duration_ns = event.duration_ns?;
        let end = event.timestamp;
        let start = end - duration_ns as f64 / 1e9;
        let start = start.max(gap_start_s);
        let end = end.min(gap_end_s);
        if end > start {
            windows.push((start, end));
        }
    }
    windows.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let has_windows = !windows.is_empty();
    // The windows are in seconds (event timestamps), so the union is
    // accumulated in seconds and converted on subtraction.
    let mut tool_s = 0.0;
    let mut covered: Option<(f64, f64)> = None;
    for (start, end) in windows {
        match covered {
            Some((_, covered_end)) if start <= covered_end => {
                if end > covered_end {
                    tool_s += end - covered_end;
                    covered = Some((start, end));
                }
            }
            _ => {
                tool_s += end - start;
                covered = Some((start, end));
            }
        }
    }
    if !has_windows {
        // The transition executes recorded work whose interval the source
        // never recorded; retaining the full tool-inclusive gap would
        // double-count, so the residual is unknown rather than the full gap.
        return None;
    }
    Some((gap_us - tool_s * 1_000_000.0).max(0.0))
}

struct ValidatedRawRequestBody<'a> {
    raw: &'a RawValue,
    fields: Map<String, Value>,
}

#[allow(clippy::too_many_arguments)]
fn lower_llm_node<'a, 'r>(
    trace: &'a ValidatedRecordedAgentTrace,
    event: &'a RecordedAgentEvent,
    messages: &'a [Box<RawValue>],
    profile: &ReplayRequestProfile,
    manifest_extra: Option<&'r ValidatedRawRequestBody<'r>>,
    fallback_max_tokens: usize,
    usage: RecordedUsage,
    store: &mut LayeredSegmentBuilder,
    programs: &mut ProgramBuilder,
    memo: &mut TraceInternMemo<'a>,
) -> Result<LlmNode, RecordedAgentLoweringError> {
    let mut program = ProgramId::EMPTY;
    for message in messages {
        // The same retained message wire recurs across this trace's model
        // calls, so the strict validation and the content hash run once per
        // distinct wire; the memo returns the store's own deduped handle.
        let text = message.get();
        let handle = match memo.messages.get(text) {
            Some(handle) => *handle,
            None => {
                // Only the top-level role discriminator is needed here; the
                // message body stays on its exact recorded wire bytes.
                let role = match recorded_message_role(message).map_err(|error| {
                    trace_error(
                        trace,
                        Some(event),
                        &format!("provider_request.messages entry is invalid JSON: {error}"),
                    )
                })? {
                    None => {
                        return Err(trace_error(
                            trace,
                            Some(event),
                            "provider_request.messages entry is not an object",
                        ));
                    }
                    Some(RecordedMessageRole::Text(role)) if !role.is_empty() => role,
                    Some(RecordedMessageRole::Text(_))
                    | Some(RecordedMessageRole::Absent)
                    | Some(RecordedMessageRole::NonText) => {
                        return Err(trace_error(
                            trace,
                            Some(event),
                            "provider_request.messages entry lacks role",
                        ));
                    }
                };
                let handle =
                    store.intern_message(role.as_ref(), text.as_bytes(), Vec::<u32>::new())?;
                memo.messages.insert(text, handle);
                handle
            }
        };
        program = programs.node(
            Some(program),
            &[PromptItem::Seg((store).view(handle)?)],
            0,
            0,
            store,
        )?;
    }

    let request = event.provider_request.as_ref().ok_or_else(|| {
        trace_error(
            trace,
            Some(event),
            "model call lacks provider_request after validation",
        )
    })?;
    let tools = request
        .tools
        .as_ref()
        .map(|tools| intern_tools_memoized(store, tools, trace, event, memo))
        .transpose()?;
    let additional_body = request_body(event, profile, manifest_extra)?
        .map(|body| {
            store
                .intern_raw(body)
                .map_err(RecordedAgentLoweringError::from)
        })
        .transpose()?;
    let max_tokens = usage
        .completion_tokens
        .and_then(|tokens| usize::try_from(tokens).ok())
        .filter(|tokens| *tokens > 0)
        .unwrap_or(fallback_max_tokens);
    let response = event.response_message.as_ref().ok_or_else(|| {
        trace_error(
            trace,
            Some(event),
            "model call lacks response_message after validation",
        )
    })?;
    let response_wire = normalized_assistant_response_wire(response).map_err(|error| {
        trace_error(
            trace,
            Some(event),
            &format!("model call response_message {error}"),
        )
    })?;
    let recorded_assistant_response = Some(store.intern_raw(response_wire)?);
    Ok(LlmNode {
        output: format!("llm_output_{}", event.id),
        streaming: profile.streaming,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: Some(max_tokens),
        program,
        request: Some(LlmRequestSpec::raw_messages(
            tools,
            profile
                .use_recorded_model
                .then(|| request.model.clone())
                .flatten(),
            additional_body,
        )),
        recorded_assistant_response,
        current_turn_messages: None,
        metadata: match usage.prompt_tokens {
            Some(tokens) => BTreeMap::from([("input_tokens".into(), Value::from(tokens))]),
            None => BTreeMap::new(),
        },
    })
}

/// Intern one trace's tool array, validating and hashing it once per distinct wire.
///
/// Every model call in a trace carries the same tool array, so the array parse
/// and content hash are hoisted out of the per-call path.
fn intern_tools_memoized<'a>(
    store: &mut LayeredSegmentBuilder,
    tools: &'a RawValue,
    trace: &ValidatedRecordedAgentTrace,
    event: &RecordedAgentEvent,
    memo: &mut TraceInternMemo<'a>,
) -> Result<Handle, RecordedAgentLoweringError> {
    let text = tools.get();
    if let Some(handle) = memo.tools.get(text) {
        return Ok(*handle);
    }
    let handle = intern_tools(store, tools, trace, event)?;
    memo.tools.insert(text, handle);
    Ok(handle)
}

fn intern_tools(
    store: &mut LayeredSegmentBuilder,
    tools: &RawValue,
    trace: &ValidatedRecordedAgentTrace,
    event: &RecordedAgentEvent,
) -> Result<aiperf_core::model::exchange::endpoint::Handle, RecordedAgentLoweringError> {
    let value: Value = serde_json::from_str(tools.get()).map_err(|error| {
        trace_error(
            trace,
            Some(event),
            &format!("provider_request.tools is invalid JSON: {error}"),
        )
    })?;
    let Some(entries) = value.as_array() else {
        return Err(trace_error(
            trace,
            Some(event),
            "provider_request.tools must be a JSON array",
        ));
    };
    if entries.iter().any(|entry| !entry.is_object()) {
        return Err(trace_error(
            trace,
            Some(event),
            "provider_request.tools entries must be JSON objects",
        ));
    }
    // `intern_raw` copies the bytes into the segment arena, so lend the
    // authored slice instead of building an intermediate `Bytes` copy of it.
    Ok(store.intern_raw(tools.get().as_bytes())?)
}

fn request_body<'r>(
    event: &RecordedAgentEvent,
    profile: &ReplayRequestProfile,
    manifest_extra: Option<&'r ValidatedRawRequestBody<'r>>,
) -> Result<Option<Cow<'r, [u8]>>, RecordedAgentLoweringError> {
    let request = event
        .provider_request
        .as_ref()
        .ok_or_else(|| RecordedAgentLoweringError("model call lacks provider_request".into()))?;
    let mut fields = profile.additional_body.clone();
    let mut recorded_controls = Map::new();
    if let Some(tool_choice) = &request.tool_choice {
        recorded_controls.insert("tool_choice".into(), tool_choice.clone());
    }
    if let Some(parallel_tool_calls) = request.parallel_tool_calls {
        recorded_controls.insert(
            "parallel_tool_calls".into(),
            Value::Bool(parallel_tool_calls),
        );
    }
    if profile.use_recorded_sampling && !profile.is_standard_scenario {
        if let Some(temperature) = request.temperature {
            fields.insert("temperature".into(), Value::from(temperature));
        }
        if let Some(top_p) = request.top_p {
            fields.insert("top_p".into(), Value::from(top_p));
        }
    }
    if let Some(extra) = manifest_extra.filter(|extra| !extra.fields.is_empty()) {
        fields.retain(|key, _| !extra.fields.contains_key(key));
        let has_recorded_control_conflict = recorded_controls
            .keys()
            .any(|key| extra.fields.contains_key(key));
        fields.extend(recorded_controls);
        if fields.is_empty() {
            // The caller interns this body, and interning copies it into the
            // segment arena, so lend the manifest slice instead of copying it
            // into an intermediate owned buffer first.
            return Ok(Some(Cow::Borrowed(extra.raw.get().as_bytes())));
        }
        if has_recorded_control_conflict {
            let mut merged = extra.fields.clone();
            merged.extend(fields);
            validate_additional_body(&merged, "lowered additional request body")
                .map_err(|error| RecordedAgentLoweringError(error.to_string()))?;
            return serde_json::to_vec(&merged)
                .map(|wire| Some(Cow::Owned(wire)))
                .map_err(Into::into);
        }
        return compose_request_body(fields, extra.raw);
    }
    fields.extend(recorded_controls);
    validate_additional_body(&fields, "lowered additional request body")
        .map_err(|error| RecordedAgentLoweringError(error.to_string()))?;
    (!fields.is_empty())
        .then(|| {
            serde_json::to_vec(&fields)
                .map(Cow::Owned)
                .map_err(Into::into)
        })
        .transpose()
}

fn compose_request_body(
    fields: Map<String, Value>,
    raw_extra: &RawValue,
) -> Result<Option<Cow<'_, [u8]>>, RecordedAgentLoweringError> {
    validate_additional_body(&fields, "lowered additional request body")
        .map_err(|error| RecordedAgentLoweringError(error.to_string()))?;
    let generated = serde_json::to_vec(&fields)?;
    let raw = raw_extra.get().as_bytes();
    let start = raw.iter().position(|byte| *byte == b'{').ok_or_else(|| {
        RecordedAgentLoweringError("manifest extra_request_body must be a JSON object".into())
    })?;
    let end = raw.iter().rposition(|byte| *byte == b'}').ok_or_else(|| {
        RecordedAgentLoweringError("manifest extra_request_body must be a JSON object".into())
    })?;
    if start >= end || generated.len() < 2 {
        return Err(RecordedAgentLoweringError(
            "manifest extra_request_body must be a non-empty JSON object".into(),
        ));
    }
    let mut wire = Vec::with_capacity(generated.len() + raw.len() + 1);
    wire.push(b'{');
    wire.extend_from_slice(&generated[1..generated.len() - 1]);
    wire.push(b',');
    wire.extend_from_slice(&raw[start + 1..end]);
    wire.push(b'}');
    Ok(Some(Cow::Owned(wire)))
}

fn add_tool_node(graph: &mut GraphRecord, node_id: &str, commands: Vec<(String, String)>) {
    let output = format!("{node_id}_output");
    Arc::make_mut(&mut graph.state).insert(
        output.clone(),
        ChannelSpec {
            channel_type: ChannelType::Text,
            reducer: ReducerName::Overwrite,
            unused_output: false,
        },
    );
    let (commands, tool_call_ids): (Vec<_>, Vec<_>) = commands.into_iter().unzip();
    Arc::make_mut(&mut graph.nodes).insert(
        node_id.into(),
        ExecutableGraphNode::Tool(ToolNode {
            output,
            commands,
            tool_call_ids,
            dispositions: Vec::new(),
            execution_semantics:
                aiperf_core::model::graph::model::ToolExecutionSemantics::OpenlabRecordedReplay,
            timeout_ns: None,
        }),
    );
}

fn relative_gap_us(previous: &RecordedAgentEvent, current: &RecordedAgentEvent) -> Option<f64> {
    let current_start =
        current.timestamp - current.duration_ns.unwrap_or_default() as f64 / 1_000_000_000.0;
    let gap_us = (current_start - previous.timestamp) * 1_000_000.0;
    (gap_us.is_finite() && gap_us > 0.0).then_some(gap_us)
}

/// Returns whether one validated source tool event becomes an executable replay tool node.
///
/// Generic source tool failures remain linked source history but do not become a
/// runtime action; only completed calls and explicit control-flow terminals do.
pub fn is_replay_eligible_tool_call(event: &RecordedAgentEvent) -> bool {
    event.event_type == "tool_call"
        && event
            .action
            .as_ref()
            .and_then(|action| action.get("command"))
            .and_then(Value::as_str)
            .is_some()
        && event.error.as_ref().is_none_or(is_completed_control_flow)
}

fn is_completed_control_flow(error: &Value) -> bool {
    error
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| {
            matches!(
                kind,
                "InterruptAgentFlow"
                    | "Submitted"
                    | "LimitsExceeded"
                    | "ReplayExhausted"
                    | "UserInterruption"
                    | "FormatError"
            )
        })
}

fn trace_error(
    trace: &ValidatedRecordedAgentTrace,
    event: Option<&RecordedAgentEvent>,
    detail: &str,
) -> RecordedAgentLoweringError {
    match event {
        Some(event) => RecordedAgentLoweringError(format!(
            "{}: trace {:?} event {} type {:?}: {detail}",
            trace.path.display(),
            trace.trace_id,
            event.id,
            event.event_type
        )),
        None => RecordedAgentLoweringError(format!(
            "{}: trace {:?}: {detail}",
            trace.path.display(),
            trace.trace_id
        )),
    }
}
