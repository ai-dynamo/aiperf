// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure lowering from imported session history into non-executable graph.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::Value;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::graph::driver::{ReplayTraceMetadata, TraceDriverSpec};
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata, GraphInputWarning};
use aiperf_core::model::graph::model::{
    ChannelSpec, ChannelType, END_NODE_ID, ExecutableGraphNode, GraphRecord, GraphTracePlan,
    GraphTraceProgram, LlmNode, LlmRequestSpec, ReducerName, START_NODE_ID, TraceRecord,
};
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};

use super::{
    ImportedAgentError, ImportedAgentSession, ImportedAgentSource, ImportedToolAction,
    ImportedToolTermination, RawJsonMessage,
};
use crate::graph::recorded_agent::ReplayRequestProfileResolver;
use aiperf_core::model::graph::driver::ReplayTaskIdentity;
use aiperf_core::model::graph::model::{RecordedToolDisposition, ToolNode};

/// Lower parsed imported sessions into isolated linear recorded-replay programs.
pub fn lower_imported_agent_sessions(
    sessions: &[ImportedAgentSession],
    resolver: &dyn ReplayRequestProfileResolver,
    tokenizer: &dyn TextTokenizer,
    store: &mut LayeredSegmentBuilder,
) -> Result<GraphInputBundle, ImportedAgentError> {
    let mut ordered = sessions.iter().collect::<Vec<_>>();
    ordered.sort_by(|left, right| {
        left.session_id
            .cmp(&right.session_id)
            .then_with(|| left.source_path.cmp(&right.source_path))
    });
    let mut programs = Vec::with_capacity(ordered.len());
    let mut warnings = BTreeSet::new();
    // Every call replays a prefix of one shared message vector, and lowering
    // tokenizes each retained message once. State the batch total before the
    // first encode so a backend can publish its one-time encode-path
    // preparation inside this stage rather than after it.
    tokenizer.prepare_encode_path(
        ordered
            .iter()
            .map(|session| authored_message_bytes(session))
            .sum(),
    );
    for (ordinal, session) in ordered.into_iter().enumerate() {
        programs.push(lower_session(
            session,
            ordinal,
            resolver,
            tokenizer,
            store,
            &mut warnings,
        )?);
    }
    let frozen = std::mem::replace(store, LayeredSegmentBuilder::new())
        .freeze()
        .map_err(|_| {
            ImportedAgentError::new(
                std::path::Path::new("<imported-agent>"),
                0,
                "agent_recording",
                "segments",
                "could not freeze imported segment store",
            )
        })?;
    let atif_calls = sessions
        .iter()
        .filter(|session| session.atif.is_some())
        .map(|session| session.calls.len() as u64)
        .sum::<u64>();
    if atif_calls > 0 {
        // The run-level reconstructed-step share is stated for every bundle
        // containing Harbor ATIF trajectories, including exact imports (0).
        let aggregated = sessions
            .iter()
            .filter_map(|session| session.atif.as_ref())
            .map(|atif| atif.aggregated_steps)
            .sum::<u64>();
        warnings.insert(GraphInputWarning::new(
            "agent_recording_atif_aggregated_step_share",
            BTreeMap::from([
                ("aggregated_steps".into(), aggregated.to_string()),
                ("model_calls".into(), atif_calls.to_string()),
                (
                    "aggregated_step_share".into(),
                    format!("{:.6}", aggregated as f64 / atif_calls as f64),
                ),
            ]),
        ));
        // Honored `replace` context boundaries change which recorded steps a
        // post-boundary call replays; the run states the total, including 0.
        let boundaries = sessions
            .iter()
            .filter_map(|session| session.atif.as_ref())
            .map(|atif| atif.context_boundaries_honored)
            .sum::<u64>();
        warnings.insert(GraphInputWarning::new(
            "agent_recording_atif_context_boundaries_honored",
            BTreeMap::from([("context_boundaries_honored".into(), boundaries.to_string())]),
        ));
    }
    Ok(GraphInputBundle {
        metadata: GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: programs.len(),
            node_count: programs
                .iter()
                .map(|program| program.profiling.graph.llm_node_count())
                .sum(),
            warning_facts: warnings.into_iter().collect(),
        },
        programs,
        segments: Arc::new(frozen),
        concurrent_windows: None,
    })
}

fn lower_session(
    session: &ImportedAgentSession,
    ordinal: usize,
    resolver: &dyn ReplayRequestProfileResolver,
    tokenizer: &dyn TextTokenizer,
    store: &mut LayeredSegmentBuilder,
    warnings: &mut BTreeSet<GraphInputWarning>,
) -> Result<GraphTraceProgram, ImportedAgentError> {
    let source = source_label(session.source);
    let family = if session.parent.is_some() {
        "subagent"
    } else {
        "session"
    };
    let identity = ReplayTaskIdentity {
        adapter: source.into(),
        family: family.into(),
        task_id: session.session_id.clone(),
        primary_role: None,
    };
    let profile = resolver
        .resolve(&identity)
        .map_err(|_| session_error(session, "could not resolve imported request profile"))?;
    if profile.fallback_max_tokens == 0 {
        return Err(session_error(
            session,
            "resolved imported request profile has a zero fallback_max_tokens",
        ));
    }
    if profile.use_recorded_sampling || profile.is_standard_scenario {
        return Err(session_error(
            session,
            "imported sessions reject recorded sampling and standard scenario",
        ));
    }
    if profile.execute_tools {
        let family_supports_tools = matches!(
            session.source,
            ImportedAgentSource::AiperfTrajectory | ImportedAgentSource::HarborAtif
        );
        if !family_supports_tools {
            return Err(session_error(
                session,
                "imported sessions of this family reject executable tools",
            ));
        }
        // The tool-implementation registry is closed for v1: every recorded
        // invocation must map to a registered implementation or preparation
        // refuses, naming the function.
        for call in &session.calls {
            for action in &call.actions {
                registry_entry(&action.tool).ok_or_else(|| {
                    ImportedAgentError::with_owned_detail(
                        &session.source_path,
                        0,
                        source_label(session.source),
                        "message",
                        format!("no registered implementation for tool {:?}", action.tool),
                    )
                })?;
            }
        }
    }
    if !profile.additional_body.is_empty() {
        return Err(session_error(
            session,
            "imported sessions reject synthesized additional request body",
        ));
    }
    warnings.extend(profile.warning_facts.iter().cloned());

    let mut graph = GraphRecord::default();
    let mut programs = ProgramBuilder::new();
    let tool_definitions = session
        .atif
        .as_ref()
        .and_then(|atif| atif.tool_definitions.as_ref())
        .map(|wire| store.intern_raw(wire.clone()))
        .transpose()
        .map_err(|_| session_error(session, "could not intern ATIF tool definitions"))?;
    let mut previous_node: Option<String> = None;
    let mut tool_count = 0_usize;
    let mut completed_tool_count = 0_u64;
    let mut unknown_think_time = false;
    let mut serialized_async = false;
    let mut target_output_tokens = Vec::with_capacity(session.calls.len());
    // Per-message lowering results indexed by global history position.
    let mut lowered_messages: Vec<Option<LoweredRequestMessage>> = Vec::new();
    for (index, call) in session.calls.iter().enumerate() {
        let node_id = format!("llm_{index}");
        // The previous call's recorded invocations execute between it and
        // this call: live execution replaces the recorded interval, and only
        // the residual think/harness delay is retained as pacing.
        if index > 0 {
            let previous_call = &session.calls[index - 1];
            if profile.execute_tools && !previous_call.actions.is_empty() {
                tool_count += 1;
                let tool_id = format!("tool_{tool_count}");
                let (tool_node, action_count, has_async) =
                    lower_tool_node(session, previous_call, &tool_id)?;
                completed_tool_count += action_count;
                serialized_async |= has_async;
                Arc::make_mut(&mut graph.state).insert(
                    format!("{tool_id}_output"),
                    ChannelSpec {
                        channel_type: ChannelType::Text,
                        reducer: ReducerName::Overwrite,
                        unused_output: false,
                    },
                );
                Arc::make_mut(&mut graph.nodes)
                    .insert(tool_id.clone(), ExecutableGraphNode::Tool(tool_node));
                let previous = previous_node.as_deref().ok_or_else(|| {
                    session_error(session, "tool transition lacks its predecessor node")
                })?;
                super::super::graph_build::add_edge(&mut graph, previous, &tool_id, None);
                let think_us = think_residual_us(&session.calls, index - 1);
                if think_us.is_none() {
                    unknown_think_time = true;
                    warnings.insert(GraphInputWarning::new(
                        "unknown_think_time",
                        BTreeMap::from([("trace_id".into(), session.session_id.clone())]),
                    ));
                }
                super::super::graph_build::add_edge(&mut graph, &tool_id, &node_id, think_us);
            } else {
                let previous = previous_node.as_deref().ok_or_else(|| {
                    session_error(session, "model transition lacks its predecessor node")
                })?;
                super::super::graph_build::add_edge(
                    &mut graph,
                    previous,
                    &node_id,
                    call.delay_after_previous_us,
                );
            }
        } else {
            super::super::graph_build::add_edge(&mut graph, START_NODE_ID, &node_id, None);
        }
        let request_messages = session.request_messages(index).ok_or_else(|| {
            session_error(
                session,
                "imported request history does not match inferred model calls",
            )
        })?;
        // The shared history is the common prefix every call replays, so a
        // message already lowered for an earlier call is reused by its global
        // position instead of being re-serialized, re-tokenized, and
        // re-interned once per later call.
        let window_start = if session.request_history.uses_per_call_history() {
            None
        } else {
            Some(
                session
                    .request_history
                    .message_window(index)
                    .map(|(start, _)| start)
                    .ok_or_else(|| {
                        session_error(
                            session,
                            "imported request history does not match inferred model calls",
                        )
                    })?,
            )
        };
        let mut program = ProgramId::EMPTY;
        let mut input_tokens = 0_u64;
        for (offset, message) in request_messages.iter().enumerate() {
            let lowered_message = match window_start {
                Some(start) => {
                    let global = start.checked_add(offset).ok_or_else(|| {
                        session_error(session, "imported request history window exceeds usize")
                    })?;
                    if lowered_messages.len() <= global {
                        lowered_messages.resize(global + 1, None);
                    }
                    match lowered_messages[global] {
                        Some(cached) => cached,
                        None => {
                            let computed =
                                lower_request_message(session, message, tokenizer, store)?;
                            lowered_messages[global] = Some(computed);
                            computed
                        }
                    }
                }
                None => lower_request_message(session, message, tokenizer, store)?,
            };
            input_tokens = input_tokens
                .checked_add(lowered_message.tokens)
                .ok_or_else(|| {
                    session_error(session, "imported request input token count exceeds u64")
                })?;
            program = programs
                .node(
                    Some(program),
                    &[PromptItem::Seg(lowered_message.view)],
                    lowered_message.tokens,
                    0,
                    store,
                )
                .map_err(|_| session_error(session, "could not compile imported prompt program"))?;
        }
        if program == ProgramId::EMPTY {
            return Err(session_error(
                session,
                "imported model call has no reconstructed request messages",
            ));
        }
        // A native trajectory call carries its exact request-plane payloads
        // (the `model_call_planned` blobs): the offered tools array, the
        // sampling-derived additional body and the per-call output cap. The
        // importer is the single validation point for those wires.
        let wire = call.wire.as_ref();
        let tools = wire
            .and_then(|wire| wire.tools_wire.clone())
            .map(|wire| {
                store
                    .intern_raw(wire)
                    .map_err(|_| session_error(session, "could not intern imported tools payload"))
            })
            .transpose()?;
        let additional_body = wire
            .and_then(|wire| wire.additional_body_wire.clone())
            .map(|wire| {
                aiperf_core::model::graph::body::decode_additional_body_wire(
                    &wire,
                    "recorded trajectory additional body",
                )
                .map_err(|_| {
                    session_error(session, "recorded additional request body is invalid")
                })?;
                store.intern_raw(wire).map_err(|_| {
                    session_error(session, "could not intern imported additional body payload")
                })
            })
            .transpose()?;
        let max_tokens =
            match wire.and_then(|wire| wire.max_output_tokens) {
                Some(0) => {
                    return Err(session_error(
                        session,
                        "recorded output-token cap must be positive",
                    ));
                }
                Some(tokens) => Some(usize::try_from(tokens).map_err(|_| {
                    session_error(session, "recorded output-token cap exceeds usize")
                })?),
                None if wire.is_some() => None,
                None => Some(profile.fallback_max_tokens),
            };
        Arc::make_mut(&mut graph.state).insert(
            format!("{node_id}_output"),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        let mut node_metadata =
            BTreeMap::from([("input_tokens".into(), Value::from(input_tokens))]);
        if call.aggregated_step {
            node_metadata.insert("aggregated_step".into(), Value::Bool(true));
        }
        Arc::make_mut(&mut graph.nodes).insert(
            node_id.clone(),
            ExecutableGraphNode::Llm(LlmNode {
                output: format!("{node_id}_output"),
                streaming: profile.streaming,
                inputs: Vec::new(),
                min_start_delay_us: None,
                max_tokens,
                program,
                request: Some(LlmRequestSpec::raw_messages(
                    // A native trajectory carries the exact per-call tools
                    // payload; an ATIF session carries session-level recorded
                    // definitions. No source carries both.
                    tools.or(tool_definitions),
                    profile
                        .use_recorded_model
                        .then(|| call.model.clone().or_else(|| session.model.clone()))
                        .flatten(),
                    additional_body,
                )),
                recorded_assistant_response: None,
                current_turn_messages: None,
                metadata: node_metadata,
            }),
        );
        previous_node = Some(node_id);
        // Only an exact-wire call propagates its recorded completion usage;
        // provider-native imports keep a zero fill.
        target_output_tokens.push(if call.wire.is_some() {
            call.output_tokens.unwrap_or(0)
        } else {
            0
        });
    }
    let previous_node = previous_node.ok_or_else(|| {
        session_error(
            session,
            "imported session contains no inferred model calls after parsing",
        )
    })?;
    // Terminal invocations follow the final call as recorded.
    let terminal_node = if profile.execute_tools
        && let Some(last_call) = session.calls.last()
        && !last_call.actions.is_empty()
    {
        tool_count += 1;
        let tool_id = format!("tool_{tool_count}");
        let (tool_node, action_count, has_async) = lower_tool_node(session, last_call, &tool_id)?;
        completed_tool_count += action_count;
        serialized_async |= has_async;
        Arc::make_mut(&mut graph.state).insert(
            format!("{tool_id}_output"),
            ChannelSpec {
                channel_type: ChannelType::Text,
                reducer: ReducerName::Overwrite,
                unused_output: false,
            },
        );
        Arc::make_mut(&mut graph.nodes)
            .insert(tool_id.clone(), ExecutableGraphNode::Tool(tool_node));
        super::super::graph_build::add_edge(&mut graph, &previous_node, &tool_id, None);
        tool_id
    } else {
        previous_node
    };
    super::super::graph_build::add_edge(&mut graph, &terminal_node, END_NODE_ID, None);
    // A native trajectory records the exact request message wires the live
    // agent sent (provider-native imports reconstruct them), plus per-call
    // usage, tool schemas and completion timestamps; provider-native imports
    // lack those.
    let has_exact_wires = session.source == ImportedAgentSource::AiperfTrajectory;
    let tool_schema_available = session.calls.iter().any(|call| call.tool_schema_available);
    let mut annotations = BTreeMap::from([
        ("source_format".into(), Value::String(source.into())),
        ("request_wire_exact".into(), Value::Bool(has_exact_wires)),
        (
            "tool_schema_available".into(),
            Value::Bool(tool_definitions.is_some() || tool_schema_available),
        ),
        (
            "output_tokens_available".into(),
            Value::Bool(
                !session.calls.is_empty()
                    && session
                        .calls
                        .iter()
                        .all(|call| call.output_tokens.is_some()),
            ),
        ),
        (
            "model_latency_available".into(),
            Value::Bool(has_exact_wires),
        ),
        ("reasoning_included".into(), Value::Bool(false)),
        (
            "tool_results_complete".into(),
            Value::Bool(session.tool_results_complete),
        ),
        (
            "subagent_topology".into(),
            Value::String(
                if session.parent.is_some() {
                    "sibling"
                } else {
                    "none"
                }
                .into(),
            ),
        ),
        (
            "ignored_record_count".into(),
            Value::from(session.ignored_record_count),
        ),
        (
            "omitted_reasoning_count".into(),
            Value::from(session.omitted_reasoning_count),
        ),
        ("cwd_present".into(), Value::Bool(session.cwd_present)),
        (
            "git_branch_present".into(),
            Value::Bool(session.git_branch_present),
        ),
    ]);
    if let Some(atif) = &session.atif {
        annotations.insert(
            "source_version".into(),
            Value::String(atif.source_version.clone()),
        );
        annotations.insert(
            "call_count_inferred".into(),
            Value::Bool(atif.call_count_inferred),
        );
        annotations.insert(
            "aggregated_steps".into(),
            Value::from(atif.aggregated_steps),
        );
        let call_count = session.calls.len() as f64;
        annotations.insert(
            "aggregated_step_share".into(),
            Value::from(atif.aggregated_steps as f64 / call_count),
        );
        annotations.insert(
            "copied_context_steps".into(),
            Value::from(atif.copied_context_steps),
        );
        annotations.insert(
            "non_tool_observations".into(),
            Value::from(atif.non_tool_observations),
        );
        annotations.insert(
            "subagent_trajectory_refs".into(),
            Value::from(atif.subagent_trajectory_refs),
        );
        annotations.insert(
            "continued_trajectory_ref_present".into(),
            Value::Bool(atif.continued_trajectory_ref_present),
        );
        annotations.insert(
            "context_boundaries_honored".into(),
            Value::from(atif.context_boundaries_honored),
        );
    }
    if let Some(parent) = &session.parent {
        annotations.insert(
            "parent_session_id".into(),
            Value::String(parent.session_id.clone()),
        );
        annotations.insert(
            "parent_tool_use_id".into(),
            Value::String(parent.tool_use_id.clone()),
        );
    }
    graph.programs = programs.finish();
    if unknown_think_time {
        annotations.insert("unknown_think_time".into(), Value::Bool(true));
    }
    if serialized_async {
        annotations.insert("serialized_async".into(), Value::Bool(true));
    }
    // A trajectory that recorded any stop other than `submit` never
    // verifies as a completed session: the fold classifies it partial
    // (the recorded call set replays fully, but the recorded session
    // itself did not complete).
    if session
        .stop_reason
        .as_ref()
        .is_some_and(|stop| *stop != aiperf_core::model::agent::stop::AgentStopReason::Submitted)
    {
        annotations.insert("recorded_stop_unverified".into(), Value::Bool(true));
    }
    Ok(GraphTraceProgram {
        report_session_num: None,
        request_identity: None,
        profiling: GraphTracePlan {
            graph,
            trace: TraceRecord {
                id: session.session_id.clone(),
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
            source_digest: session.source_digest.clone(),
            normalization_target_digest: None,
            target_output_tokens,
            expected_llm_node_count: session.calls.len() as u64,
            expected_tool_node_count: if profile.execute_tools {
                completed_tool_count
            } else {
                session.completed_tool_count
            },
            request_profile_identity: profile.identity,
            comparability_annotations: annotations,
        }),
        driver: TraceDriverSpec::recorded_replay(),
    })
}

/// One request message lowered once and reused by every call that replays it.
///
/// The view is the interned message's exact wire range and `tokens` is its
/// authoritative count, so a cached entry produces the same prompt program
/// node an uncached lowering would.
#[derive(Clone, Copy)]
struct LoweredRequestMessage {
    view: ByteView,
    tokens: u64,
}

/// The input bytes a session's retained request messages contribute.
///
/// A shared history retains one copy of each message; per-call request
/// vectors keep one copy per call, so their total counts every copy.
fn authored_message_bytes(session: &ImportedAgentSession) -> usize {
    if session.request_history.uses_per_call_history() {
        session
            .calls
            .iter()
            .flat_map(|call| call.request_messages.iter())
            .map(|message| message.wire.len())
            .sum()
    } else {
        session.request_history.wire_bytes()
    }
}

/// Validate, canonicalize, tokenize, and intern one retained request message.
fn lower_request_message(
    session: &ImportedAgentSession,
    message: &RawJsonMessage,
    tokenizer: &dyn TextTokenizer,
    store: &mut LayeredSegmentBuilder,
) -> Result<LoweredRequestMessage, ImportedAgentError> {
    if message.role.is_empty() {
        return Err(session_error(
            session,
            "imported request message has an empty role",
        ));
    }
    let wire: serde_json::Value = serde_json::from_slice(&message.wire)
        .map_err(|_| session_error(session, "imported request message is not valid JSON"))?;
    if wire.get("role").and_then(serde_json::Value::as_str) != Some(&message.role) {
        return Err(session_error(
            session,
            "imported request message role disagrees with serialized wire",
        ));
    }
    // The endpoint decodes each message and serializes the enclosing payload
    // canonically. Count that exact message representation, rather than source
    // whitespace/key ordering that never reaches the request wire or its
    // recorded ISL metric.
    let message_text = serde_json::to_string(&wire)
        .map_err(|_| session_error(session, "could not serialize imported request message"))?;
    let message_tokens = tokenizer
        .encode(&message_text)
        .map_err(|_| session_error(session, "could not tokenize imported request message"))?;
    let tokens = u64::try_from(message_tokens.len())
        .map_err(|_| session_error(session, "imported request message token count exceeds u64"))?;
    let handle = store
        .intern_message(
            message.role.as_str(),
            message.wire.clone(),
            message_tokens.into_boxed_slice(),
        )
        .map_err(|_| session_error(session, "could not intern imported request message"))?;
    let view = store
        .view(handle)
        .map_err(|_| session_error(session, "could not resolve imported message wire"))?;
    Ok(LoweredRequestMessage { view, tokens })
}

/// The closed v1 tool-implementation registry for imported sessions.
enum RegistryEntry {
    Shell,
    Poll,
    Submit,
}

/// Map a recorded tool name to its registered implementation family.
fn registry_entry(tool: &str) -> Option<RegistryEntry> {
    match tool {
        "bash" => Some(RegistryEntry::Shell),
        "bash_poll" => Some(RegistryEntry::Poll),
        "submit" => Some(RegistryEntry::Submit),
        _ => None,
    }
}

/// The fixed refusal observations the live runner records for a call it
/// never dispatched (the agent runner's `synthetic(..)`): a
/// schema-invalid or unknown tool call, or a valid call with no tool
/// dispatcher attached. Both are recorded as a synthetic `Exited{2}` whose
/// entire output is the refusal text, and the session continued.
const RECORDED_REFUSAL_OUTPUTS: [&[u8]; 2] = [b"invalid or unknown tool call", b"unsupported tool"];

/// Whether the recording proves the call was refused at validation and never
/// executed: a synthetic `Exited{2}` whose recorded output digest matches one
/// of the runner's fixed refusal observations. A real command that happens to
/// exit 2 keeps its own output digest and stays executable; the digest is the
/// content-level proof, never the exit code alone.
fn is_recorded_refusal(action: &ImportedToolAction) -> bool {
    if !matches!(
        action.termination,
        Some(ImportedToolTermination::Exited { code: 2 })
    ) {
        return false;
    }
    let Some(digest) = action.output_blake3.as_deref() else {
        return false;
    };
    RECORDED_REFUSAL_OUTPUTS
        .iter()
        .any(|output| blake3::hash(output).to_hex().as_str() == digest)
}

/// The declared disposition of one recorded action.
fn disposition_of(
    action: &ImportedToolAction,
) -> aiperf_core::model::graph::model::ToolDisposition {
    use aiperf_core::model::graph::model::ToolDisposition as D;
    match action.termination {
        Some(ImportedToolTermination::Denied) => D::RecordedDenied,
        // A confirmation-answered submit (the shell presets' double-confirm)
        // was answered by the harness, never executed and never settled: the
        // recorded confirmation observation is replayed as evidence and the
        // trace continues — only the settling submit below completes it.
        Some(ImportedToolTermination::ConfirmationAnswered) => D::RecordedDenied,
        Some(ImportedToolTermination::Interrupted) | Some(ImportedToolTermination::SandboxLost) => {
            D::Interrupted
        }
        None if action.planned_at_ns.is_none() => D::Interrupted,
        // A call the live runner refused at validation never executed: the
        // refusal is replayed as evidence and is never counted successful.
        _ if is_recorded_refusal(action) => D::RecordedDenied,
        _ => match registry_entry(&action.tool) {
            // Only a proven clean submit ends the replay as a submission: a
            // recorded exit-0 (native trajectory; the double-confirm's
            // unconfirmed answer records `ConfirmationAnswered`, handled
            // above) or a correlated completion observation (ATIF). A
            // schema-rejected submit was refused above; any other outcome
            // never submitted.
            Some(RegistryEntry::Submit) => match action.termination {
                Some(ImportedToolTermination::Exited { code: 0 })
                | Some(ImportedToolTermination::Completed) => D::Submit,
                None => D::Interrupted,
                _ => D::RecordedDenied,
            },
            Some(RegistryEntry::Poll) => D::Poll,
            Some(RegistryEntry::Shell) => match action.termination {
                None => D::Interrupted,
                _ => D::Execute,
            },
            // The registry gate ran before any lowering.
            None => D::Execute,
        },
    }
}

#[cfg(test)]
thread_local! {
    /// Number of `(call, action)` pairs `think_residual_us` examined.
    ///
    /// A quadratic caller scan shows up here as an exact square: one call per
    /// gap times every call in the session.
    static THINK_SCAN_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_think_scan_visits() {
    THINK_SCAN_VISITS.with(|count| count.set(0));
}

#[cfg(test)]
fn think_scan_visits() -> usize {
    THINK_SCAN_VISITS.with(std::cell::Cell::get)
}

/// The residual think/harness delay retained for the transition into call
/// `gap + 1` (its predecessor's tool-inclusive gap minus the union of the
/// recorded tool intervals attributed to it). `None` is unknown evidence,
/// never a measured zero (which is `Some(0.0)`).
///
/// A poll's observation window is command-lifetime evidence, never think time:
/// it subtracts from the gap after the call that declared the poll. Only that
/// call's own actions can therefore replace the interval it recorded, so the
/// scan is bounded to `calls[gap]`. Walking every call in the session for each
/// gap made this quadratic in the call count.
fn think_residual_us(calls: &[super::ImportedModelCall], gap: usize) -> Option<f64> {
    let gap_us = calls.get(gap + 1)?.delay_after_previous_us?;
    let start = calls[gap].settled_at_ns?;
    let end = calls[gap + 1].started_at_ns?;
    let mut windows: Vec<(i64, i64)> = Vec::new();
    for action in &calls[gap].actions {
        #[cfg(test)]
        THINK_SCAN_VISITS.with(|count| count.update(|value| value + 1));
        let disposition = disposition_of(action);
        let replaces_recorded_time = matches!(
            disposition,
            aiperf_core::model::graph::model::ToolDisposition::Execute
                | aiperf_core::model::graph::model::ToolDisposition::Poll
        );
        if !replaces_recorded_time {
            continue;
        }
        match (action.planned_at_ns, action.completed_at_ns) {
            (Some(planned), Some(completed)) => {
                let planned = planned.max(start);
                let completed = completed.min(end);
                if completed > planned {
                    windows.push((planned, completed));
                }
            }
            // Executed work with no recorded interval is unknown
            // evidence, never a zero.
            _ if disposition == aiperf_core::model::graph::model::ToolDisposition::Execute => {
                return None;
            }
            _ => {}
        }
    }
    windows.sort_unstable();
    let mut covered: Option<(i64, i64)> = None;
    let mut tool_ns = 0_i64;
    for (planned, completed) in windows {
        match covered {
            Some((_, covered_end)) if planned <= covered_end => {
                if completed > covered_end {
                    tool_ns += completed - covered_end;
                    covered = Some((planned, completed));
                }
            }
            _ => {
                tool_ns += completed - planned;
                covered = Some((planned, completed));
            }
        }
    }
    Some((gap_us - tool_ns as f64 / 1_000.0).max(0.0))
}

/// Build one tool node from a call's recorded actions: the executable
/// commands with their dispositions and recorded expectations. Returns the
/// node, the action count, and whether an asynchronous command was narrowed
/// to serialized execution.
fn lower_tool_node(
    session: &ImportedAgentSession,
    call: &super::ImportedModelCall,
    node_id: &str,
) -> Result<(ToolNode, u64, bool), ImportedAgentError> {
    let mut commands = Vec::with_capacity(call.actions.len());
    let mut tool_call_ids = Vec::with_capacity(call.actions.len());
    let mut dispositions = Vec::with_capacity(call.actions.len());
    let mut has_async = false;
    for action in &call.actions {
        let disposition = disposition_of(action);
        tool_call_ids.push(action.call_id.clone());
        match disposition {
            aiperf_core::model::graph::model::ToolDisposition::Execute => {
                has_async |= matches!(
                    action.termination,
                    Some(ImportedToolTermination::Running { .. })
                );
                commands.push(action.command.clone().ok_or_else(|| {
                    ImportedAgentError::new(
                        &session.source_path,
                        0,
                        source_label(session.source),
                        "message",
                        "an executable recorded action lacks its command",
                    )
                })?);
                dispositions.push(RecordedToolDisposition {
                    disposition,
                    exit_code: action.exit_code,
                    output_blake3: action.output_blake3.clone(),
                });
            }
            _ => {
                // Control-flow calls never dispatch; their command slot is
                // inert evidence.
                commands.push(action.command.clone().unwrap_or_default());
                dispositions.push(RecordedToolDisposition {
                    disposition,
                    exit_code: None,
                    output_blake3: None,
                });
            }
        }
    }
    let action_count = commands.len() as u64;
    let output = format!("{node_id}_output");
    Ok((
        ToolNode {
            output,
            commands,
            tool_call_ids,
            dispositions,
            execution_semantics: aiperf_core::model::graph::model::ToolExecutionSemantics::Standard,
            timeout_ns: None,
        },
        action_count,
        has_async,
    ))
}

fn source_label(source: ImportedAgentSource) -> &'static str {
    match source {
        ImportedAgentSource::Codex => "codex",
        ImportedAgentSource::ClaudeCode => "claude_code",
        ImportedAgentSource::AiperfTrajectory => "aiperf_trajectory",
        ImportedAgentSource::HarborAtif => "harbor_atif",
    }
}

fn session_error(session: &ImportedAgentSession, detail: &'static str) -> ImportedAgentError {
    ImportedAgentError::new(
        &session.source_path,
        0,
        source_label(session.source),
        "message",
        detail,
    )
}

#[cfg(test)]
mod think_scan_probe {
    use super::*;

    /// One synthetic call with a single recorded action, so the scan cost per
    /// gap is one pass over the whole session.
    fn calls(count: usize) -> Vec<super::super::ImportedModelCall> {
        (0..count)
            .map(|index| super::super::ImportedModelCall {
                source_id: format!("call_{index}"),
                request_messages: Vec::new(),
                model: None,
                delay_after_previous_us: Some(1_000.0),
                tool_schema_available: false,
                output_tokens: None,
                aggregated_step: false,
                wire: None,
                actions: vec![super::super::ImportedToolAction {
                    call_id: format!("action_{index}"),
                    tool: "bash".into(),
                    command: Some("true".into()),
                    planned_at_ns: Some(0),
                    completed_at_ns: Some(1),
                    duration_ns: Some(1),
                    termination: None,
                    exit_code: Some(0),
                    output_blake3: None,
                }],
                started_at_ns: Some(0),
                settled_at_ns: Some(1),
            })
            .collect()
    }

    /// Report the `(call, action)` pairs examined while lowering a session of
    /// `n` calls. Each of the `n - 1` gaps reads only its predecessor's own
    /// actions, so the count is linear in the call count. A session-wide scan
    /// per gap would make it quadratic (`n * (n - 1)`).
    #[test]
    fn think_residual_scan_visits_scale_with_call_count() {
        let mut observed = Vec::new();
        for n in [64usize, 256] {
            let calls = calls(n);
            reset_think_scan_visits();
            for gap in 0..n.saturating_sub(1) {
                let _ = think_residual_us(&calls, gap);
            }
            observed.push((n, think_scan_visits()));
        }
        println!("think scan visits: {observed:?}");
        assert_eq!(observed[0].1, 64 - 1);
        assert_eq!(observed[1].1, 256 - 1);
    }
}
