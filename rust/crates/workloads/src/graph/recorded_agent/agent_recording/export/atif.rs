// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor ATIF v1.8 writer DTOs: the serialize half of the grammar owned by
//! the importer ([`crate::graph::recorded_agent::agent_recording::import`]).
//!
//! Pinned Harbor @ bf991e49: the ATIF RFC and Harbor trajectory models. Every key set and key name here
//! mirrors the reader DTOs' accepted grammar exactly; fields the writer never
//! emits (`continued_trajectory_ref`, `subagent_trajectories`,
//! `reasoning_effort`, `is_copied_context`, and every `extra` member the
//! projection does not own) have no writer member, so a struct literal that
//! omits them cannot be constructed by accident. `Step.timestamp` and
//! `Metrics.extra` exist because the projection emits them under the
//! run-clock gate. The binding tests below decode writer bytes through the
//! public importer, which is the authority on acceptance.

use serde::Serialize;
use serde_json::{Map, Value};

/// The only ATIF schema version the writer emits (RFC v1.8; the importer
/// accepts v1.7/v1.8).
pub const ATIF_SCHEMA_VERSION: &str = "ATIF-v1.8";

/// The value of `extra.aiperf_results::export.projection`: every native export is a
/// lossy projection of `aiperf.trajectory/1`, never a byte-preserving
/// conversion, and the raw bytes must say so.
pub const LOSSY_PROJECTION_LABEL: &str = "lossy";

/// The export format identifier carried in `extra.aiperf_results::export.format`.
pub const EXPORT_FORMAT_ID: &str = "aiperf.atif-export/1";

/// The source schema identifier carried in `extra.aiperf_results::export.source_schema`.
pub const SOURCE_SCHEMA_ID: &str = "aiperf.trajectory/1";

/// The human-readable label carried in `notes`: names the projection, its
/// writer, and the Sensitive classification of the content.
pub const NOTES_LABEL: &str = "Lossy ATIF v1.8 projection of one aiperf.trajectory/1 eval \
     attempt, written by `aiperf eval export --format atif`. Sensitive: contains raw \
     prompts, model outputs and tool outputs.";

/// One timing fact excluded from the ATIF projection, with its native source.
///
/// Locations are relative to the exported trial directory. A location names
/// a JSON field and, for trajectory rows, the event selecting that field. It is
/// a source locator, not a claim that the optional artifact or measurement
/// exists. Absent first-token and ITL observations remain absent in the
/// native records.
#[derive(Debug, Serialize)]
pub struct TimingLoss {
    /// Stable identifier of the omitted fact.
    pub fact: &'static str,
    /// Native artifact and field locations retaining the fact when measured.
    pub native_locations: &'static [&'static str],
    /// Measurement semantics needed to interpret the native fact honestly.
    pub interpretation: &'static str,
}

/// One timing fact the ATIF projection emits, with its destination and gate.
/// The registry is fixed: whether a document's *values* carry the
/// fact depends on the run clock gate named in `conditions`, never on which
/// run is exported.
#[derive(Debug, Serialize)]
pub struct TimingEmission {
    /// Stable identifier of the emitted fact.
    pub fact: &'static str,
    /// Where the fact lands in the ATIF document.
    pub atif_location: &'static str,
    /// Native artifact and field locations the fact is read from.
    pub native_locations: &'static [&'static str],
    /// The gate conditions under which the fact is emitted.
    pub conditions: &'static str,
    /// Measurement semantics needed to interpret the emitted fact honestly.
    pub interpretation: &'static str,
}

/// Content for `extra.aiperf_results::export.omitted_timing` on a run whose
/// `trial.json` records its clock.
///
/// This fixed inventory deliberately depends on neither measured values nor
/// clock mode: it names what stays native even when the run-clock gate opens
/// ([`EMITTED_TIMING`] names what crosses). The native artifacts, not ATIF,
/// remain the timing authority. Attribution includes child paths, per-tool
/// identities and parallel overlap; summing tool durations is not a session
/// wall-time measurement.
pub const OMITTED_TIMING: &[TimingLoss] = &[
    TimingLoss {
        fact: "model_call_first_token_anchor",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_first_token; event.model_call_first_token.call and path",
        ],
        interpretation: "Marker recorded at settlement whose at_ns is the client-observed first-token arrival on the run's clock timeline, not a TTFT by itself; records-plane metrics remain authoritative. Absence is not zero TTFT.",
    },
    TimingLoss {
        fact: "model_call_completed_anchor",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_completed; event.model_call_completed.call and path",
        ],
        interpretation: "Injected-clock completion anchor; planned-to-completed is not records-plane request latency.",
    },
    TimingLoss {
        fact: "other_trajectory_event_anchors",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.started for non-root sessions, event.model_call_planned for calls that never project, event.model_call_failed, event.format_error, event.child_started, event.child_stopped and event.stopped; seq and path",
        ],
        interpretation: "Includes failed, rejected and delegated-session anchors, even when their calls or sessions are not projected. The root session's started.at_ns and projected calls' planned.at_ns are emitted as step timestamps (see emitted_timing).",
    },
    TimingLoss {
        fact: "tool_call_anchors_and_parallel_attribution",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.tool_call_planned and event.tool_call_completed; their call_id, seq and path",
            "trajectory.jsonl: event.model_call_completed.tool_calls[].call_id",
        ],
        interpretation: "Per-tool identities correlate plans and completions to model turns; overlapping tool intervals are not sequential wall time.",
    },
    TimingLoss {
        fact: "tool_timeout_duration",
        native_locations: &[
            "trajectory.jsonl: event.tool_call_completed.termination.timed_out.after_ns",
        ],
        interpretation: "Timeout detail is lost when termination is flattened to timed_out; it is distinct from measured duration_ns.",
    },
    TimingLoss {
        fact: "waited_events",
        native_locations: &["trajectory.jsonl: at_ns, event.waited.kind, event.waited.ns and path"],
        interpretation: "Harness waits retain their kind and duration; these buckets are subtracted from working time.",
    },
    TimingLoss {
        fact: "session_time_ledger",
        native_locations: &[
            "trajectory.jsonl: event.stopped.ledger.wall_time_ns, queue_ns, provision_ns, backoff_ns and sink_ns; path",
        ],
        interpretation: "Working time is saturating wall minus the four wait buckets, not a sum of model or tool durations.",
    },
    TimingLoss {
        fact: "authored_timing_limits",
        native_locations: &[
            "trajectory.jsonl: event.started.limits and event.child_started.limits command_timeout_ns, wall_time_ns and working_time_ns",
        ],
        interpretation: "Authored limits constrain execution; they are not measured elapsed times.",
    },
    TimingLoss {
        fact: "request_record_anchors_and_linkage",
        native_locations: &[
            "records.jsonl: metadata.request_start_monotonic_ns, first_token_monotonic_ns, request_end_monotonic_ns, credit_issued_monotonic_ns and cancellation_time_monotonic_ns",
            "trajectory.jsonl: event.model_call_completed.record_uuid; records.jsonl: metadata.x_request_id",
        ],
        interpretation: "Transport-plane anchors differ from trajectory intent/settlement; native record_uuid links the completed call to its request row. Listener rows have their own identities.",
    },
    TimingLoss {
        fact: "request_chunk_decode_and_second_token_timing",
        native_locations: &[
            "records.jsonl: metrics.inter_chunk_latency, time_to_second_token, decode_duration, full_decode_duration and full_response_inter_token_latency (value and unit)",
        ],
        interpretation: "Chunk spacing, second-token timing and decode durations are distinct measurements; full-response variants retain the endpoint's complete output window. Missing measurements remain absent, including ITL below two output tokens.",
    },
    TimingLoss {
        fact: "request_http_timing_breakdown",
        native_locations: &[
            "records.jsonl: metrics.http_req_blocked, http_req_dns_lookup, http_req_connecting, http_req_sending, http_req_waiting, http_req_receiving, http_req_duration, http_req_connection_overhead and http_req_total (value and unit)",
        ],
        interpretation: "Transport stage measurements are not interchangeable with TTFT or total request latency. Replayed observations do not invent unobserved DNS, connect or pool stages.",
    },
    TimingLoss {
        fact: "other_time_unit_metric_observations",
        native_locations: &[
            "records.jsonl: metrics.time_to_first_output_token, credit_drop_latency, usage_prompt_audio_seconds, total_usage_prompt_audio_seconds, network_adjusted_request_latency, network_adjusted_time_to_first_token, network_adjusted_time_to_first_output_token, network_rtt, stream_setup_latency, stream_prefill_latency, audio_duration, image_latency, video_inference_time, effective_latency, credit_to_start_latency, time_to_last_round_trip, avg_round_trip_time, replay_send_schedule_offset, replay_sched_lag_p50, replay_sched_lag_p90 and replay_sched_lag_p99 (value and unit)",
        ],
        interpretation: "Endpoint, accounting, scheduling and replay-specific time-unit metrics retain their own units and semantics; this locator inventory never asserts that unsupported or unexercised modalities were measured.",
    },
];

/// Content for `extra.aiperf_results::export.emitted_timing` on a run whose
/// `trial.json` records its clock: the facts the projection
/// emits, where they land, and the gate each carries.
pub const EMITTED_TIMING: &[TimingEmission] = &[
    TimingEmission {
        fact: "step_timestamp",
        atif_location: "steps[].timestamp (RFC3339 UTC, millisecond precision)",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_planned for the step's call (model-call steps) and at_ns on the root session's event.started (seed steps)",
            "trial.json: clock.utc_anchor (utc_ns, monotonic_ns, uncertainty_ns)",
        ],
        conditions: "Every step is stamped exactly when trial.json records clock.domain real with a well-formed UTC anchor; a virtual or unanchored clock means no step carries a timestamp (all-or-nothing per document).",
        interpretation: "The step's turn-start instant projected through the run's UTC anchor. Inter-step deltas include tool execution and harness waits; they are not model latency.",
    },
    TimingEmission {
        fact: "tool_call_wall_duration",
        atif_location: "steps[].tool_calls[].extra.aiperf_duration_ms",
        native_locations: &[
            "trajectory.jsonl: event.tool_call_completed.duration_ns, event.tool_call_completed.call_id and path",
        ],
        conditions: "Emitted under the same run-clock gate as step timestamps; absent when no step is stamped.",
        interpretation: "Each tool's measured wall duration in milliseconds, including parallel calls; their sum may exceed elapsed session wall time.",
    },
    TimingEmission {
        fact: "request_ttft_itl_and_latency",
        atif_location: "steps[].metrics.extra.aiperf_timing.{time_to_first_token, inter_token_latency, request_latency} as {value, unit} with source and clock members",
        native_locations: &[
            "records.jsonl: metrics.time_to_first_token, metrics.inter_token_latency and metrics.request_latency (value and unit), joined to the step's call by trajectory event.model_call_completed.record_uuid matching records.jsonl metadata.x_request_id",
        ],
        conditions: "Emitted under the same run-clock gate as step timestamps, per member, only when the joined records.jsonl row carries the metric; absent measurements stay absent (never zero-filled).",
        interpretation: "Per-call timing summaries pass through from the records plane with their values and units unreinterpreted; records.jsonl remains the per-call timing authority.",
    },
];

/// The timing-loss inventory for a run whose `trial.json` carries no `clock` member.
///
/// Such an export fails the run-clock gate closed and carries this exact
/// 15-entry inventory: no `emitted_timing` member, no `timing` block, no step
/// timestamps. Do not reorder or extend this array; new native timing facts
/// belong in [`OMITTED_TIMING`] or [`EMITTED_TIMING`] only.
pub const OMITTED_TIMING_PRE_CLOCK_GATE: &[TimingLoss] = &[
    TimingLoss {
        fact: "model_call_planned_anchor",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_planned; event.model_call_planned.call and path",
        ],
        interpretation: "Injected-clock write-ahead intent, not necessarily transport request start.",
    },
    TimingLoss {
        fact: "model_call_first_token_anchor",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_first_token; event.model_call_first_token.call and path",
        ],
        interpretation: "Marker recorded at settlement whose at_ns is the client-observed first-token arrival on the run's clock timeline, not a TTFT by itself; records-plane metrics remain authoritative. Absence is not zero TTFT.",
    },
    TimingLoss {
        fact: "model_call_completed_anchor",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.model_call_completed; event.model_call_completed.call and path",
        ],
        interpretation: "Injected-clock completion anchor; planned-to-completed is not records-plane request latency.",
    },
    TimingLoss {
        fact: "other_trajectory_event_anchors",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.started, event.model_call_failed, event.format_error, event.child_started, event.child_stopped and event.stopped; seq and path",
        ],
        interpretation: "Includes failed, rejected and delegated-session anchors, even when their calls or sessions are not projected.",
    },
    TimingLoss {
        fact: "tool_call_anchors_and_parallel_attribution",
        native_locations: &[
            "trajectory.jsonl: at_ns on event.tool_call_planned and event.tool_call_completed; their call_id, seq and path",
            "trajectory.jsonl: event.model_call_completed.tool_calls[].call_id",
        ],
        interpretation: "Per-tool identities correlate plans and completions to model turns; overlapping tool intervals are not sequential wall time.",
    },
    TimingLoss {
        fact: "tool_call_wall_duration",
        native_locations: &[
            "trajectory.jsonl: event.tool_call_completed.duration_ns, event.tool_call_completed.call_id and path",
        ],
        interpretation: "Each tool's measured wall duration, including parallel calls; their sum may exceed elapsed session wall time.",
    },
    TimingLoss {
        fact: "tool_timeout_duration",
        native_locations: &[
            "trajectory.jsonl: event.tool_call_completed.termination.timed_out.after_ns",
        ],
        interpretation: "Timeout detail is lost when termination is flattened to timed_out; it is distinct from measured duration_ns.",
    },
    TimingLoss {
        fact: "waited_events",
        native_locations: &["trajectory.jsonl: at_ns, event.waited.kind, event.waited.ns and path"],
        interpretation: "Harness waits retain their kind and duration; these buckets are subtracted from working time.",
    },
    TimingLoss {
        fact: "session_time_ledger",
        native_locations: &[
            "trajectory.jsonl: event.stopped.ledger.wall_time_ns, queue_ns, provision_ns, backoff_ns and sink_ns; path",
        ],
        interpretation: "Working time is saturating wall minus the four wait buckets, not a sum of model or tool durations.",
    },
    TimingLoss {
        fact: "authored_timing_limits",
        native_locations: &[
            "trajectory.jsonl: event.started.limits and event.child_started.limits command_timeout_ns, wall_time_ns and working_time_ns",
        ],
        interpretation: "Authored limits constrain execution; they are not measured elapsed times.",
    },
    TimingLoss {
        fact: "request_record_anchors_and_linkage",
        native_locations: &[
            "records.jsonl: metadata.request_start_monotonic_ns, first_token_monotonic_ns, request_end_monotonic_ns, credit_issued_monotonic_ns and cancellation_time_monotonic_ns",
            "trajectory.jsonl: event.model_call_completed.record_uuid; records.jsonl: metadata.x_request_id",
        ],
        interpretation: "Transport-plane anchors differ from trajectory intent/settlement; native record_uuid links the completed call to its request row. Listener rows have their own identities.",
    },
    TimingLoss {
        fact: "request_ttft_itl_and_latency",
        native_locations: &[
            "records.jsonl: metrics.time_to_first_token, metrics.inter_token_latency and metrics.request_latency (value and unit)",
        ],
        interpretation: "Use the records-plane metrics with their units and token-accounting semantics; absent TTFT/ITL remains absent, never fabricated from trajectory anchors.",
    },
    TimingLoss {
        fact: "request_chunk_decode_and_second_token_timing",
        native_locations: &[
            "records.jsonl: metrics.inter_chunk_latency, time_to_second_token, decode_duration, full_decode_duration and full_response_inter_token_latency (value and unit)",
        ],
        interpretation: "Chunk spacing, second-token timing and decode durations are distinct measurements; full-response variants retain the endpoint's complete output window. Missing measurements remain absent, including ITL below two output tokens.",
    },
    TimingLoss {
        fact: "request_http_timing_breakdown",
        native_locations: &[
            "records.jsonl: metrics.http_req_blocked, http_req_dns_lookup, http_req_connecting, http_req_sending, http_req_waiting, http_req_receiving, http_req_duration, http_req_connection_overhead and http_req_total (value and unit)",
        ],
        interpretation: "Transport stage measurements are not interchangeable with TTFT or total request latency. Replayed observations do not invent unobserved DNS, connect or pool stages.",
    },
    TimingLoss {
        fact: "other_time_unit_metric_observations",
        native_locations: &[
            "records.jsonl: metrics.time_to_first_output_token, credit_drop_latency, usage_prompt_audio_seconds, total_usage_prompt_audio_seconds, network_adjusted_request_latency, network_adjusted_time_to_first_token, network_adjusted_time_to_first_output_token, network_rtt, stream_setup_latency, stream_prefill_latency, audio_duration, image_latency, video_inference_time, effective_latency, credit_to_start_latency, time_to_last_round_trip, avg_round_trip_time, replay_send_schedule_offset, replay_sched_lag_p50, replay_sched_lag_p90 and replay_sched_lag_p99 (value and unit)",
        ],
        interpretation: "Endpoint, accounting, scheduling and replay-specific time-unit metrics retain their own units and semantics; this locator inventory never asserts that unsupported or unexercised modalities were measured.",
    },
];

/// Build the fixed, non-empty timing-loss label for an ATIF export of a run
/// whose trial records its clock.
///
/// The eval projection inserts this value at
/// `extra.aiperf_results::export.omitted_timing` alongside its other loss labels.
pub fn omitted_timing() -> Value {
    serde_json::json!(OMITTED_TIMING)
}

/// Build the fixed emitted-timing registry label ([`EMITTED_TIMING`]).
///
/// The eval projection inserts this value at
/// `extra.aiperf_results::export.emitted_timing`.
pub fn emitted_timing() -> Value {
    serde_json::json!(EMITTED_TIMING)
}

/// Build the frozen pre-clock-persistence timing-loss label
/// ([`OMITTED_TIMING_PRE_CLOCK_GATE`]) for a run whose trial predates clock
/// persistence. The eval projection inserts it at
/// `extra.aiperf_results::export.omitted_timing` and adds nothing else timing-related.
pub fn omitted_timing_pre_clock_gate() -> Value {
    serde_json::json!(OMITTED_TIMING_PRE_CLOCK_GATE)
}

/// The root ATIF trajectory document (writer half of the importer's
/// `Trajectory`).
#[derive(Debug, Serialize)]
pub struct Trajectory {
    /// The ATIF compatibility marker; always [`ATIF_SCHEMA_VERSION`].
    pub schema_version: &'static str,
    /// Run-scoped session identity, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Per-document unique identifier (RFC v1.7).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory_id: Option<String>,
    /// The agent configuration.
    pub agent: Agent,
    /// The complete interaction history. The importer refuses an empty array,
    /// and the projection refuses to build one.
    pub steps: Vec<Step>,
    /// Design notes; carries [`NOTES_LABEL`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// Trajectory-level aggregate metrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_metrics: Option<FinalMetrics>,
    /// Root-level custom metadata; carries the `aiperf_results::export` label object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// The ATIF agent configuration (writer half of the importer's `Agent`).
#[derive(Debug, Serialize)]
pub struct Agent {
    /// The agent system name.
    pub name: String,
    /// The agent system version.
    pub version: String,
    /// The default model for the trajectory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// Tool definitions in OpenAI function-calling schema, projected verbatim.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_definitions: Option<Vec<Value>>,
    /// Custom agent configuration not covered by the core schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// The step originator vocabulary (RFC: `"system"`, `"user"`, `"agent"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepSource {
    /// A system prompt step.
    System,
    /// A user message step.
    User,
    /// An agent response step.
    Agent,
}

/// One ATIF step (writer half of the importer's `Step`; `step_id` is
/// sequential from 1, which the projection enforces and the importer
/// re-checks).
#[derive(Debug, Serialize)]
pub struct Step {
    /// The ordinal index of the step, starting from 1.
    pub step_id: u64,
    /// The step originator.
    pub source: StepSource,
    /// The dialogue message; text-only, possibly empty.
    pub message: String,
    /// The number of LLM inferences this step represents. The writer only
    /// ever records the RFC's one-LLM-per-step form (`Some(1)` on a model-call
    /// step) or a deterministic-dispatch marker (`Some(0)`), never an
    /// aggregate count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub llm_call_count: Option<u64>,
    /// The step-level model override; the projection uses the agent-level
    /// default instead, so this stays absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_name: Option<String>,
    /// The agent's structured tool invocations; agent steps only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Environment feedback correlated to this step's tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub observation: Option<Observation>,
    /// Per-step LLM metrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    /// The agent's explicit internal reasoning; carried for fidelity (the
    /// importer accepts it and never replays it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// When the step occurred (RFC v1.7, parse-validated only upstream). The
    /// projection stamps every step with its turn-start instant in RFC3339
    /// UTC exactly when the trial records a real run clock with a UTC
    /// anchor, and stamps no step otherwise — all-or-nothing per document;
    /// the member stays absent whenever the gate is closed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<String>,
    /// Custom step-level metadata not covered by the core schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// One structured tool invocation (writer half of the importer's
/// `ToolCall`; `tool_call_id` is the provider's identifier, 1..=256 bytes,
/// and `function_name` is 1..=64 bytes — both bounds the projection checks
/// before construction and the importer re-checks).
#[derive(Debug, Serialize)]
pub struct ToolCall {
    /// The provider's tool-call identifier.
    pub tool_call_id: String,
    /// The invoked function or tool name.
    pub function_name: String,
    /// The invocation arguments as a JSON object (possibly empty).
    pub arguments: Map<String, Value>,
    /// Custom tool-call metadata (RFC v1.7); the projection's labels for
    /// argument payloads the RFC cannot represent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// The observation container (writer half of the importer's `Observation`).
#[derive(Debug, Serialize)]
pub struct Observation {
    /// One result per correlated tool call.
    pub results: Vec<ObservationResult>,
}

/// One observation result (writer half of the importer's
/// `ObservationResult`; a result with `source_call_id` set must correlate to
/// a tool call in the same step, which the projection enforces by
/// construction and the importer re-checks).
#[derive(Debug, Serialize)]
pub struct ObservationResult {
    /// The same-step tool call this result answers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_call_id: Option<String>,
    /// The tool output; text-only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Custom result metadata (the projection's termination labels).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// Per-step LLM metrics (the projection carries the RFC's token fields, plus
/// the records-plane timing scalars in `extra` under the run-clock
/// gate).
#[derive(Debug, Serialize)]
pub struct Metrics {
    /// Total input tokens, cached included.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Generated tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    /// The cache-hit subset of `prompt_tokens`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
    /// Provider-specific or experimental metrics the core schema does not
    /// cover (RFC); the projection's `crate::timing` block lives here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
}

/// Trajectory-level aggregate metrics.
#[derive(Debug, Serialize)]
pub struct FinalMetrics {
    /// Sum of prompt tokens across steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_prompt_tokens: Option<u64>,
    /// Sum of completion tokens across steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_completion_tokens: Option<u64>,
    /// Sum of cached tokens across steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_cached_tokens: Option<u64>,
    /// The number of steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u64>,
}

impl Trajectory {
    /// Serialize in the writer's one deterministic form: two-space pretty
    /// JSON, struct-declaration key order, one trailing newline. Key order
    /// inside object-typed members (`arguments`, `extra`) follows the
    /// build's `serde_json` map ordering and is not contractual — the RFC
    /// types those members as objects and the round-trip proof compares
    /// them as parsed JSON.
    ///
    /// `serde_json::Value` cannot hold a non-finite number, and writing to a
    /// `Vec` cannot fail, so an error here means a `Serialize`
    /// implementation broke its contract.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::recorded_agent::agent_recording::import::{
        ImportedAgentReadSet, ImportedAgentSession, ImportedAgentSource, ImportedAgentSourceFile,
        ImportedSessionFamily, parse_imported_agent_sessions,
    };
    use serde_json::json;

    /// Build the writer's fullest shape: seed steps, one tool-calling model
    /// step with reasoning and metrics, one final answer step — stamped and
    /// carrying the timing extras, as a run whose clock gate opened
    /// writes them.
    fn full_trajectory() -> Trajectory {
        let mut arguments = Map::new();
        arguments.insert("key".to_owned(), json!("answer"));
        let mut result_extra = Map::new();
        result_extra.insert("aiperf_termination".to_owned(), json!("timed_out"));
        let mut tool_extra = Map::new();
        tool_extra.insert("aiperf_duration_ms".to_owned(), json!(12.5));
        let mut timing = Map::new();
        timing.insert(
            "aiperf_timing".to_owned(),
            json!({
                "source": "records.jsonl",
                "clock": "real",
                "time_to_first_token": { "value": 5.0, "unit": "ms" },
                "inter_token_latency": { "value": 2.5, "unit": "ms" },
                "request_latency": { "value": 10.0, "unit": "ms" }
            }),
        );
        let mut root_extra = Map::new();
        root_extra.insert(
            "aiperf_export".to_owned(),
            json!({
                "projection": LOSSY_PROJECTION_LABEL,
                "format": EXPORT_FORMAT_ID,
                "source_schema": SOURCE_SCHEMA_ID,
                "source_sha256": "00".repeat(32),
                "terminal": "stopped:submitted",
                "omitted_timing": omitted_timing(),
                "emitted_timing": emitted_timing(),
                "timing": {
                    "clock_domain": "real",
                    "step_timestamps": "emitted",
                    "anchor_source": "trial.json clock.utc_anchor",
                    "utc_anchor_uncertainty_ns": 500,
                    "step_timestamp_meaning": "model-call turn start (model_call_planned) on the run clock; seed steps anchor the attempt's started record",
                    "inter_step_delta_warning": "inter-step deltas include tool execution and harness waits; they are not model latency",
                    "per_call_timing_authority": "records.jsonl"
                },
                "omitted": {
                    "format_error_calls": 0,
                    "failed_calls": 0,
                    "no_settlement_record_calls": 0,
                    "child_sessions": 0
                }
            }),
        );
        Trajectory {
            schema_version: ATIF_SCHEMA_VERSION,
            session_id: Some("session-1".to_owned()),
            trajectory_id: Some(format!("aiperf-{}", "00".repeat(8))),
            agent: Agent {
                name: "aiperf".to_owned(),
                version: "0.0.0-test".to_owned(),
                model_name: Some("fixture-model".to_owned()),
                tool_definitions: Some(vec![json!({
                    "type": "function",
                    "function": {"name": "lookup", "description": "Read a value",
                        "parameters": {"type": "object",
                            "properties": {"key": {"type": "string"}}}}
                })]),
                extra: None,
            },
            steps: vec![
                Step {
                    step_id: 1,
                    source: StepSource::System,
                    message: "Follow the task.".to_owned(),
                    llm_call_count: None,
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: None,
                    reasoning_content: None,
                    timestamp: Some("2026-10-05T01:02:03.000Z".to_owned()),
                    extra: None,
                },
                Step {
                    step_id: 2,
                    source: StepSource::User,
                    message: "Read a value.".to_owned(),
                    llm_call_count: None,
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: None,
                    reasoning_content: None,
                    timestamp: Some("2026-10-05T01:02:03.000Z".to_owned()),
                    extra: None,
                },
                Step {
                    step_id: 3,
                    source: StepSource::Agent,
                    message: String::new(),
                    llm_call_count: Some(1),
                    model_name: None,
                    tool_calls: Some(vec![ToolCall {
                        tool_call_id: "call_lookup_1".to_owned(),
                        function_name: "lookup".to_owned(),
                        arguments,
                        extra: Some(tool_extra),
                    }]),
                    observation: Some(Observation {
                        results: vec![ObservationResult {
                            source_call_id: Some("call_lookup_1".to_owned()),
                            content: Some("42".to_owned()),
                            extra: Some(result_extra),
                        }],
                    }),
                    metrics: Some(Metrics {
                        prompt_tokens: Some(12),
                        completion_tokens: Some(4),
                        cached_tokens: Some(2),
                        extra: Some(timing),
                    }),
                    reasoning_content: Some("need the value first".to_owned()),
                    timestamp: Some("2026-10-05T01:02:03.250Z".to_owned()),
                    extra: None,
                },
                Step {
                    step_id: 4,
                    source: StepSource::Agent,
                    message: "The value is 42.".to_owned(),
                    llm_call_count: Some(1),
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: Some(Metrics {
                        prompt_tokens: Some(20),
                        completion_tokens: Some(5),
                        cached_tokens: Some(0),
                        extra: None,
                    }),
                    reasoning_content: None,
                    timestamp: Some("2026-10-05T01:02:03.500Z".to_owned()),
                    extra: None,
                },
            ],
            notes: Some(NOTES_LABEL.to_owned()),
            final_metrics: Some(FinalMetrics {
                total_prompt_tokens: Some(32),
                total_completion_tokens: Some(9),
                total_cached_tokens: Some(2),
                total_steps: Some(4),
            }),
            extra: Some(root_extra),
        }
    }

    /// Decode one written document through the public importer and return the
    /// single session it must yield.
    fn import_one(trajectory: &Trajectory) -> ImportedAgentSession {
        let scratch = tempfile::tempdir().expect("temporary ATIF directory");
        let path = scratch.path().join("trajectory.json");
        std::fs::write(&path, trajectory.to_json_bytes().expect("serialize"))
            .expect("write ATIF document");
        let canonical = path.canonicalize().expect("canonical source path");
        let root = canonical.parent().expect("a parent directory").to_owned();
        let read_set = ImportedAgentReadSet {
            root: root.clone(),
            selected_path: canonical.clone(),
            source: ImportedAgentSource::HarborAtif,
            files: vec![ImportedAgentSourceFile {
                path: canonical,
                relative_path: std::path::PathBuf::from("trajectory.json"),
                family: ImportedSessionFamily::Session,
            }],
        };
        let mut sessions = parse_imported_agent_sessions(&read_set, Default::default())
            .expect("writer bytes import");
        assert_eq!(sessions.len(), 1, "one document imports as one session");
        sessions.remove(0)
    }

    /// The binding between the writer grammar and the reader: the
    /// fullest writer document — step timestamps, `metrics.extra` timing and
    /// a tool-call duration included — imports through the public importer,
    /// with one model call per `llm_call_count: 1` step, the provider
    /// tool-call id threaded, and the rebuilt request windows equal to the
    /// recorded sequence.
    #[test]
    fn writer_bytes_import_through_the_reader_grammar() {
        let trajectory = full_trajectory();
        let document: Value =
            serde_json::from_slice(&trajectory.to_json_bytes().expect("serialize"))
                .expect("writer JSON");
        assert_eq!(
            document["extra"]["aiperf_export"]["omitted_timing"],
            omitted_timing()
        );
        assert_eq!(
            document["extra"]["aiperf_export"]["emitted_timing"],
            emitted_timing()
        );
        // A clock-gated document stamps every step (all-or-nothing), and the
        // stamps decode through the reader's admission grammar.
        assert!(
            document["steps"]
                .as_array()
                .expect("steps")
                .iter()
                .all(|step| step["timestamp"]
                    .as_str()
                    .is_some_and(|stamp| { chrono::DateTime::parse_from_rfc3339(stamp).is_ok() })),
            "every step carries an RFC3339 timestamp: {document}"
        );
        let session = import_one(&trajectory);
        assert_eq!(session.calls.len(), 2, "one call per agent call step");
        assert_eq!(session.observed_tool_count, 1);
        assert_eq!(session.completed_tool_count, 1);
        assert!(session.tool_results_complete);
        let window = |call: usize| -> Vec<Value> {
            session
                .request_messages(call)
                .expect("a window per call")
                .iter()
                .map(|message| serde_json::from_slice(&message.wire).expect("history wire parses"))
                .collect()
        };
        assert_eq!(
            window(0),
            vec![
                json!({"role": "system", "content": "Follow the task."}),
                json!({"role": "user", "content": "Read a value."}),
            ]
        );
        assert_eq!(
            window(1),
            vec![
                json!({"role": "system", "content": "Follow the task."}),
                json!({"role": "user", "content": "Read a value."}),
                json!({"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_lookup_1", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"key\":\"answer\"}"}
                }]}),
                json!({"role": "tool", "tool_call_id": "call_lookup_1", "content": "42"}),
            ]
        );
    }

    /// Every timing registry entry is non-empty, uniquely facted within its
    /// registry, and locates its native fields on a known artifact. The
    /// registries' sizes are pinned literally here, in the owning crate.
    #[test]
    fn timing_inventories_are_always_non_empty_unique_and_located() {
        assert_eq!(OMITTED_TIMING.len(), 12, "the current omitted registry");
        assert_eq!(EMITTED_TIMING.len(), 3, "the emitted registry");
        assert_eq!(
            OMITTED_TIMING_PRE_CLOCK_GATE.len(),
            15,
            "the frozen pre-gate registry"
        );
        for (registry, len) in [
            (omitted_timing(), OMITTED_TIMING.len()),
            (emitted_timing(), EMITTED_TIMING.len()),
            (
                omitted_timing_pre_clock_gate(),
                OMITTED_TIMING_PRE_CLOCK_GATE.len(),
            ),
        ] {
            let entries = registry.as_array().expect("timing registry");
            assert!(!entries.is_empty());
            assert_eq!(entries.len(), len);
            let mut facts = std::collections::HashSet::new();
            for entry in entries {
                assert!(facts.insert(entry["fact"].as_str().expect("fact")));
                let locations = entry["native_locations"]
                    .as_array()
                    .expect("native locations");
                assert!(!locations.is_empty());
                for location in locations {
                    let (artifact, fields) = location
                        .as_str()
                        .expect("native location")
                        .split_once(": ")
                        .expect("artifact and field locator");
                    assert!(matches!(
                        artifact,
                        "trajectory.jsonl" | "trial.json" | "records.jsonl"
                    ));
                    assert!(!fields.is_empty());
                }
                assert!(
                    !entry["interpretation"]
                        .as_str()
                        .expect("interpretation")
                        .is_empty()
                );
            }
        }
    }

    /// The truthful split: no fact is emitted while still listed as omitted,
    /// and no fact is unlisted while still unemitted. Fact ids are disjoint across
    /// the two current registries, and every emitted fact's native locations
    /// were covered by the frozen pre-gate inventory (nothing left the native
    /// plane silently).
    #[test]
    fn emitted_and_omitted_registries_partition() {
        let omitted: std::collections::HashSet<_> =
            OMITTED_TIMING.iter().map(|loss| loss.fact).collect();
        let emitted: std::collections::HashSet<_> =
            EMITTED_TIMING.iter().map(|fact| fact.fact).collect();
        assert!(
            omitted.is_disjoint(&emitted),
            "a fact is listed as both omitted and emitted"
        );
        let gate_closed_facts: std::collections::HashSet<_> = OMITTED_TIMING_PRE_CLOCK_GATE
            .iter()
            .map(|loss| loss.fact)
            .collect();
        for fact in &emitted {
            let gate_closed_fact = if *fact == "step_timestamp" {
                // The model-call step timestamp emits the pre-gate
                // `model_call_planned_anchor` fact (plus the root started
                // anchor, which folded into other_trajectory_event_anchors).
                "model_call_planned_anchor"
            } else {
                fact
            };
            assert!(
                gate_closed_facts.contains(gate_closed_fact),
                "emitted fact {fact} was never listed as omitted pre-gate"
            );
        }
    }

    /// Every catalog time-unit metric's native locator appears in exactly one
    /// of the two current registries: the projection never emits a metric it
    /// still lists as omitted, and never drops one it cannot emit.
    #[test]
    fn timing_registries_partition_time_unit_metrics_and_connection_anchors() {
        use aiperf_core::model::metrics::catalog::{CATALOG, MetricType};
        use aiperf_core::model::report::units::Unit;
        let tokenize = |location: &str| -> Vec<String> {
            location
                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map(str::to_owned)
                .collect()
        };
        let omitted_fields: std::collections::HashSet<_> = OMITTED_TIMING
            .iter()
            .flat_map(|loss| loss.native_locations.iter())
            .flat_map(|location| tokenize(location))
            .collect();
        let emitted_fields: std::collections::HashSet<_> = EMITTED_TIMING
            .iter()
            .flat_map(|fact| fact.native_locations.iter())
            .flat_map(|location| tokenize(location))
            .collect();
        // Derive coverage from the owning catalog, so a newly added time-unit
        // metric fails until its native locator is included in exactly one
        // registry. Include per-image and per-video durations even though
        // those modalities are optional.
        //
        // Only `MetricType::Record` metrics are covered: those carry one value
        // per valid record, so they have a native location in a per-record
        // artifact. `Aggregate` (a scalar fold over records) and `Derived` (a
        // scalar computed from other summaries) are never written as an
        // individual record, and every native location a registry may cite is
        // `trajectory.jsonl`, `trial.json` or `records.jsonl` — none of which
        // can carry them. Requiring coverage for them would demand a location
        // the location invariant forbids.
        let timing_metrics: Vec<_> = CATALOG
            .iter()
            .filter(|metric| {
                metric.kind == MetricType::Record
                    && (metric.unit().convert_value(1.0, Unit::Second).is_ok()
                        || matches!(
                            metric.unit(),
                            Unit::MillisecondsPerImage | Unit::MillisecondsPerVideo
                        ))
            })
            .collect();
        assert!(!timing_metrics.is_empty());
        for metric in timing_metrics {
            let tag = metric.tag.as_str();
            assert!(
                omitted_fields.contains(tag) != emitted_fields.contains(tag),
                "catalog timing metric {tag} ({}) must appear in exactly one registry",
                metric.unit()
            );
        }
    }

    /// The pre-clock-persistence byte shape is stable: field order, skipped
    /// absent optionals, the frozen 15-entry inventory, and the trailing
    /// newline are all contractual, so a fixed input pins the exact output
    /// bytes an earlier run directory reproduces today.
    #[test]
    fn pre_clock_gate_writer_bytes_are_byte_stable() {
        let mut arguments = Map::new();
        arguments.insert("text".to_owned(), json!("hello"));
        let trajectory = Trajectory {
            schema_version: ATIF_SCHEMA_VERSION,
            session_id: Some("s".to_owned()),
            trajectory_id: Some("aiperf-0123456789abcdef".to_owned()),
            agent: Agent {
                name: "aiperf".to_owned(),
                version: "1.2.3".to_owned(),
                model_name: Some("m".to_owned()),
                tool_definitions: None,
                extra: None,
            },
            steps: vec![
                Step {
                    step_id: 1,
                    source: StepSource::User,
                    message: "u".to_owned(),
                    llm_call_count: None,
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: None,
                    reasoning_content: None,
                    timestamp: None,
                    extra: None,
                },
                Step {
                    step_id: 2,
                    source: StepSource::Agent,
                    message: "a".to_owned(),
                    llm_call_count: Some(1),
                    model_name: None,
                    tool_calls: Some(vec![ToolCall {
                        tool_call_id: "call_1".to_owned(),
                        function_name: "echo".to_owned(),
                        arguments,
                        extra: None,
                    }]),
                    observation: Some(Observation {
                        results: vec![ObservationResult {
                            source_call_id: Some("call_1".to_owned()),
                            content: Some("o".to_owned()),
                            extra: None,
                        }],
                    }),
                    metrics: None,
                    reasoning_content: None,
                    timestamp: None,
                    extra: None,
                },
            ],
            notes: None,
            final_metrics: None,
            extra: Some(Map::from_iter([(
                "aiperf_export".to_owned(),
                json!({"omitted_timing": omitted_timing_pre_clock_gate()}),
            )])),
        };
        let bytes = trajectory.to_json_bytes().expect("serialize");
        let expected = r#"{
  "schema_version": "ATIF-v1.8",
  "session_id": "s",
  "trajectory_id": "aiperf-0123456789abcdef",
  "agent": {
    "name": "aiperf",
    "version": "1.2.3",
    "model_name": "m"
  },
  "steps": [
    {
      "step_id": 1,
      "source": "user",
      "message": "u"
    },
    {
      "step_id": 2,
      "source": "agent",
      "message": "a",
      "llm_call_count": 1,
      "tool_calls": [
        {
          "tool_call_id": "call_1",
          "function_name": "echo",
          "arguments": {
            "text": "hello"
          }
        }
      ],
      "observation": {
        "results": [
          {
            "source_call_id": "call_1",
            "content": "o"
          }
        ]
      }
    }
  ],
  "extra": {
    "aiperf_export": {
      "omitted_timing": [
        {
          "fact": "model_call_planned_anchor",
          "native_locations": [
            "trajectory.jsonl: at_ns on event.model_call_planned; event.model_call_planned.call and path"
          ],
          "interpretation": "Injected-clock write-ahead intent, not necessarily transport request start."
        },
        {
          "fact": "model_call_first_token_anchor",
          "native_locations": [
            "trajectory.jsonl: at_ns on event.model_call_first_token; event.model_call_first_token.call and path"
          ],
          "interpretation": "Marker recorded at settlement whose at_ns is the client-observed first-token arrival on the run's clock timeline, not a TTFT by itself; records-plane metrics remain authoritative. Absence is not zero TTFT."
        },
        {
          "fact": "model_call_completed_anchor",
          "native_locations": [
            "trajectory.jsonl: at_ns on event.model_call_completed; event.model_call_completed.call and path"
          ],
          "interpretation": "Injected-clock completion anchor; planned-to-completed is not records-plane request latency."
        },
        {
          "fact": "other_trajectory_event_anchors",
          "native_locations": [
            "trajectory.jsonl: at_ns on event.started, event.model_call_failed, event.format_error, event.child_started, event.child_stopped and event.stopped; seq and path"
          ],
          "interpretation": "Includes failed, rejected and delegated-session anchors, even when their calls or sessions are not projected."
        },
        {
          "fact": "tool_call_anchors_and_parallel_attribution",
          "native_locations": [
            "trajectory.jsonl: at_ns on event.tool_call_planned and event.tool_call_completed; their call_id, seq and path",
            "trajectory.jsonl: event.model_call_completed.tool_calls[].call_id"
          ],
          "interpretation": "Per-tool identities correlate plans and completions to model turns; overlapping tool intervals are not sequential wall time."
        },
        {
          "fact": "tool_call_wall_duration",
          "native_locations": [
            "trajectory.jsonl: event.tool_call_completed.duration_ns, event.tool_call_completed.call_id and path"
          ],
          "interpretation": "Each tool's measured wall duration, including parallel calls; their sum may exceed elapsed session wall time."
        },
        {
          "fact": "tool_timeout_duration",
          "native_locations": [
            "trajectory.jsonl: event.tool_call_completed.termination.timed_out.after_ns"
          ],
          "interpretation": "Timeout detail is lost when termination is flattened to timed_out; it is distinct from measured duration_ns."
        },
        {
          "fact": "waited_events",
          "native_locations": [
            "trajectory.jsonl: at_ns, event.waited.kind, event.waited.ns and path"
          ],
          "interpretation": "Harness waits retain their kind and duration; these buckets are subtracted from working time."
        },
        {
          "fact": "session_time_ledger",
          "native_locations": [
            "trajectory.jsonl: event.stopped.ledger.wall_time_ns, queue_ns, provision_ns, backoff_ns and sink_ns; path"
          ],
          "interpretation": "Working time is saturating wall minus the four wait buckets, not a sum of model or tool durations."
        },
        {
          "fact": "authored_timing_limits",
          "native_locations": [
            "trajectory.jsonl: event.started.limits and event.child_started.limits command_timeout_ns, wall_time_ns and working_time_ns"
          ],
          "interpretation": "Authored limits constrain execution; they are not measured elapsed times."
        },
        {
          "fact": "request_record_anchors_and_linkage",
          "native_locations": [
            "records.jsonl: metadata.request_start_monotonic_ns, first_token_monotonic_ns, request_end_monotonic_ns, credit_issued_monotonic_ns and cancellation_time_monotonic_ns",
            "trajectory.jsonl: event.model_call_completed.record_uuid; records.jsonl: metadata.x_request_id"
          ],
          "interpretation": "Transport-plane anchors differ from trajectory intent/settlement; native record_uuid links the completed call to its request row. Listener rows have their own identities."
        },
        {
          "fact": "request_ttft_itl_and_latency",
          "native_locations": [
            "records.jsonl: metrics.time_to_first_token, metrics.inter_token_latency and metrics.request_latency (value and unit)"
          ],
          "interpretation": "Use the records-plane metrics with their units and token-accounting semantics; absent TTFT/ITL remains absent, never fabricated from trajectory anchors."
        },
        {
          "fact": "request_chunk_decode_and_second_token_timing",
          "native_locations": [
            "records.jsonl: metrics.inter_chunk_latency, time_to_second_token, decode_duration, full_decode_duration and full_response_inter_token_latency (value and unit)"
          ],
          "interpretation": "Chunk spacing, second-token timing and decode durations are distinct measurements; full-response variants retain the endpoint's complete output window. Missing measurements remain absent, including ITL below two output tokens."
        },
        {
          "fact": "request_http_timing_breakdown",
          "native_locations": [
            "records.jsonl: metrics.http_req_blocked, http_req_dns_lookup, http_req_connecting, http_req_sending, http_req_waiting, http_req_receiving, http_req_duration, http_req_connection_overhead and http_req_total (value and unit)"
          ],
          "interpretation": "Transport stage measurements are not interchangeable with TTFT or total request latency. Replayed observations do not invent unobserved DNS, connect or pool stages."
        },
        {
          "fact": "other_time_unit_metric_observations",
          "native_locations": [
            "records.jsonl: metrics.time_to_first_output_token, credit_drop_latency, usage_prompt_audio_seconds, total_usage_prompt_audio_seconds, network_adjusted_request_latency, network_adjusted_time_to_first_token, network_adjusted_time_to_first_output_token, network_rtt, stream_setup_latency, stream_prefill_latency, audio_duration, image_latency, video_inference_time, effective_latency, credit_to_start_latency, time_to_last_round_trip, avg_round_trip_time, replay_send_schedule_offset, replay_sched_lag_p50, replay_sched_lag_p90 and replay_sched_lag_p99 (value and unit)"
          ],
          "interpretation": "Endpoint, accounting, scheduling and replay-specific time-unit metrics retain their own units and semantics; this locator inventory never asserts that unsupported or unexercised modalities were measured."
        }
      ]
    }
  }
}
"#;
        assert_eq!(String::from_utf8(bytes).expect("UTF-8"), expected);
    }

    /// The clock-persistence-era byte shape is stable: a stamped document
    /// carrying both timing registries, the `timing` label block, per-call
    /// scalars in `metrics.extra`, and a tool-call duration pins the exact
    /// output bytes (field order, skipped absent optionals, trailing
    /// newline).
    #[test]
    fn writer_bytes_are_byte_stable() {
        let mut arguments = Map::new();
        arguments.insert("text".to_owned(), json!("hello"));
        let mut metrics_extra = Map::new();
        metrics_extra.insert(
            "aiperf_timing".to_owned(),
            json!({
                "source": "records.jsonl",
                "clock": "real",
                "time_to_first_token": { "value": 5.0, "unit": "ms" },
                "request_latency": { "value": 10.0, "unit": "ms" }
            }),
        );
        let mut tool_extra = Map::new();
        tool_extra.insert("aiperf_duration_ms".to_owned(), json!(7.5));
        let trajectory = Trajectory {
            schema_version: ATIF_SCHEMA_VERSION,
            session_id: Some("s".to_owned()),
            trajectory_id: Some("aiperf-0123456789abcdef".to_owned()),
            agent: Agent {
                name: "aiperf".to_owned(),
                version: "1.2.3".to_owned(),
                model_name: Some("m".to_owned()),
                tool_definitions: None,
                extra: None,
            },
            steps: vec![
                Step {
                    step_id: 1,
                    source: StepSource::User,
                    message: "u".to_owned(),
                    llm_call_count: None,
                    model_name: None,
                    tool_calls: None,
                    observation: None,
                    metrics: None,
                    reasoning_content: None,
                    timestamp: Some("2026-10-05T01:02:03.000Z".to_owned()),
                    extra: None,
                },
                Step {
                    step_id: 2,
                    source: StepSource::Agent,
                    message: "a".to_owned(),
                    llm_call_count: Some(1),
                    model_name: None,
                    tool_calls: Some(vec![ToolCall {
                        tool_call_id: "call_1".to_owned(),
                        function_name: "echo".to_owned(),
                        arguments,
                        extra: Some(tool_extra),
                    }]),
                    observation: Some(Observation {
                        results: vec![ObservationResult {
                            source_call_id: Some("call_1".to_owned()),
                            content: Some("o".to_owned()),
                            extra: None,
                        }],
                    }),
                    metrics: Some(Metrics {
                        prompt_tokens: Some(10),
                        completion_tokens: Some(1),
                        cached_tokens: Some(0),
                        extra: Some(metrics_extra),
                    }),
                    reasoning_content: None,
                    timestamp: Some("2026-10-05T01:02:03.250Z".to_owned()),
                    extra: None,
                },
            ],
            notes: None,
            final_metrics: None,
            extra: Some(Map::from_iter([(
                "aiperf_export".to_owned(),
                json!({
                    "omitted_timing": omitted_timing(),
                    "emitted_timing": emitted_timing(),
                    "timing": {
                        "clock_domain": "real",
                        "step_timestamps": "emitted",
                        "anchor_source": "trial.json clock.utc_anchor",
                        "utc_anchor_uncertainty_ns": 500,
                        "step_timestamp_meaning": "model-call turn start (model_call_planned) on the run clock; seed steps anchor the attempt's started record",
                        "inter_step_delta_warning": "inter-step deltas include tool execution and harness waits; they are not model latency",
                        "per_call_timing_authority": "records.jsonl"
                    }
                }),
            )])),
        };
        let bytes = trajectory.to_json_bytes().expect("serialize");
        let expected = include_str!("atif_golden_clock_gate.json");
        assert_eq!(
            String::from_utf8(bytes).expect("UTF-8"),
            expected,
            "regenerate with the failing assertion's actual output and review the diff"
        );
    }

    /// An unstamped step serializes no `timestamp` member (the
    /// skip-if-absent half of the all-or-nothing gate), and a metrics block
    /// without timing extras serializes no `extra` member.
    #[test]
    fn absent_timestamp_and_metrics_extra_serialize_no_members() {
        let step = Step {
            step_id: 1,
            source: StepSource::Agent,
            message: "a".to_owned(),
            llm_call_count: Some(1),
            model_name: None,
            tool_calls: None,
            observation: None,
            metrics: Some(Metrics {
                prompt_tokens: Some(10),
                completion_tokens: Some(1),
                cached_tokens: None,
                extra: None,
            }),
            reasoning_content: None,
            timestamp: None,
            extra: None,
        };
        let value = serde_json::to_value(&step).expect("step serializes");
        assert!(value.get("timestamp").is_none(), "{value}");
        assert!(value["metrics"].get("extra").is_none(), "{value}");
        assert!(value["metrics"].get("cached_tokens").is_none(), "{value}");
    }
}
