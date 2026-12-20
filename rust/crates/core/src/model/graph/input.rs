// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Data-only inputs and immutable outputs shared by graph compilers.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::segment_store::segment::SegmentStore;

use crate::model::graph::model::{GraphRecord, GraphTraceProgram};
use crate::model::graph::validate::first_refused_issue;

/// Static facts produced beside the executable trace plans.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct GraphInputMetadata {
    /// Stable authored format name.
    pub format: String,
    /// Retained root trace count.
    pub root_count: usize,
    /// Total LLM nodes across root-expanded plans.
    pub node_count: usize,
    /// Deterministic non-fatal facts produced while lowering this input.
    pub warning_facts: Vec<GraphInputWarning>,
}

/// One structured non-fatal fact emitted by a graph-input adapter boundary.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize, serde::Serialize)]
pub struct GraphInputWarning {
    /// Stable machine-readable warning code.
    pub code: String,
    /// Deterministic named warning context.
    pub context: BTreeMap<String, String>,
}

impl GraphInputWarning {
    /// Construct one warning fact from a stable code and named context.
    pub fn new(code: impl Into<String>, context: BTreeMap<String, String>) -> Self {
        Self {
            code: code.into(),
            context,
        }
    }
}

/// One per-window concurrent-dispatch snapshot produced by incremental
/// graph lowering. Workers read from the immutable segment-store snapshot
/// while the ingestion thread continues to the next window.
pub struct ConcurrentWindow {
    /// Zero-based position in ingestion order.
    pub window_index: usize,
    /// Immutable arena snapshot visible to this window.
    pub segments: Arc<dyn SegmentStore>,
    /// Graph fragment compiled for this window.
    pub partial_graph: GraphRecord,
}

impl std::fmt::Debug for ConcurrentWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConcurrentWindow")
            .field("window_index", &self.window_index)
            .field("segments", &"Arc<dyn SegmentStore>")
            .field("partial_graph", &self.partial_graph)
            .finish()
    }
}

/// Canonical result of one direct graph-input pass.
pub struct GraphInputBundle {
    /// Complete, owned root-trace commands in authored order.
    pub programs: Vec<GraphTraceProgram>,
    /// Immutable content-addressed segment arena referenced by plan handles.
    pub segments: Arc<dyn SegmentStore>,
    /// Static load facts for reporting and validation.
    pub metadata: GraphInputMetadata,
    /// Per-window snapshots from concurrent lowering, in ingestion order.
    /// `None` when lowering used single-pass; `Some(empty)` when no windows
    /// were produced (zero requests). Window 0 can be dispatched while
    /// window 1's ingestion is still running — the caller drains this vec
    /// in order.
    pub concurrent_windows: Option<Vec<ConcurrentWindow>>,
}

/// LLM-node metadata key carrying one request-only replay call's static
/// artifact facts (call index, recorded trace, cap, history, recorded reply
/// and source provenance).
///
/// Its presence marks a bundle as a Hermès/EXO request-only replay: the
/// runtime reports the run as `request_replay`, the sink retains each call's
/// complete live reply, and every record is joined with these facts into the
/// `request-replay/*.jsonl` artifacts.
pub const REQUEST_REPLAY_NODE_METADATA: &str = "request_replay";

/// LLM-node metadata key naming why a request-only replay call is reported in
/// the warmup metric phase instead of profiling (`ramp` or `boundary`).
pub const REQUEST_REPLAY_EXCLUSION_METADATA: &str = "request_replay_exclusion";

/// LLM-node metadata flag: the node's `input_tokens` counts its static
/// prompt (authored history and tools) but not the live replies its program
/// splices. The executing runtime adds each spliced reply's captured token
/// count at dispatch, as the linear engine adds captured reply counts to a
/// `deltas_without_responses` continuation.
pub const INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA: &str = "input_tokens_exclude_live_replies";

/// LLM-node metadata flag: the turn's recorded-response context forbids
/// automatic Responses continuation, even when a FORK parent has a live chain
/// head or the server returns a stored response id. Explicitly authored
/// `previous_response_id` fields are outside this policy.
pub const RESPONSE_CHAINING_DISABLED_METADATA: &str = "response_chaining_disabled";

/// LLM-node metadata flag: every live reply the node's prompt splices must
/// have been captured, or the node fails instead of dispatching a shortened
/// history (`message_array_without_responses`, whose linear engine refuses a
/// missing reply after a snapshot turn).
pub const LIVE_REPLIES_REQUIRED_METADATA: &str = "live_replies_required";

/// LLM-node metadata key carrying the authored `dag_jsonl` turn `timestamp`
/// (milliseconds on the dataset's timeline). A profiling `fixed_schedule`
/// phase stamps it into [`ARRIVAL_OFFSET_US_METADATA`] floors (relative to
/// schedule zero) on a copy of the input; other graph phases ignore it. The
/// loop scenario (AgentPerf v2) places lanes and stamps slices by it.
pub const TURN_TIMESTAMP_METADATA: &str = "turn_timestamp_ms";

/// LLM-node metadata key carrying a node's recorded start in microseconds,
/// relative to its recorded origin. For `weka_trace`/`tracelab` (and replay
/// snapshots) the origin is the trace's own first dispatch; for a timestamped
/// `dag_jsonl` fixed schedule it is the phase's schedule zero, and the
/// workload projects it onto the phase clock as
/// [`RECORDED_START_WALL_US_METADATA`].
pub const ARRIVAL_OFFSET_US_METADATA: &str = "arrival_offset_us";

/// LLM-node metadata key carrying a recorded start already projected onto the
/// executing phase's wall-clock origin. The workload stamps this before arrival
/// or session-admission waits so queued traces retain the phase timeline rather
/// than re-anchoring when their executor is constructed. Only a phase whose
/// recorded starts are phase-relative (a timestamped `dag_jsonl` fixed
/// schedule) carries it.
pub const RECORDED_START_WALL_US_METADATA: &str = "recorded_start_wall_us";

/// LLM-node metadata key marking a loop-scenario priming request: it is sent
/// with a one-token output cap, reported in the warmup metric phase and
/// accepts a contentless reply as a completed answer.
pub const LOOP_PRIMER_METADATA: &str = "loop_primer";

/// LLM-node metadata key holding the loop lane whose measured slice holds this
/// request (record `slice_lane`).
pub const LOOP_SLICE_LANE_METADATA: &str = "loop_slice_lane";

/// LLM-node metadata key marking a loop-scenario request sent for load
/// outside every measured slice (record `outside_slice: true`).
pub const LOOP_OUTSIDE_SLICE_METADATA: &str = "loop_outside_slice";

/// LLM-node metadata key pinning the identity a node sends as its
/// `X-Correlation-ID` and reports as its record correlation id, independent of
/// the trace instance it runs as (a request-only replay call keeps
/// `request-replay:{trace}:{call}`).
pub const RECORD_CORRELATION_ID_METADATA: &str = "correlation_id";

impl GraphInputBundle {
    /// Whether this bundle is a Hermès/EXO request-only replay.
    #[must_use]
    pub fn is_request_replay(&self) -> bool {
        self.programs.iter().any(|program| {
            program
                .profiling
                .graph
                .nodes
                .values()
                .any(|node| match node {
                    crate::model::graph::model::ExecutableGraphNode::Llm(llm) => {
                        llm.metadata.contains_key(REQUEST_REPLAY_NODE_METADATA)
                    }
                    _ => false,
                })
        })
    }
}

/// Whether a graph-input adapter has already established the execution refusal
/// set for the bundle it produced.
///
/// The execution boundary refuses a lowered bundle on a `graph-cycle`,
/// `non-finite-timing`, or `out-of-range-timing` finding
/// ([`validate_lowered_bundle`]). An adapter that lowers through a pass which
/// already refuses every one of those codes — or a strict superset of them —
/// over every plan it emits can declare that set empty here, and the boundary
/// then skips a second pass over an identical decision.
///
/// The declaration is deliberately narrow: it says only that the refusal set is
/// empty, never that the graph is valid, so it cannot suppress any other
/// finding. `Unchecked` is the default, so an adapter that does not compute the
/// set — and any adapter that forgets this field — is still validated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphRefusalSet {
    /// The adapter did not compute the execution refusal set. The execution
    /// boundary must run [`validate_lowered_bundle`].
    #[default]
    Unchecked,
    /// The adapter computed the execution refusal set over every profiling and
    /// warmup plan it emitted, and it is empty.
    Empty,
}

/// Refuse lowered plans with cycles or unsafe timing before execution.
pub fn validate_lowered_bundle(bundle: GraphInputBundle) -> Result<GraphInputBundle, String> {
    validate_bundle_with_issues(
        bundle,
        &["graph-cycle", "non-finite-timing", "out-of-range-timing"],
    )
}

/// Refuse timing values that cannot safely cross an inspection serialization boundary.
///
/// Cycles intentionally remain inspectable so the local graph commands can report
/// their detailed structural finding.
pub fn validate_inspection_bundle(bundle: GraphInputBundle) -> Result<GraphInputBundle, String> {
    validate_bundle_with_issues(bundle, &["non-finite-timing", "out-of-range-timing"])
}

fn validate_bundle_with_issues(
    bundle: GraphInputBundle,
    refused_codes: &[&str],
) -> Result<GraphInputBundle, String> {
    for program in &bundle.programs {
        for plan in std::iter::once(&program.profiling).chain(program.warmup.as_ref()) {
            // Only the facets that can produce a refused code are walked. The
            // boundary keeps three codes and the inspection boundary two, so
            // building every finding here and discarding most of them cost a
            // full structural and program walk per plan for nothing.
            if let Some(issue) = first_refused_issue(&plan.graph, refused_codes) {
                return Err(issue.message);
            }
        }
    }
    Ok(bundle)
}
