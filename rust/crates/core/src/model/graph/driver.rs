// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Serializable trace-program driver specifications and trusted lowering facts.
//!
//! These DTOs travel with a complete graph program at placement boundaries. They
//! deliberately describe a driver or environment recipe without carrying an
//! opened process, host path, or trait object.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Stable replay task identity shared by input discovery and graph programs.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(deny_unknown_fields)]
pub struct ReplayTaskIdentity {
    /// Supported source adapter.
    pub adapter: String,
    /// Task-family identifier.
    pub family: String,
    /// Upstream task identifier.
    pub task_id: String,
    /// Optional descriptive workload role.
    #[serde(default)]
    pub primary_role: Option<String>,
}

/// One validated environment recipe selected before placement preflight.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceEnvironmentSpec {
    /// Registered environment-recipe identifier.
    pub kind: String,
    /// Recipe-specific, transportable configuration validated by that recipe.
    #[serde(default)]
    pub data: BTreeMap<String, Value>,
}

/// Source facts retained for recorded replay without credentials.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplayTraceMetadata {
    /// Zero-based ordinal of this task in its source manifest.
    pub manifest_ordinal: usize,
    /// Stable identity of the replay task.
    pub identity: ReplayTaskIdentity,
    /// BLAKE3 digest of the decompressed source recording.
    pub source_digest: String,
    /// Optional digest of normalization targets derived from the source.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization_target_digest: Option<String>,
    /// Per-call target output lengths in source order.
    #[serde(default)]
    pub target_output_tokens: Vec<u64>,
    /// Expected model-call count from the source recording.
    pub expected_llm_node_count: u64,
    /// Expected completed tool-command count from the source recording.
    pub expected_tool_node_count: u64,
    /// Resolved request-profile identity used to lower recorded calls.
    pub request_profile_identity: String,
    /// Stable comparability labels retained in result provenance.
    #[serde(default)]
    pub comparability_annotations: BTreeMap<String, Value>,
}

/// Serializable selector for one registered trace-program driver.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TraceDriverSpec {
    /// Registered driver identifier.
    pub kind: String,
    /// Driver-specific, validated configuration.
    #[serde(default)]
    pub data: BTreeMap<String, Value>,
    /// Authored continuation mode, validated before any environment is provisioned.
    #[serde(default)]
    pub continuation: AgentContinuationSpec,
    /// Whether this trace asks the driver to delegate an invocation.
    #[serde(default)]
    pub delegation: TraceDelegationSpec,
    /// Lowering-only source identity that cannot be supplied through the wire DTO.
    #[serde(skip)]
    provenance: Option<TraceDriverProvenance>,
    /// Execution-only request allowance for a static warmup trace.
    #[serde(skip)]
    request_limit: Option<u64>,
    /// Execution-only closed-loop stream start facts for a source-paced root.
    #[serde(skip)]
    stream_start: Option<StreamStart>,
    /// Execution-only phase role for a source that plans a separate warmup
    /// tree set. Trusted lowering attaches it (never the wire DTO); a phase
    /// selects the programs whose role matches its own.
    #[serde(skip)]
    warmup: bool,
}

/// When a source-paced closed-loop stream may start one root trace.
///
/// Trusted lowering attaches it (never the wire DTO). Tree `tree_index` runs on
/// stream slot `tree_index mod concurrent_streams`; the first tree of slot `s`
/// starts `s × startup_interval_ms` after the source starts, and each later
/// tree starts `restart_delay_ms` after its slot predecessor's `anchor_node_id`
/// finishes. No tree starts at or after `start_deadline_ms`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamStart {
    /// Zero-based position of this tree in the source's plan order.
    pub tree_index: u64,
    /// The profile's concurrent stream count; a phase may override it.
    pub concurrent_streams: u64,
    /// Ramp-up spacing between the first trees of consecutive streams.
    pub startup_interval_ms: u64,
    /// This tree's own restart-delay draw, applied after its predecessor's anchor.
    pub restart_delay_ms: u64,
    /// No tree starts at or after this offset from the source start.
    pub start_deadline_ms: Option<u64>,
    /// Graph node whose terminal releases this tree's slot successor.
    pub anchor_node_id: String,
}

impl MemoryFootprintSource for TraceDriverSpec {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.string("graph.driver.kind", &self.kind);
        crate::model::graph::memory::json_map("graph.driver.data", &self.data, tracker);
        match &self.continuation {
            AgentContinuationSpec::Fresh => {}
            AgentContinuationSpec::Load { trajectory } => {
                tracker.string("graph.driver.trajectory", trajectory)
            }
            AgentContinuationSpec::Resume { checkpoint } => {
                tracker.string("graph.driver.checkpoint", checkpoint)
            }
        }
        if let Some(provenance) = &self.provenance {
            tracker.string(
                "graph.driver.provenance.source_digest",
                &provenance.source_digest,
            );
            tracker.string(
                "graph.driver.provenance.projection_digest",
                &provenance.static_projection_digest,
            );
            tracker.string(
                "graph.driver.provenance.control_digest",
                &provenance.control_digest,
            );
            if tracker.enter_shared(&provenance.source_snapshot) {
                tracker.shared_bytes(
                    "graph.driver.provenance.source_snapshot",
                    &provenance.source_snapshot,
                );
            }
        }
    }
}

impl TraceDriverSpec {
    /// Build one driver specification from validated lowering output.
    pub fn with_data(kind: String, data: BTreeMap<String, Value>) -> Self {
        Self {
            kind,
            data,
            continuation: AgentContinuationSpec::Fresh,
            delegation: TraceDelegationSpec::None,
            provenance: None,
            request_limit: None,
            stream_start: None,
            warmup: false,
        }
    }

    /// Build the built-in static graph driver specification.
    pub fn static_graph() -> Self {
        Self::with_data("static_graph".into(), BTreeMap::new())
    }

    /// Mark this program as belonging to a source's warmup tree set.
    ///
    /// Used by sources that plan a distinct warmup tree set (the
    /// `generated_agent` source): a warmup phase selects the marked programs,
    /// a profiling phase selects the rest.
    #[must_use]
    pub fn with_warmup_phase(mut self) -> Self {
        self.warmup = true;
        self
    }

    /// Whether this program belongs to a source's warmup tree set.
    #[must_use]
    pub fn is_warmup_phase(&self) -> bool {
        self.warmup
    }

    /// Bound static warmup dispatch without modifying the retained graph frontier.
    pub fn with_request_limit(mut self, limit: u64) -> Self {
        self.request_limit = Some(limit);
        self
    }

    /// Execution-only static warmup request allowance.
    pub fn request_limit(&self) -> Option<u64> {
        self.request_limit
    }

    /// Attach the closed-loop stream facts a source-paced root starts by.
    pub fn with_stream_start(mut self, start: StreamStart) -> Self {
        self.stream_start = Some(start);
        self
    }

    /// Execution-only closed-loop stream facts, when trusted lowering set them.
    pub fn stream_start(&self) -> Option<&StreamStart> {
        self.stream_start.as_ref()
    }

    /// Build the stock strict recorded-replay driver specification.
    pub fn recorded_replay() -> Self {
        Self::with_data("recorded_replay".into(), BTreeMap::new())
    }

    /// Attach the retained source and static projection that authorized this lowered program.
    pub fn with_source_provenance(
        mut self,
        source_digest: String,
        source_snapshot: &[u8],
        static_projection_digest: String,
        control_digest: String,
    ) -> Self {
        self.provenance = Some(TraceDriverProvenance {
            source_digest,
            source_snapshot: Arc::from(source_snapshot),
            static_projection_digest,
            control_digest,
        });
        self
    }

    /// Borrows the non-wire source provenance attached by trusted lowering.
    pub fn source_provenance(&self) -> Option<&TraceDriverProvenance> {
        self.provenance.as_ref()
    }

    /// Replace the authored continuation choice.
    pub fn with_continuation(mut self, continuation: AgentContinuationSpec) -> Self {
        self.continuation = continuation;
        self
    }

    /// Request delegated invocation support from this driver.
    pub fn with_delegation(mut self) -> Self {
        self.delegation = TraceDelegationSpec::Requested;
        self
    }

    /// Whether this is the built-in static graph driver with no extra settings.
    pub fn is_static_graph(&self) -> bool {
        self.kind == "static_graph"
            && self.data.is_empty()
            && self.continuation == AgentContinuationSpec::Fresh
            && self.delegation == TraceDelegationSpec::None
            && self.provenance.is_none()
    }
}

/// Immutable NativeGraph lowering identity attached only by trusted lowering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceDriverProvenance {
    source_digest: String,
    source_snapshot: Arc<[u8]>,
    static_projection_digest: String,
    control_digest: String,
}

impl TraceDriverProvenance {
    /// Borrows the immutable imported task snapshot digest retained at lowering.
    pub fn source_digest(&self) -> &str {
        &self.source_digest
    }

    /// Borrows the immutable imported task snapshot retained at lowering.
    ///
    /// This is intentionally available only through the data-only graph owner
    /// so a prepared-input snapshot can preserve trusted source material across
    /// a later process without serializing an execution environment.
    pub fn source_snapshot(&self) -> &[u8] {
        &self.source_snapshot
    }

    /// Borrows the digest of the source-derived static projection.
    pub fn static_projection_digest(&self) -> &str {
        &self.static_projection_digest
    }

    /// Confirms that a serializable control contract names this exact source snapshot.
    pub fn matches_source_digest(&self, source_digest: &str) -> bool {
        !self.source_snapshot.is_empty() && self.source_digest == source_digest
    }

    /// Confirms that a public control contract retains the lowered static projection.
    pub fn matches_static_projection_digest(&self, digest: &str) -> bool {
        !self.source_snapshot.is_empty() && self.static_projection_digest == digest
    }

    /// Confirms that a public control contract has not been substituted after lowering.
    pub fn matches_control_digest(&self, digest: &str) -> bool {
        !self.source_snapshot.is_empty() && self.control_digest == digest
    }

    /// Borrows the trusted lowering digest that binds dynamic-control receipts.
    pub fn control_digest(&self) -> &str {
        &self.control_digest
    }
}

/// Continuation input selected by an agent-oriented trace driver.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AgentContinuationSpec {
    /// Start a new invocation with no prior agent-owned state.
    #[default]
    Fresh,
    /// Normalize and load an authored trajectory artifact.
    Load {
        /// Artifact reference resolved by a registered trajectory codec.
        trajectory: String,
    },
    /// Resume from a driver-owned checkpoint artifact.
    Resume {
        /// Checkpoint reference resolved by the selected driver.
        checkpoint: String,
    },
}

/// Delegation request retained in a strict trace-driver specification.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TraceDelegationSpec {
    /// The trace has no descendant invocation.
    #[default]
    None,
    /// The trace requires a driver capable of delegated invocation.
    Requested,
}
