// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Serializable trace-program driver specifications and placement contracts.
//!
//! These DTOs travel with a complete graph program at placement boundaries. They
//! deliberately describe a driver or environment recipe without carrying an
//! opened process, host path, or trait object.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display};
use std::rc::Rc;

use serde_json::Value;

use crate::graph::sink::GraphReplyStatus;
use crate::graph::supplement::TraceTerminalSupplement;
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::driver::{
    AgentContinuationSpec, TraceDelegationSpec, TraceDriverSpec,
};
use aiperf_core::model::graph::model::GraphTracePlan;
use aiperf_core::segment_store::segment::SegmentStore;

/// Stable identity of the worker which owns all trace-local agent state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerIdentity {
    /// Zero-based worker ordinal.
    pub worker_id: usize,
}

/// Stable identity of one trace invocation within a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceIdentity {
    /// Run-wide correlation identity.
    pub run_id: String,
    /// Trace-local document identity.
    pub trajectory_id: String,
    /// Graph trace identity.
    pub trace_id: String,
}

/// Opaque cleanup and correlation identity for one concrete trace invocation.
///
/// This is deliberately distinct from the replay run identity. Recorded replay
/// derives its cleanup scope from the controller-owned replay run, while a live
/// NativeGraph trial mints its own scope before any workspace is provisioned.
/// The identity contains no task source or workspace path; those remain bound by
/// the driver's immutable provenance contract.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceAgentInvocationContext {
    run_id: String,
    trajectory_id: String,
    cleanup_label: String,
}

impl TraceAgentInvocationContext {
    /// Derive a replay invocation from its owner-provided cleanup label.
    #[must_use]
    pub fn from_replay_label(replay_label: &str, trace: &TraceIdentity, _attempt: u64) -> Self {
        Self {
            run_id: trace.run_id.clone(),
            trajectory_id: trace.trajectory_id.clone(),
            cleanup_label: replay_label.to_owned(),
        }
    }

    /// Return the run-wide correlation identity selected by placement.
    #[must_use]
    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Return the trajectory identity selected by placement.
    #[must_use]
    pub fn trajectory_id(&self) -> &str {
        &self.trajectory_id
    }

    /// Return the nonempty scope used solely for task-owned resource cleanup.
    #[must_use]
    pub fn cleanup_label(&self) -> &str {
        &self.cleanup_label
    }
}

/// Borrowed execution resources owned by normal placement composition.
pub struct TraceExecutionContext<'a> {
    /// The worker's execution clock.
    pub clock: &'a Rc<dyn Clock>,
    /// Frozen graph segments, including staged workspace content.
    pub segments: &'a dyn SegmentStore,
    /// Per-trial cleanup and correlation identity.
    pub invocation: &'a TraceAgentInvocationContext,
}

/// Borrowed driver inputs owned by normal placement composition.
pub struct TraceDriverContext<'a> {
    /// Trace identity allocated by the placement owner.
    pub trace: &'a TraceIdentity,
    /// Product execution resources. Metadata-only callers may omit them.
    pub execution: Option<TraceExecutionContext<'a>>,
}

impl<'a> TraceDriverContext<'a> {
    /// Construct a metadata-only context for drivers which do not open tools.
    pub fn metadata_only(trace: &'a TraceIdentity) -> Self {
        Self {
            trace,
            execution: None,
        }
    }

    /// Construct a context backed by worker-owned execution resources.
    pub fn for_execution(
        trace: &'a TraceIdentity,
        clock: &'a Rc<dyn Clock>,
        segments: &'a dyn SegmentStore,
        invocation: &'a TraceAgentInvocationContext,
    ) -> Self {
        Self {
            trace,
            execution: Some(TraceExecutionContext {
                clock,
                segments,
                invocation,
            }),
        }
    }
}

/// Failure at the trace-driver composition boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceDriverError {
    message: String,
    tool_environment: bool,
}

impl TraceDriverError {
    /// Build an explicit driver-boundary failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            tool_environment: false,
        }
    }

    /// Build a tool-environment failure (container start or workspace
    /// provisioning): scoped to its own trial, never a run-fatal
    /// integrity failure.
    pub fn tool_environment(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            tool_environment: true,
        }
    }

    /// Whether this failure came from the tool environment layer.
    pub fn is_tool_environment(&self) -> bool {
        self.tool_environment
    }
}

impl Display for TraceDriverError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for TraceDriverError {}

/// Declared abilities of a selected trace-program driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceDriverCapabilities {
    /// The driver may choose subsequent turns from live responses.
    pub has_live_turns: bool,
    /// The driver accepts a normalized authored trajectory.
    pub has_load: bool,
    /// The driver accepts a driver checkpoint.
    pub has_resume: bool,
    /// The driver supports explicit response reuse or branching.
    pub has_response_reuse: bool,
    /// The driver supports branch selection.
    pub has_branching: bool,
    /// The driver supports delegated child invocations.
    pub has_delegation: bool,
}

impl TraceDriverCapabilities {
    /// Refuse an authored mode the selected driver cannot honor.
    pub fn validate(
        self,
        spec: &TraceDriverSpec,
        driver_kind: &str,
    ) -> Result<(), TraceDriverError> {
        match &spec.continuation {
            AgentContinuationSpec::Fresh => {}
            AgentContinuationSpec::Load { .. } if self.has_load => {}
            AgentContinuationSpec::Load { .. } => {
                return Err(TraceDriverError::new(format!(
                    "trace driver {driver_kind:?} does not support loading an agent trajectory"
                )));
            }
            AgentContinuationSpec::Resume { .. } if self.has_resume => {}
            AgentContinuationSpec::Resume { .. } => {
                return Err(TraceDriverError::new(format!(
                    "trace driver {driver_kind:?} does not support resuming an agent checkpoint"
                )));
            }
        }
        if spec.delegation == TraceDelegationSpec::Requested && !self.has_delegation {
            return Err(TraceDriverError::new(format!(
                "trace driver {driver_kind:?} does not support delegated invocations"
            )));
        }
        Ok(())
    }
}

/// One driver-selected action in a bounded live graph progression.
#[derive(Clone, Debug)]
pub enum TraceStageDirective {
    /// Execute one complete stage through the existing graph executor.
    Execute(GraphTracePlan),
    /// Finish the driver after all bounded stages have been observed.
    Complete(TraceTerminalSupplement),
}

/// Immutable terminal facts returned to a driver after one executed stage.
#[derive(Clone, Debug)]
pub struct TraceStageResult {
    /// Driver-visible identity assigned to the executed stage.
    pub plan_identity: String,
    /// Terminal classification from the shared graph executor.
    pub terminal_status: GraphReplyStatus,
    /// Serialized channel snapshot after all reducers completed.
    pub channels: BTreeMap<String, Value>,
    /// Opaque segment handles keyed by their declared channel identifier.
    pub output_handles: BTreeMap<String, Handle>,
}
