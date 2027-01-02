// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic agent-turn coordination over the worker-local seams.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::{self, Display};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph::tools::{AgentObservationFormatter, AgentToolCallDecoder, ToolDispatchError};
use aiperf_core::model::exchange::endpoint::Handle;

use super::{
    AgentInvocationIdentity, AgentInvocationLease, AgentResponseStore, AgentResponseStoreError,
    AgentTrajectory, AgentTrajectoryError, AgentTrajectorySink, InvocationLeaseFactory,
};

/// One bounded live action selected by an agent turn coordinator.
#[derive(Clone, Debug)]
pub enum LiveAgentTurnDirective {
    /// Dispatch a declared model binding through Rust-owned model authority.
    DispatchModel {
        /// Validated model binding identifier.
        binding: String,
        /// Opaque prompt segment handle.
        prompt: Handle,
    },
    /// Invoke one declared supervised tool adapter.
    InvokeTool {
        /// Validated adapter identifier.
        adapter: String,
        /// Opaque tool-input segment handle.
        input: Handle,
    },
    /// Advance one declared supervised environment adapter.
    StepEnvironment {
        /// Validated adapter identifier.
        adapter: String,
        /// Opaque action segment handle.
        action: Handle,
    },
    /// Select one already validated conditional edge.
    SelectBranch {
        /// Validated graph edge identifier.
        edge: String,
    },
    /// Complete the live turn progression with declared output handles.
    Complete {
        /// Opaque output segment handles.
        outputs: Vec<Handle>,
    },
}

/// Driver-loop failure with explicit source boundary context.
#[derive(Debug)]
pub struct AgentLoopError(String);

impl AgentLoopError {
    /// Build an explicit agent-loop boundary failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for AgentLoopError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for AgentLoopError {}

impl From<AgentResponseStoreError> for AgentLoopError {
    fn from(error: AgentResponseStoreError) -> Self {
        Self(error.to_string())
    }
}

impl From<AgentTrajectoryError> for AgentLoopError {
    fn from(error: AgentTrajectoryError) -> Self {
        Self(error.to_string())
    }
}

impl From<ToolDispatchError> for AgentLoopError {
    fn from(error: ToolDispatchError) -> Self {
        Self(error.to_string())
    }
}

/// Coordinates predetermined response selections and sequential tool calls.
#[async_trait(?Send)]
pub trait AgentTurnCoordinator {
    /// Select one live agent action after observing prior bounded results.
    ///
    /// Existing recorded coordinators remain single-plan implementations and
    /// return this typed refusal until a live coordinator is explicitly selected.
    async fn next_live_turn(&mut self) -> Result<LiveAgentTurnDirective, AgentLoopError> {
        Err(AgentLoopError::new(
            "agent turn coordinator does not support live progression",
        ))
    }

    /// Execute the trace-local agent turns through injected worker-local seams.
    async fn run(
        &mut self,
        response_store: &mut dyn AgentResponseStore,
        trajectory: &mut dyn AgentTrajectorySink,
        leases: &dyn InvocationLeaseFactory,
        invocation_lease: &dyn AgentInvocationLease,
        decoder: &dyn AgentToolCallDecoder,
        formatter: &dyn AgentObservationFormatter,
    ) -> Result<AgentTrajectory, AgentLoopError>;
}

/// Strict serializable selector for one registered turn coordinator.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AgentTurnCoordinatorSpec {
    /// Registered coordinator identifier.
    pub kind: String,
    /// Coordinator-specific, prevalidated data.
    #[serde(default)]
    pub data: BTreeMap<String, Value>,
}

/// Frozen factory creating one coordinator for every root or child invocation.
pub trait AgentTurnCoordinatorFactory: Send + Sync {
    /// Create one fresh, non-shared coordinator.
    fn create(
        &self,
        invocation: &AgentInvocationIdentity,
        spec: &AgentTurnCoordinatorSpec,
    ) -> Result<Box<dyn AgentTurnCoordinator>, AgentLoopError>;
}

/// Factory for the stock recorded path, which never selects an agent response.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordedOnlyAgentTurnCoordinatorFactory;

impl AgentTurnCoordinatorFactory for RecordedOnlyAgentTurnCoordinatorFactory {
    fn create(
        &self,
        _invocation: &AgentInvocationIdentity,
        spec: &AgentTurnCoordinatorSpec,
    ) -> Result<Box<dyn AgentTurnCoordinator>, AgentLoopError> {
        if spec.kind != "recorded_only" || !spec.data.is_empty() {
            return Err(AgentLoopError::new(format!(
                "recorded-only coordinator cannot create {:?}",
                spec.kind
            )));
        }
        Ok(Box::new(RecordedOnlyAgentTurnCoordinator))
    }
}

struct RecordedOnlyAgentTurnCoordinator;

#[async_trait(?Send)]
impl AgentTurnCoordinator for RecordedOnlyAgentTurnCoordinator {
    async fn run(
        &mut self,
        _response_store: &mut dyn AgentResponseStore,
        trajectory: &mut dyn AgentTrajectorySink,
        leases: &dyn InvocationLeaseFactory,
        _invocation_lease: &dyn AgentInvocationLease,
        _decoder: &dyn AgentToolCallDecoder,
        _formatter: &dyn AgentObservationFormatter,
    ) -> Result<AgentTrajectory, AgentLoopError> {
        let _lease = leases.acquire();
        Ok(trajectory.snapshot())
    }
}
