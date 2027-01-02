// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic authored agent-loop fixtures, disabled by default.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use async_trait::async_trait;
use bytes::Bytes;

use crate::graph::driver::TraceIdentity;

use crate::graph::tools::agent::{
    AgentInvocationIdentity, AgentInvocationLease, AgentLoopError, AgentResponseHandle,
    AgentResponseSource, AgentResponseStore, AgentTrajectory, AgentTrajectoryResponse,
    AgentTrajectorySink, AgentTurnCoordinator, AgentTurnCoordinatorFactory,
    AgentTurnCoordinatorSpec, InvocationLeaseFactory,
};
use crate::graph::tools::dispatch::{
    AgentObservationFormatter, AgentObservationFormatterFactory, AgentToolCall,
    AgentToolCallDecoder, AgentToolCallDecoderFactory, ToolDispatchContext, ToolDispatchError,
    ToolDispatchRequest, ToolDispatchResult, ToolDispatcher, ToolDispatcherFactory,
    TraceOpenContext,
};

/// Explicit selection of the response bytes used by one turn.
#[derive(Clone, Debug)]
pub enum ResponseSelection {
    /// Bytes selected immediately and interned before trajectory append.
    Inline {
        /// Origin of selected bytes.
        source: AgentResponseSource,
        /// Immutable wire bytes.
        wire: Bytes,
    },
    /// Reuse response bytes selected by an earlier turn.
    Reuse(AgentResponseHandle),
}

/// One deterministic turn decision for the frozen replay seam.
#[derive(Clone, Debug)]
pub struct AgentTurn {
    selection: ResponseSelection,
    is_copied_context: bool,
}

impl AgentTurn {
    /// Construct one selected response and its copied-context marking.
    pub fn new(selection: ResponseSelection, is_copied_context: bool) -> Self {
        Self {
            selection,
            is_copied_context,
        }
    }
}

/// Deterministic coordinator used by authored contract tests.
pub struct StaticAgentTurnCoordinator {
    turns: Vec<AgentTurn>,
}

/// Fixture factory retaining deterministic authored turns for seam tests.
#[derive(Clone, Debug)]
pub struct StaticAgentTurnCoordinatorFactory {
    turns: Vec<AgentTurn>,
}

impl Default for StaticAgentTurnCoordinatorFactory {
    fn default() -> Self {
        Self::new([])
    }
}

impl StaticAgentTurnCoordinatorFactory {
    /// Construct a factory whose each invocation receives an independent turn cursor.
    pub fn new(turns: impl IntoIterator<Item = AgentTurn>) -> Self {
        Self {
            turns: turns.into_iter().collect(),
        }
    }
}

impl AgentTurnCoordinatorFactory for StaticAgentTurnCoordinatorFactory {
    fn create(
        &self,
        _invocation: &AgentInvocationIdentity,
        spec: &AgentTurnCoordinatorSpec,
    ) -> Result<Box<dyn AgentTurnCoordinator>, AgentLoopError> {
        if spec.kind != "recorded_only" || !spec.data.is_empty() {
            return Err(AgentLoopError::new(format!(
                "static coordinator cannot create {:?}",
                spec.kind
            )));
        }
        Ok(Box::new(StaticAgentTurnCoordinator::new(
            self.turns.clone(),
        )))
    }
}

impl StaticAgentTurnCoordinator {
    /// Construct a finite authored turn sequence.
    pub fn new(turns: impl IntoIterator<Item = AgentTurn>) -> Self {
        Self {
            turns: turns.into_iter().collect(),
        }
    }
}

#[async_trait(?Send)]
impl AgentTurnCoordinator for StaticAgentTurnCoordinator {
    async fn run(
        &mut self,
        response_store: &mut dyn AgentResponseStore,
        trajectory: &mut dyn AgentTrajectorySink,
        leases: &dyn InvocationLeaseFactory,
        invocation_lease: &dyn AgentInvocationLease,
        decoder: &dyn AgentToolCallDecoder,
        formatter: &dyn AgentObservationFormatter,
    ) -> Result<AgentTrajectory, AgentLoopError> {
        let _lease = leases.acquire();
        let dispatcher = invocation_lease.dispatcher();
        let mut selected = Vec::<AgentResponseHandle>::with_capacity(self.turns.len());
        for (turn_index, turn) in self.turns.iter().enumerate() {
            let (handle, source, is_reused) = match &turn.selection {
                ResponseSelection::Inline { source, wire } => (
                    response_store.intern(source.clone(), wire.clone())?,
                    source.clone(),
                    false,
                ),
                ResponseSelection::Reuse(handle) => {
                    let original_turn = selected
                        .iter()
                        .position(|selected_handle| selected_handle == handle)
                        .ok_or_else(|| {
                            AgentLoopError::new(format!(
                                "turn {turn_index} reuses a response not selected by this invocation"
                            ))
                        })?;
                    (
                        handle.clone(),
                        AgentResponseSource::Reused { original_turn },
                        true,
                    )
                }
            };
            let wire = response_store.get(&handle)?;
            trajectory.append_response(
                AgentTrajectoryResponse {
                    handle: handle.clone(),
                    source,
                    logical_turn: turn_index,
                    is_copied_context: is_reused || turn.is_copied_context,
                },
                wire.clone(),
            )?;
            selected.push(handle);
            let calls = decoder.decode(&wire)?;
            let mut results = Vec::with_capacity(calls.len());
            for call in &calls {
                let result = dispatcher
                    .dispatch(call.dispatch_request(), &ToolDispatchContext::default())
                    .await?;
                trajectory.append_tool_result(result.clone())?;
                results.push(result);
            }
            let observations = formatter.format(&calls, &results)?;
            trajectory.append_observations(observations.clone())?;
            if turn_index + 1 < self.turns.len() {
                trajectory.append_subsequent_dispatch_prompt(build_subsequent_dispatch_prompt(
                    &wire,
                    &observations,
                )?)?;
            }
        }
        Ok(trajectory.snapshot())
    }
}

fn build_subsequent_dispatch_prompt(
    selected_response: &Bytes,
    observations: &[Bytes],
) -> Result<Bytes, AgentLoopError> {
    let observation_bytes = observations.iter().try_fold(0usize, |total, observation| {
        total
            .checked_add(observation.len())
            .ok_or_else(|| AgentLoopError::new("agent observation prompt length overflow"))
    })?;
    let separators = observations.len();
    let capacity = selected_response
        .len()
        .checked_add(observation_bytes)
        .and_then(|total| total.checked_add(separators))
        .ok_or_else(|| AgentLoopError::new("agent dispatch prompt length overflow"))?;
    let mut prompt = Vec::with_capacity(capacity);
    prompt.extend_from_slice(selected_response);
    for observation in observations {
        prompt.push(b'\n');
        prompt.extend_from_slice(observation);
    }
    Ok(Bytes::from(prompt))
}

/// Deterministic decoder fake that yields authored call batches in turn order.
#[derive(Default)]
pub struct InMemoryAgentToolCallDecoder {
    calls: RefCell<VecDeque<Vec<AgentToolCall>>>,
}

impl InMemoryAgentToolCallDecoder {
    /// Construct a fake that yields one batch for each decoded response.
    pub fn from_call_batches(batches: impl IntoIterator<Item = Vec<AgentToolCall>>) -> Self {
        Self {
            calls: RefCell::new(batches.into_iter().collect()),
        }
    }
}

impl AgentToolCallDecoder for InMemoryAgentToolCallDecoder {
    fn decode(&self, _response_wire: &Bytes) -> Result<Vec<AgentToolCall>, ToolDispatchError> {
        self.calls.borrow_mut().pop_front().ok_or_else(|| {
            ToolDispatchError::new("no deterministic decoded tool-call batch remains")
        })
    }
}

/// Fixture factory for empty deterministic tool-call decoders.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryAgentToolCallDecoderFactory;

impl AgentToolCallDecoderFactory for InMemoryAgentToolCallDecoderFactory {
    fn create(&self, _trace_id: &str) -> Result<Box<dyn AgentToolCallDecoder>, ToolDispatchError> {
        Ok(Box::new(InMemoryAgentToolCallDecoder::default()))
    }
}

/// Deterministic formatter that preserves provider call correlation in its wire.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryAgentObservationFormatter;

impl AgentObservationFormatter for InMemoryAgentObservationFormatter {
    fn format(
        &self,
        calls: &[AgentToolCall],
        results: &[ToolDispatchResult],
    ) -> Result<Vec<Bytes>, ToolDispatchError> {
        if calls.len() != results.len() {
            return Err(ToolDispatchError::new(
                "tool observation count does not match decoded calls",
            ));
        }
        calls
            .iter()
            .zip(results)
            .map(|(call, result)| {
                if call.call_id != result.call_id {
                    return Err(ToolDispatchError::new(format!(
                        "tool result call {:?} does not match decoded call {:?}",
                        result.call_id, call.call_id
                    )));
                }
                let mut observation =
                    Vec::with_capacity(call.call_id.len() + result.output.len() + 1);
                observation.extend_from_slice(call.call_id.as_bytes());
                observation.push(b':');
                observation.extend_from_slice(&result.output);
                Ok(Bytes::from(observation))
            })
            .collect()
    }
}

/// Fixture factory for deterministic observation formatters.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryAgentObservationFormatterFactory;

impl AgentObservationFormatterFactory for InMemoryAgentObservationFormatterFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Box<dyn AgentObservationFormatter>, ToolDispatchError> {
        Ok(Box::new(InMemoryAgentObservationFormatter))
    }
}

/// Deterministic worker-local dispatcher used by driver tests.
#[derive(Default)]
pub struct InMemoryToolDispatcher {
    results: RefCell<VecDeque<ToolDispatchResult>>,
}

impl InMemoryToolDispatcher {
    /// Construct a fake that yields results in authored command order.
    pub fn from_results(results: impl IntoIterator<Item = ToolDispatchResult>) -> Self {
        Self {
            results: RefCell::new(results.into_iter().collect()),
        }
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for InMemoryToolDispatcher {
    async fn open_trace(&self, _context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError> {
        Ok(())
    }

    async fn dispatch(
        &self,
        request: ToolDispatchRequest,
        _context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError> {
        let result = self.results.borrow_mut().pop_front().ok_or_else(|| {
            ToolDispatchError::new(format!(
                "no deterministic tool result remains for call {:?}",
                request.call_id
            ))
        })?;
        if result.call_id != request.call_id {
            return Err(ToolDispatchError::new(format!(
                "deterministic tool result call {:?} does not match request {:?}",
                result.call_id, request.call_id
            )));
        }
        Ok(result)
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
        Ok(())
    }
}

/// Fixture factory for empty deterministic dispatchers.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryToolDispatcherFactory;

impl ToolDispatcherFactory for InMemoryToolDispatcherFactory {
    fn create(&self, _trace_id: &str) -> Result<Rc<dyn ToolDispatcher>, ToolDispatchError> {
        Ok(Rc::new(InMemoryToolDispatcher::default()))
    }
}
