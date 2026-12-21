// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local tool-dispatch boundary for recorded and live traces.

use std::error::Error;
use std::fmt::{self, Display};
use std::rc::Rc;

use async_trait::async_trait;
use bytes::Bytes;

use crate::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use crate::graph::supplement::TraceBackendIdentity;
use aiperf_core::clock::Clock;
use aiperf_core::segment_store::segment::SegmentStore;

use super::execution::RecordedToolEvidence;
use super::{
    CommandDisposition, ResolvedTraceEnvironment, ToolCommandPolicy, ToolCommandResult,
    TraceEnvironmentError, WorkspaceSpec,
};

/// A recorded tool call ready for execution.
#[derive(Clone)]
pub struct ToolDispatchRequest {
    /// Provider-assigned tool-call correlation identifier.
    pub call_id: String,
    /// Authored command, retained only by the dispatcher boundary.
    pub command: String,
    authorization: Option<Rc<dyn Fn() -> bool>>,
}

impl std::fmt::Debug for ToolDispatchRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ToolDispatchRequest")
            .field("call_id", &self.call_id)
            .field("command", &self.command)
            .finish_non_exhaustive()
    }
}

impl PartialEq for ToolDispatchRequest {
    fn eq(&self, other: &Self) -> bool {
        self.call_id == other.call_id && self.command == other.command
    }
}

impl Eq for ToolDispatchRequest {}

impl ToolDispatchRequest {
    /// Construct a correlated command request.
    pub fn new(call_id: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            call_id: call_id.into(),
            command: command.into(),
            authorization: None,
        }
    }

    pub(crate) fn with_authorization(mut self, authorization: Rc<dyn Fn() -> bool>) -> Self {
        self.authorization = Some(match self.authorization.take() {
            Some(existing) => Rc::new(move || existing() && authorization()),
            None => authorization,
        });
        self
    }

    fn ensure_authorized(&self) -> Result<(), ToolDispatchError> {
        if self
            .authorization
            .as_ref()
            .is_some_and(|authorization| !authorization())
        {
            return Err(ToolDispatchError::new(
                "invocation lease or ancestor closed",
            ));
        }
        Ok(())
    }
}

/// Terminal result for one attempted tool command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDispatchResult {
    /// Provider-assigned tool-call correlation identifier.
    pub call_id: String,
    /// Process-style result code when a command reached execution.
    pub exit_code: i32,
    /// Combined bounded command output.
    pub output: Bytes,
    /// Clock-derived command duration in nanoseconds.
    pub duration_ns: u64,
    /// Whether execution reached its deadline.
    pub is_timed_out: bool,
    /// Whether the sandbox dropped output after reaching its capture bound.
    pub is_output_truncated: bool,
    /// Whether this result is a policy-synthetic observation (the sandbox was
    /// bypassed): never reported as measured CPU work.
    pub is_synthetic_observation: bool,
}

impl ToolDispatchResult {
    /// Construct a successful deterministic result.
    pub fn completed(call_id: impl Into<String>, exit_code: i32, output: Bytes) -> Self {
        Self {
            call_id: call_id.into(),
            exit_code,
            output,
            duration_ns: 0,
            is_timed_out: false,
            is_output_truncated: false,
            is_synthetic_observation: false,
        }
    }

    /// Convert one terminal sandbox command result into an agent-visible result.
    pub fn from_command(call_id: impl Into<String>, result: ToolCommandResult) -> Self {
        Self {
            call_id: call_id.into(),
            exit_code: result.exit_code,
            output: result.output,
            duration_ns: result.duration_ns,
            is_timed_out: result.is_timed_out,
            is_output_truncated: result.is_output_truncated,
            is_synthetic_observation: false,
        }
    }

    /// Convert one policy-synthetic observation, marked so it is never
    /// reported as measured CPU work.
    pub fn from_synthetic(call_id: impl Into<String>, result: ToolCommandResult) -> Self {
        Self {
            is_synthetic_observation: true,
            ..Self::from_command(call_id, result)
        }
    }
}

/// Tool-dispatch failure that prevented a terminal command result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDispatchError {
    message: String,
    integrity: bool,
    /// Evidence for the commands that completed before this failure, in
    /// command order: a tool node that fails mid-sequence retains its
    /// measured prefix instead of dropping it with the error. Empty when the
    /// failure preceded the node's first terminal result or arose below the
    /// execution layer.
    partial_evidence: Vec<RecordedToolEvidence>,
}

impl ToolDispatchError {
    /// Construct an explicit dispatch-boundary failure: sandbox
    /// infrastructure (trial-local at the executor boundary).
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            integrity: false,
            partial_evidence: Vec::new(),
        }
    }

    /// Construct an integrity failure: corrupt evidence or a violated
    /// structural invariant (run-fatal, never contained as trial-local).
    pub fn integrity(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            integrity: true,
            partial_evidence: Vec::new(),
        }
    }

    /// Whether this failure is an integrity violation rather than sandbox
    /// infrastructure.
    pub fn is_integrity(&self) -> bool {
        self.integrity
    }

    /// Evidence for the commands that completed before this failure, in
    /// command order.
    pub fn partial_evidence(&self) -> &[RecordedToolEvidence] {
        &self.partial_evidence
    }

    /// Retain the evidence entries completed before this failure. Attached
    /// once, at the execution layer's error boundary.
    pub(crate) fn with_partial_evidence(mut self, evidence: Vec<RecordedToolEvidence>) -> Self {
        self.partial_evidence = evidence;
        self
    }
}

impl Display for ToolDispatchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for ToolDispatchError {}

impl From<TraceEnvironmentError> for ToolDispatchError {
    fn from(error: TraceEnvironmentError) -> Self {
        Self::new(error.to_string())
    }
}

/// Failure while opening, running, recycling, or closing a tool sandbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolSandboxError(String);

impl ToolSandboxError {
    /// Construct a contextual sandbox-boundary failure.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl Display for ToolSandboxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for ToolSandboxError {}

impl From<ToolSandboxError> for ToolDispatchError {
    fn from(error: ToolSandboxError) -> Self {
        Self::new(error.to_string())
    }
}

/// Inputs owned by placement when it opens a trace-local tool dispatcher.
pub struct TraceOpenContext<'a> {
    /// Stable run/trajectory/trace identity.
    pub trace: &'a TraceIdentity,
    /// Already-resolved recipe, never raw recording metadata.
    pub environment: Option<&'a ResolvedTraceEnvironment>,
    /// Staged workspace policy for the selected recipe.
    pub workspace: Option<&'a WorkspaceSpec>,
    /// The worker's execution clock.
    pub clock: &'a Rc<dyn Clock>,
    /// Frozen graph segments, including staged workspace content.
    pub segments: &'a dyn SegmentStore,
    /// Trace-local cleanup and correlation identity.
    pub invocation: &'a TraceAgentInvocationContext,
}

/// Per-dispatch policy inputs supplied by the trace owner.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolDispatchContext {
    /// Authored node timeout, overriding the recipe default when present.
    pub timeout_ns: Option<u64>,
}

/// One worker-local sandbox session used by the environment-aware dispatcher.
#[async_trait(?Send)]
pub trait ToolSandbox {
    /// Concrete execution backend used by this trace-owned sandbox.
    fn backend_identity(&self) -> TraceBackendIdentity {
        TraceBackendIdentity::Local
    }
    /// Open the trace-owned session before warmup or profiling begins.
    async fn open(&self) -> Result<(), ToolSandboxError>;
    /// Run one command using the selected recipe interpreter and deadline.
    async fn run(
        &self,
        command: &str,
        timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError>;
    /// Whether this backend itself replaces a session before returning timeout.
    fn recovers_timed_out_commands(&self) -> bool {
        false
    }
    /// Recreate the session after a timed-out command before continuing.
    async fn recycle(&self) -> Result<(), ToolSandboxError>;
    /// Release the session after every terminal trace path.
    async fn close(&self) -> Result<(), ToolSandboxError>;
}

/// Context required to create one worker-local sandbox.
pub struct SandboxCreateContext<'a> {
    /// Identity of the owned trace instance.
    pub trace: &'a TraceIdentity,
    /// Resolved recipe selected before placement.
    pub environment: &'a ResolvedTraceEnvironment,
    /// Opaque composition-owned cleanup label for this invocation.
    pub run_label: &'a str,
    /// Materialized worker-local workspace, when the recipe requests staging.
    pub workspace_root: Option<&'a std::path::Path>,
    /// Execution clock owned by the worker running this trace.
    pub clock: &'a Rc<dyn Clock>,
    /// Combined command-output byte limit the sandbox must honor.
    pub output_limit: usize,
}

/// Frozen factory creating one non-shared sandbox per trace instance.
pub trait ToolSandboxFactory: Send + Sync {
    /// Return the backend properties available for preflight validation.
    fn capabilities(&self) -> super::ToolSandboxCapabilities;
    /// Pure backend-specific recipe validation, before workspace provisioning.
    ///
    /// The dispatcher separately enforces the advertised capabilities. Override
    /// this for requirements not expressible by those common capabilities.
    fn validate_recipe(
        &self,
        _environment: &ResolvedTraceEnvironment,
    ) -> Result<(), ToolSandboxError> {
        Ok(())
    }
    /// Construct an inert sandbox without effects, task re-resolution or global reads.
    ///
    /// Recipe admission belongs in [`Self::validate_recipe`]. Effectful admission
    /// belongs in [`ToolSandbox::open`], after the dispatcher retains custody.
    fn create(
        &self,
        context: SandboxCreateContext<'_>,
    ) -> Result<Rc<dyn ToolSandbox>, ToolSandboxError>;
}

/// Worker-local dispatcher for correlated recorded tool commands.
#[async_trait(?Send)]
pub trait ToolDispatcher {
    /// Resolved artifact backend identity for every command from this dispatcher.
    fn backend_identity(&self) -> TraceBackendIdentity {
        TraceBackendIdentity::Local
    }
    /// Open resources owned by this unique trace instance.
    async fn open_trace(&self, context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError>;
    /// Execute one command and return its terminal result.
    async fn dispatch(
        &self,
        request: ToolDispatchRequest,
        context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError>;
    /// Close this trace's resources after the primary result has been selected.
    async fn close_trace(&self, trace: &TraceIdentity) -> Result<(), ToolDispatchError>;
}

/// Close a dispatcher while preserving an earlier trace failure over cleanup failure.
pub async fn close_trace_preserving_primary(
    dispatcher: &dyn ToolDispatcher,
    trace: &TraceIdentity,
    primary: Result<(), ToolDispatchError>,
) -> Result<(), ToolDispatchError> {
    match (primary, dispatcher.close_trace(trace).await) {
        (Err(primary), _) => Err(primary),
        (Ok(()), close) => close,
    }
}

/// Frozen factory creating one worker-local dispatcher per trace.
pub trait ToolDispatcherFactory: Send + Sync {
    /// Create a fresh dispatcher for the trace-owned agent loop.
    fn create(&self, trace_id: &str) -> Result<Rc<dyn ToolDispatcher>, ToolDispatchError>;
}

/// Provider-neutral decoded tool call retained before command dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentToolCall {
    /// Provider-assigned correlation identifier.
    pub call_id: String,
    /// Dispatcher-owned command payload.
    pub command: String,
}

impl AgentToolCall {
    /// Convert this decoded call into the minimal execution request.
    pub fn dispatch_request(&self) -> ToolDispatchRequest {
        ToolDispatchRequest::new(self.call_id.clone(), self.command.clone())
    }
}

/// Decodes provider response bytes into provider-neutral tool calls.
pub trait AgentToolCallDecoder {
    /// Decode every tool call selected by this assistant response.
    fn decode(&self, response_wire: &Bytes) -> Result<Vec<AgentToolCall>, ToolDispatchError>;
}

/// Frozen factory creating one decoder per trace-owned agent loop.
pub trait AgentToolCallDecoderFactory: Send + Sync {
    /// Create a fresh response decoder.
    fn create(&self, trace_id: &str) -> Result<Box<dyn AgentToolCallDecoder>, ToolDispatchError>;
}

/// Formats correlated command results for the subsequent request materialization.
pub trait AgentObservationFormatter {
    /// Format observations in call order after correlation validation.
    fn format(
        &self,
        calls: &[AgentToolCall],
        results: &[ToolDispatchResult],
    ) -> Result<Vec<Bytes>, ToolDispatchError>;
}

/// Frozen factory creating one observation formatter per trace-owned agent loop.
pub trait AgentObservationFormatterFactory: Send + Sync {
    /// Create a fresh observation formatter.
    fn create(
        &self,
        trace_id: &str,
    ) -> Result<Box<dyn AgentObservationFormatter>, ToolDispatchError>;
}

/// Decoder for the stock recorded path; no response bytes may become live tool calls.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordedOnlyToolCallDecoderFactory;

impl AgentToolCallDecoderFactory for RecordedOnlyToolCallDecoderFactory {
    fn create(&self, _trace_id: &str) -> Result<Box<dyn AgentToolCallDecoder>, ToolDispatchError> {
        Ok(Box::new(RecordedOnlyToolCallDecoder))
    }
}

struct RecordedOnlyToolCallDecoder;

impl AgentToolCallDecoder for RecordedOnlyToolCallDecoder {
    fn decode(&self, _response_wire: &Bytes) -> Result<Vec<AgentToolCall>, ToolDispatchError> {
        Err(ToolDispatchError::new(
            "recorded-only driver cannot decode a live agent response",
        ))
    }
}

/// Formatter for the stock recorded path; live observations are not produced here.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecordedOnlyObservationFormatterFactory;

impl AgentObservationFormatterFactory for RecordedOnlyObservationFormatterFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Box<dyn AgentObservationFormatter>, ToolDispatchError> {
        Ok(Box::new(RecordedOnlyObservationFormatter))
    }
}

struct RecordedOnlyObservationFormatter;

impl AgentObservationFormatter for RecordedOnlyObservationFormatter {
    fn format(
        &self,
        _calls: &[AgentToolCall],
        _results: &[ToolDispatchResult],
    ) -> Result<Vec<Bytes>, ToolDispatchError> {
        Err(ToolDispatchError::new(
            "recorded-only driver cannot format live agent observations",
        ))
    }
}

/// Environment-aware dispatcher which serializes commands through one sandbox.
pub struct EnvironmentToolDispatcher {
    sandbox: Rc<dyn ToolSandbox>,
    policy: Rc<dyn ToolCommandPolicy>,
    command_gate: Rc<tokio::sync::Mutex<()>>,
}

impl EnvironmentToolDispatcher {
    /// Construct one dispatcher from unwrapped worker-local sandbox and policy owners.
    pub fn new(sandbox: Rc<dyn ToolSandbox>, policy: Rc<dyn ToolCommandPolicy>) -> Self {
        Self {
            sandbox,
            policy,
            // One worker-local persistent shell/container cannot accept a second
            // command while the first command's output and timeout cleanup run.
            command_gate: Rc::new(tokio::sync::Mutex::new(())),
        }
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for EnvironmentToolDispatcher {
    fn backend_identity(&self) -> TraceBackendIdentity {
        self.sandbox.backend_identity()
    }
    async fn open_trace(&self, _context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError> {
        let _command_turn = self.command_gate.lock().await;
        self.sandbox.open().await.map_err(Into::into)
    }

    async fn dispatch(
        &self,
        request: ToolDispatchRequest,
        context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError> {
        let _command_turn = self.command_gate.lock().await;
        request.ensure_authorized()?;
        let result = match self.policy.evaluate(&request.command)? {
            CommandDisposition::Execute => self
                .sandbox
                .run(&request.command, context.timeout_ns)
                .await
                .map_err(ToolDispatchError::from)?,
            CommandDisposition::Synthetic(result) => {
                return Ok(ToolDispatchResult::from_synthetic(request.call_id, result));
            }
        };
        if result.is_timed_out && !self.sandbox.recovers_timed_out_commands() {
            self.sandbox
                .recycle()
                .await
                .map_err(ToolDispatchError::from)?;
        }
        Ok(ToolDispatchResult::from_command(request.call_id, result))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
        let _command_turn = self.command_gate.lock().await;
        self.sandbox.close().await.map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::{ToolDispatchError, TraceBackendIdentity};

    #[test]
    fn partial_evidence_preserves_the_integrity_classification() {
        let integrity =
            ToolDispatchError::integrity("corrupt evidence").with_partial_evidence(Vec::new());
        assert!(integrity.is_integrity());
        assert!(integrity.partial_evidence().is_empty());
        let infrastructure =
            ToolDispatchError::new("sandbox failed").with_partial_evidence(Vec::new());
        assert!(!infrastructure.is_integrity());
        assert!(infrastructure.partial_evidence().is_empty());
    }

    #[test]
    fn backend_identity_accepts_only_concrete_local_or_docker_labels() {
        assert_eq!(
            TraceBackendIdentity::parse("local")
                .unwrap()
                .artifact_label(),
            "local"
        );
        assert_eq!(
            TraceBackendIdentity::parse("docker:registry/pinch:latest")
                .unwrap()
                .artifact_label(),
            "docker:registry/pinch:latest"
        );
        for invalid in ["mixed", "docker:", "remote", "docker:has space"] {
            assert!(TraceBackendIdentity::parse(invalid).is_err(), "{invalid}");
        }
    }
}
