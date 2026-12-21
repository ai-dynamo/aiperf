// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tool-dispatch contracts used by recorded-agent trace drivers.

pub mod agent;
pub mod dispatch;
pub mod docker;
pub mod driver;
pub mod environment;
mod execution;
mod frame;
pub mod local;
pub mod named;
pub mod policy;
#[cfg(any(test, feature = "test-util"))]
pub mod test_support;
pub mod workspace;

pub use dispatch::{
    AgentObservationFormatter, AgentObservationFormatterFactory, AgentToolCall,
    AgentToolCallDecoder, AgentToolCallDecoderFactory, EnvironmentToolDispatcher,
    RecordedOnlyObservationFormatterFactory, RecordedOnlyToolCallDecoderFactory,
    SandboxCreateContext, ToolDispatchContext, ToolDispatchError, ToolDispatchRequest,
    ToolDispatchResult, ToolDispatcher, ToolDispatcherFactory, ToolSandbox, ToolSandboxError,
    ToolSandboxFactory, TraceOpenContext, close_trace_preserving_primary,
};
pub use docker::{
    CONTAINER_RUN_LABEL_KEY, ContainerCreateSpec, ContainerId, ContainerMount, ContainerRuntime,
    DockerCliRuntime, DockerImageInspection, DockerSandboxFactory, DockerSessionSandbox,
    DockerToolDispatcherFactory, FramedCommandIo, NativeToolDispatcherFactory,
    cleanup_recorded_agent_containers, preflight_docker_sandbox,
};
pub use driver::{
    LifecycleLeaseGuard, LifecycleOpeningGuard, RecordedReplayAgentLoopFactories,
    RecordedReplayTraceProgramDriverFactory, StaticGraphTraceProgramDriverFactory,
    TraceProgramDriver, TraceProgramDriverFactory,
};
pub use environment::{
    CommandTimeoutOverride, ContainerLifecycleBounds, DEFAULT_CONTAINER_STOP_TIMEOUT_NS,
    DEFAULT_SESSION_CLOSE_GRACE_NS, EnvironmentRecipe, EnvironmentRestoration,
    ResolvedTraceEnvironment, RestoredNetwork, RestoredResources, ToolExecutionBackend,
    ToolSandboxCapabilities, TraceEnvironmentError, TraceEnvironmentResolver,
};
pub use execution::{
    OPENLAB_SUBMISSION_COMPLETION_EVIDENCE, RECORDED_SUBMISSION_COMPLETION_EVIDENCE,
    RecordedToolEvidence, ToolNodeControl, ToolNodeExecution, execute_tool_node,
    is_openlab_submission_completion, is_recorded_submission_completion,
};
pub use local::{
    LocalProcessRequest, LocalSessionSandbox, ProcessSession, ProcessSpawner, TokioProcessSpawner,
};
pub use policy::{
    CommandDisposition, GuardedToolCommandPolicy, ToolCommandPolicy, ToolCommandResult,
};
pub use workspace::{
    PinchWorkspaceStager, ProvisionedWorkspace, SegmentWorkspaceProvisioner, WorkspaceEntrySource,
    WorkspaceFile, WorkspaceProvisioner, WorkspaceSpec, WorkspaceTreeStager,
};
