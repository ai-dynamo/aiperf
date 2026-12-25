// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-native phase lifecycle and progress policy.
//!
//! Typed snapshots flow directly through [`PhaseObserver`] while preserving the
//! single-threaded `Rc`/`RefCell` execution contract.

mod abort;
mod config;

pub use abort::{
    CompletionStall, CompletionStallConfig, CompletionStallWatchdog, ProgressStallConfig,
    ProgressStallSnapshot, ProgressStallWatchdog, RunAbort, RunAbortReason, StreamProgressSample,
};
mod lifecycle;
mod observer;
mod orchestrator;
mod progress;
mod runner;
mod stats;

pub use config::{
    CANCEL_DRAIN_TIMEOUT_ENV, COMPLETION_STALL_CHECK_INTERVAL_ENV, COMPLETION_STALL_TIMEOUT_ENV,
    DEFAULT_CANCEL_DRAIN_TIMEOUT_NS, DEFAULT_RECORD_CHECKPOINT_INTERVAL_NS,
    DEFAULT_WARMUP_PROGRESS_LOG_INTERVAL_NS, DISABLED_PROGRESS_INTERVAL_NS, GracePeriod,
    PROGRESS_STALL_CHECK_INTERVAL_ENV, PROGRESS_STALL_TIMEOUT_ENV, PhaseArrival, PhaseConfig,
    PhaseConfigError, PhaseKind, RECORD_CHECKPOINT_INTERVAL_ENV, WARMUP_PROGRESS_LOG_INTERVAL_ENV,
    cancel_drain_timeout_override_ns, completion_stall_config, progress_stall_config,
    record_checkpoint_interval_ns, warmup_progress_log_interval_override_ns,
};
pub use lifecycle::{
    PhaseCompletionReason, PhaseLifecycle, PhaseLifecycleError, PhaseLifecycleSnapshot, PhaseState,
    oracle_seconds_left,
};
pub use observer::{
    ConsolePhaseObserver, NoopPhaseObserver, PhaseBranchStats, PhaseEvent, PhaseEventKind,
    PhaseObserver, RecordingPhaseObserver,
};
pub use orchestrator::{
    ClockPhaseOrchestrator, ClockPhaseRunnerFactory, PhaseOrchestrator, PhaseOrchestratorError,
    PhaseRunnerFactory,
};
pub use orchestrator::{drive_phases, drive_phases_with_cancellation};
pub use progress::{
    PhaseLiveCounters, PhaseLiveCountersSnapshot, PhaseProgress, PhaseProgressCounters,
    PhaseProgressError, PhaseReturn, PhaseReturnOutcome, PhaseSend, PhaseSendOutcome, RetireError,
    RetireOutcome, SessionEnd, SessionRetirement, SessionStatsContract, SessionStatsCounters,
};
pub use runner::{
    ClockPhaseRunner, LocalPhaseFuture, NoopPhaseExecution, NoopPhaseExecutionFactory,
    PhaseContext, PhaseExecution, PhaseExecutionError, PhaseExecutionFactory, PhaseRunError,
    PhaseRunner, ReleasedStuckSlots, ScheduledPhaseController,
};
pub use stats::PhaseStats;
