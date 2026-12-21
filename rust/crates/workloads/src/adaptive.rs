// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SLA-driven adaptive load control.
//!
//! The `ramp_until_fail` controller is transport neutral: returned-request
//! observations enter through [`WindowSampler`], time
//! comes from [`aiperf_core::clock::Clock`], and every mutable load knob sits behind
//! [`ControlActuator`]. The same controller can therefore drive live HTTP, a
//! socket-backed mock, or an in-process simulated sink without branching on the
//! execution mode.
//!
//! The two admission primitives the actuator turns — [`slots`] and
//! [`intervals`] — live here rather than in `aiperf-engine` because a
//! rate/concurrency actuator cannot be expressed without them; the engine
//! imports them from this crate.

// Admission primitives the actuator drives.
pub mod intervals;
pub mod slots;

// Adaptive control core.
pub mod actuator;
pub mod artifacts;
pub mod config;
pub mod controller;
pub mod declaration;
pub mod error;
pub mod live;
pub mod observer;
pub mod runtime;
pub mod sla;
pub mod step;
pub mod terminal_source;
pub mod window;

pub use actuator::{
    ActuatorBuildContext, ActuatorFactory, ControlActuator, ControlSnapshot,
    PrefillConcurrencyActuator, RequestRateActuator, SessionConcurrencyActuator, SlotPoolActuator,
    UserTarget, UsersActuator,
};
pub use artifacts::{
    ADAPTIVE_SCHEMA_VERSION, AdaptiveArtifactSink, AdaptiveCandidate, AdaptiveEvent,
    AdaptiveResult, AdaptiveSummary, AdaptiveTotals, ArtifactValue, CorrelationContext,
    FileArtifactSink,
};
pub use config::{
    AdaptiveControlVariable, AdaptiveRunConfig, AdaptiveStepConfig, build_adaptive_scale,
    control_variable_name, parse_sla_filter, positive_seconds_to_ns,
};
pub use controller::{
    AdaptiveStatus, AssessmentOutcome, CandidateObservation, Controller, ControllerEvent,
    ControllerEventKind, ControllerPhase, ControllerSnapshot, RampUntilFailController,
    RampUntilFailOptions,
};
pub use declaration::{
    ACTUATOR_REGISTRATIONS, ActuatorRegistration, ActuatorRegistrySink, DeclarationOrigin,
};
pub use error::AdaptiveError;
pub use intervals::{IntervalGenerator, make_interval_generator};
pub use live::{LiveWindowSink, LiveWindows};
pub use observer::AdaptiveObserver;
pub use runtime::{AdaptiveScale, AdaptiveScaleOptions, SharedArtifactSink, SharedWindowSampler};
pub use sla::{DefaultSlaEvaluator, SlaEvaluator, SlaFilter, SlaOp, SlaStat, SlaValues};
pub use slots::{ConcurrencyManager, ConcurrencyStats, SlotGuard, SlotPool};
pub use step::{FixedPercentStep, SlaMarginStep, StepPolicy, StepPolicySnapshot};
pub use terminal_source::AdaptiveTerminalRecordSource;
pub use window::{RequestSample, TumblingWindowSampler, WindowSampler, WindowStats};
