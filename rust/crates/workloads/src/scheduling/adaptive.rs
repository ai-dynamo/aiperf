// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Application-layer adaptive configuration and runtime construction.
//!
//! Types shared with `crate::adaptive` live there and are re-exported
//! through this file at crate scope.
//! The runtime-only actuator builder (`build_adaptive_with_origins`) stays
//! here because it depends on
//! `crate::timing` and `crate::scheduling::actuator`, which already depend on
//! `crate::adaptive`.

use std::cell::RefCell;
use std::rc::Rc;

use crate::adaptive::{
    ActuatorBuildContext, AdaptiveObserver, IntervalGenerator, SharedWindowSampler, SlotPool,
    TumblingWindowSampler,
};
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use anyhow::Result;

use crate::scheduling::actuator::ActuatorRegistry;

// Crate-scope re-exports of the types owned by `crate::adaptive`.
use crate::adaptive::{AdaptiveRunConfig, build_adaptive_scale, control_variable_name};

/// Resources shared by the issuer and adaptive assessment task.
pub struct BuiltAdaptive {
    /// Clock-paced controller runtime.
    pub scale: Rc<crate::adaptive::AdaptiveScale>,
    /// Observer tee feeding both aggregate metrics and adaptive windows.
    pub observer: Rc<dyn RequestObserver>,
}

/// Construct adaptive policy when transport observations and phase-local
/// windows have distinct origins.
///
/// A phased run keeps all transport timestamps on one benchmark timeline, but
/// each adaptive sampler begins at its own phase boundary. The distinct origins
/// do not change the observer wire contract.
#[allow(clippy::too_many_arguments)]
pub fn build_adaptive_with_origins(
    config: AdaptiveRunConfig,
    clock: Rc<dyn Clock>,
    observer_origin_ns: i64,
    window_start_ns: i64,
    delegate: Rc<dyn RequestObserver>,
    intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
    user_target: Option<Rc<dyn crate::adaptive::UserTarget>>,
) -> Result<BuiltAdaptive> {
    let actuator = ActuatorRegistry::with_builtin_actuators()?.build(
        control_variable_name(config.control_variable),
        ActuatorBuildContext {
            minimum: config.minimum,
            maximum: config.maximum,
            clock: clock.clone(),
            intervals,
            session_slots,
            prefill_slots,
            user_target,
        },
    )?;
    let sampler: SharedWindowSampler = Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(
        window_start_ns,
    ))));
    let scale = build_adaptive_scale(config, clock.clone(), actuator, sampler.clone())?;
    let observer: Rc<dyn RequestObserver> = Rc::new(AdaptiveObserver::new(
        delegate,
        sampler,
        clock,
        observer_origin_ns,
    ));
    Ok(BuiltAdaptive { scale, observer })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adaptive::AdaptiveControlVariable;
    use crate::adaptive::{ControlSnapshot, UserTarget, intervals::Constant};
    use aiperf_core::clock::SimClock;

    struct NoopUserTarget;

    impl UserTarget for NoopUserTarget {
        fn set_target_users(
            &self,
            _value: usize,
            _now_ns: i64,
        ) -> std::result::Result<(), crate::adaptive::AdaptiveError> {
            Ok(())
        }

        fn user_control_snapshot(&self) -> ControlSnapshot {
            ControlSnapshot {
                target_value: 1.0,
                actual_value: 1.0,
                active_users: None,
                retiring_users: None,
                cancelled: None,
            }
        }
    }

    fn build_context() -> ActuatorBuildContext {
        ActuatorBuildContext {
            minimum: 1.0,
            maximum: 4.0,
            clock: Rc::new(SimClock::new()),
            intervals: Rc::new(RefCell::new(Box::new(Constant::new(2.0).unwrap()))),
            session_slots: Some(Rc::new(SlotPool::new(4))),
            prefill_slots: Some(Rc::new(SlotPool::new(4))),
            user_target: Some(Rc::new(NoopUserTarget)),
        }
    }

    #[test]
    fn registry_resolves_each_control_variable_to_its_actuator() {
        let registry = ActuatorRegistry::with_builtin_actuators().unwrap();
        for variable in [
            AdaptiveControlVariable::Concurrency,
            AdaptiveControlVariable::PrefillConcurrency,
            AdaptiveControlVariable::RequestRate,
            AdaptiveControlVariable::Users,
        ] {
            let id = control_variable_name(variable);
            let actuator = registry
                .build(id, build_context())
                .unwrap_or_else(|error| panic!("building {id:?} actuator failed: {error}"));
            assert_eq!(actuator.variable(), id);
        }
    }

    #[test]
    fn registry_rejects_an_unknown_control_variable() {
        let registry = ActuatorRegistry::with_builtin_actuators().unwrap();
        assert!(registry.build("nonexistent", build_context()).is_err());
    }
}
