// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive control-variable actuator registry and factories.
//!
//! These types are the statically linked composition surface for the four native
//! adaptive control variables (`concurrency`, `prefill_concurrency`,
//! `request_rate`, `users`). The runtime’s `AIPerfRegistry` holds an
//! [`ActuatorRegistry`] alongside its transport, workload, dataset, and
//! endpoint registries.
//!
//! The factory seam itself — [`ActuatorFactory`], [`ActuatorBuildContext`], the
//! `ACTUATOR_REGISTRATIONS` link-time slice, and the
//! [`ActuatorRegistrySink`] boundary this registry implements — is owned by
//! `aiperf-adaptive`, which is the lowest crate that can name both halves.
//! Only the concrete registry stays here, because `AIPerfRegistry` composes it.

use std::rc::Rc;
use std::sync::Arc;

use crate::adaptive::{
    ActuatorBuildContext, ActuatorFactory, ActuatorRegistrySink, ControlActuator,
};
use crate::scheduling::transactional::TransactionalRegistry;
use anyhow::{Result, anyhow, bail};

/// Session-concurrency control-variable factory.
struct ConcurrencyActuatorFactory;

impl ActuatorFactory for ConcurrencyActuatorFactory {
    fn id(&self) -> &'static str {
        "concurrency"
    }

    fn build(&self, context: ActuatorBuildContext) -> Result<Rc<dyn ControlActuator>> {
        let pool = context
            .session_slots
            .ok_or_else(|| anyhow!("adaptive concurrency requires a session slot pool"))?;
        Ok(Rc::new(crate::adaptive::SessionConcurrencyActuator::new(
            pool,
            integer_bound(context.minimum, "adaptive concurrency minimum")?,
            integer_bound(context.maximum, "adaptive concurrency maximum")?,
        )?))
    }
}

crate::register_actuator!(crate::adaptive::ActuatorRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::scheduling::extensions::BuiltinActuatorsMarker>(
    ),
    origin: crate::adaptive::DeclarationOrigin {
        package: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "ConcurrencyActuatorFactory",
    },
    id: "concurrency",
    register: |registry| {
        crate::scheduling::extensions::declaration::register_declared_actuator(
            registry,
            "concurrency",
            std::sync::Arc::new(ConcurrencyActuatorFactory),
        )
    },
});

/// Prefill-concurrency control-variable factory.
struct PrefillConcurrencyActuatorFactory;

impl ActuatorFactory for PrefillConcurrencyActuatorFactory {
    fn id(&self) -> &'static str {
        "prefill_concurrency"
    }

    fn build(&self, context: ActuatorBuildContext) -> Result<Rc<dyn ControlActuator>> {
        let pool = context
            .prefill_slots
            .ok_or_else(|| anyhow!("adaptive prefill_concurrency requires a prefill slot pool"))?;
        let minimum = integer_bound(context.minimum, "adaptive prefill minimum")?;
        let maximum = integer_bound(context.maximum, "adaptive prefill maximum")?;
        if let Some(session) = &context.session_slots
            && maximum > session.current_limit()
        {
            bail!("adaptive prefill_concurrency maximum must be <= concurrency");
        }
        Ok(Rc::new(crate::adaptive::PrefillConcurrencyActuator::new(
            pool, minimum, maximum,
        )?))
    }
}

crate::register_actuator!(crate::adaptive::ActuatorRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::scheduling::extensions::BuiltinActuatorsMarker>(
    ),
    origin: crate::adaptive::DeclarationOrigin {
        package: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "PrefillConcurrencyActuatorFactory",
    },
    id: "prefill_concurrency",
    register: |registry| {
        crate::scheduling::extensions::declaration::register_declared_actuator(
            registry,
            "prefill_concurrency",
            std::sync::Arc::new(PrefillConcurrencyActuatorFactory),
        )
    },
});

/// Request-rate control-variable factory.
struct RequestRateActuatorFactory;

impl ActuatorFactory for RequestRateActuatorFactory {
    fn id(&self) -> &'static str {
        "request_rate"
    }

    fn build(&self, context: ActuatorBuildContext) -> Result<Rc<dyn ControlActuator>> {
        if !context.intervals.borrow().supports_rate_control() {
            bail!(
                "adaptive request_rate requires a rate-controlled phase; the \
                 configured arrival pattern paces by zero-delay burst instead"
            );
        }
        Ok(Rc::new(crate::adaptive::RequestRateActuator::new(
            context.intervals,
            context.minimum,
            context.maximum,
        )?))
    }
}

crate::register_actuator!(crate::adaptive::ActuatorRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::scheduling::extensions::BuiltinActuatorsMarker>(
    ),
    origin: crate::adaptive::DeclarationOrigin {
        package: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "RequestRateActuatorFactory",
    },
    id: "request_rate",
    register: |registry| {
        crate::scheduling::extensions::declaration::register_declared_actuator(
            registry,
            "request_rate",
            std::sync::Arc::new(RequestRateActuatorFactory),
        )
    },
});

/// Target-users control-variable factory.
struct UsersActuatorFactory;

impl ActuatorFactory for UsersActuatorFactory {
    fn id(&self) -> &'static str {
        "users"
    }

    fn build(&self, context: ActuatorBuildContext) -> Result<Rc<dyn ControlActuator>> {
        let target = context.user_target.ok_or_else(|| {
            anyhow!("adaptive users requires a user-centric workload target hook")
        })?;
        Ok(Rc::new(crate::adaptive::UsersActuator::new(
            target,
            context.clock.clone(),
            integer_bound(context.minimum, "adaptive users minimum")?,
            integer_bound(context.maximum, "adaptive users maximum")?,
        )?))
    }
}

crate::register_actuator!(crate::adaptive::ActuatorRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::scheduling::extensions::BuiltinActuatorsMarker>(
    ),
    origin: crate::adaptive::DeclarationOrigin {
        package: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        module: module_path!(),
        line: line!(),
        column: column!(),
        implementation: "UsersActuatorFactory",
    },
    id: "users",
    register: |registry| {
        crate::scheduling::extensions::declaration::register_declared_actuator(
            registry,
            "users",
            std::sync::Arc::new(UsersActuatorFactory),
        )
    },
});

fn integer_bound(value: f64, label: &str) -> Result<usize> {
    if !value.is_finite() {
        return Err(anyhow!("{label} must be finite, got {value}"));
    }
    let value = value.clamp(1.0, usize::MAX as f64).trunc() as usize;
    if value == 0 {
        return Err(anyhow!("{label} must be >= 1, got {value}"));
    }
    Ok(value)
}

/// Id-keyed registry of adaptive control-variable actuator factories.
///
/// The shared [`TransactionalRegistry`] rejects duplicate identifiers and commits
/// batch registration atomically.
#[derive(Clone)]
pub struct ActuatorRegistry {
    // Factories are stateless and thread-safe because AIPerfRegistry is Send +
    // Sync; built actuators remain worker-local Rc values.
    factories: TransactionalRegistry<Arc<dyn ActuatorFactory + Send + Sync>>,
}

impl Default for ActuatorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ActuatorRegistry {
    pub fn new() -> Self {
        Self {
            factories: TransactionalRegistry::new(),
        }
    }

    /// Populate the four native control-variable actuator factories into this
    /// registry.
    ///
    /// This is the single source of truth for the built-in actuator set; both
    /// [`Self::with_builtin_actuators`] and the runtime’s `BuiltinActuatorsExtension`,
    /// which folds these factories into `AIPerfRegistry`, delegate here.
    pub fn register_builtins(&mut self) -> Result<()> {
        crate::scheduling::extensions::BuiltinActuators::apply(self)
    }

    pub fn with_builtin_actuators() -> Result<Self> {
        let mut registry = Self::new();
        registry.register_builtins()?;
        Ok(registry)
    }

    /// Register one factory, rejecting a duplicate control-variable id.
    pub fn register(
        &mut self,
        factory: impl ActuatorFactory + Send + Sync + 'static,
    ) -> Result<()> {
        self.register_arc(Arc::new(factory))
    }

    pub fn register_arc(&mut self, factory: Arc<dyn ActuatorFactory + Send + Sync>) -> Result<()> {
        let id = factory.id();
        self.factories
            .insert(id, factory)
            .map_err(|error| anyhow!("{error}"))
    }

    /// Build the actuator registered under `id`, consuming the build context.
    pub fn build(
        &self,
        id: &str,
        context: ActuatorBuildContext,
    ) -> Result<Rc<dyn ControlActuator>> {
        let factory = self.factories.get(id).ok_or_else(|| {
            anyhow!(
                "unknown adaptive control variable {id:?}; registered variables: {}",
                self.factories
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
        factory.build(context)
    }

    /// Iterate registered control-variable ids in deterministic order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.factories
            .keys()
            .map(aiperf_core::registry::registry_id::RegistryId::as_str)
    }
}

impl ActuatorRegistrySink for ActuatorRegistry {
    fn register_actuator(&mut self, factory: Arc<dyn ActuatorFactory + Send + Sync>) -> Result<()> {
        self.register_arc(factory)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    use crate::adaptive::{IntervalGenerator, SlotPool};

    #[test]
    fn builtin_actuators_register_and_build() {
        let mut actuators = ActuatorRegistry::new();
        actuators.register_builtins().expect("register builtins");
        assert_eq!(
            actuators
                .factories
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .len(),
            4
        );

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(Box::new(
            crate::adaptive::intervals::Constant::new(20.0).unwrap(),
        )));
        let session_slots = Some(Rc::new(SlotPool::new(4)));

        let context = ActuatorBuildContext {
            minimum: 2.0,
            maximum: 8.0,
            clock: clock.clone(),
            intervals,
            session_slots: session_slots.clone(),
            prefill_slots: Some(Rc::new(SlotPool::new(2))),
            user_target: None,
        };

        let actuator = actuators
            .build("concurrency", context)
            .expect("build concurrency");
        assert_eq!(actuator.variable(), "concurrency");
        assert_eq!(actuator.minimum(), 2.0);
        assert_eq!(actuator.maximum(), 8.0);
    }

    #[test]
    fn request_rate_actuator_rejects_a_concurrency_burst_generator() {
        let actuators = ActuatorRegistry::with_builtin_actuators().expect("with builtins");
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let intervals: Rc<RefCell<Box<dyn IntervalGenerator>>> = Rc::new(RefCell::new(Box::new(
            crate::adaptive::intervals::ConcurrencyBurst,
        )));

        let context = ActuatorBuildContext {
            minimum: 1.0,
            maximum: 100.0,
            clock,
            intervals,
            session_slots: None,
            prefill_slots: None,
            user_target: None,
        };

        let error = actuators
            .build("request_rate", context)
            .map(|_| ())
            .expect_err("request_rate over a ConcurrencyBurst generator must fail at build time");
        assert!(
            error.to_string().contains("rate-controlled"),
            "unexpected error message: {error}"
        );
    }
}
