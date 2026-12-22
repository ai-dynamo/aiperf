// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Link-time declarations for stateless runtime registries.
//!
//! Each category retains its own registration record because transport,
//! workload, distributed-hook and alternate-transport factories consume
//! different behavior-time inputs. The actuator record and its slice live in
//! `aiperf-adaptive`, which owns that factory seam. Package handles select
//! a private marker type; linked declarations do not activate themselves.

use std::any::TypeId;
use std::sync::Arc;

use anyhow::{Result, anyhow};
use linkme::distributed_slice;

use crate::phase::execute::plan::StaticAccuracyEvaluatorFactory;
use crate::runtime::extensions::{AIPerfRegistry, ExtensionError};
use crate::runtime::registry::CanonicalWorkloadExecution;
use crate::runtime::registry::{TransportFactory, WorkloadFactory};
#[cfg(test)]
use aiperf_workloads::adaptive::{ActuatorFactory, ActuatorRegistration, ActuatorRegistrySink};
use aiperf_workloads::input::online_tokenizer::{
    HfHubOnlineTokenizerSourceResolver, OnlineTokenizerSourceResolver,
};
#[cfg(test)]
use aiperf_workloads::scheduling::actuator::ActuatorRegistry;
pub(crate) use aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin;
use aiperf_workloads::scheduling::extensions::declaration::{
    canonical_id, registry_id, validate_declarations,
};
use aiperf_workloads::scheduling::transactional::commit_on_clone;

/// Link-time declaration for one runtime transport factory.
pub struct TransportRegistration {
    /// Selector of the bundle whose `apply` registers this declaration.
    pub bundle_type_id: fn() -> TypeId,
    /// Source location, for deterministic ordering and collision diagnostics.
    pub origin: DeclarationOrigin,
    /// Declared transport ID; must match the constructed factory's descriptor.
    pub id: &'static str,
    /// Construct and register the factory, normally through [`register_declared_transport`].
    pub register: fn(&mut AIPerfRegistry) -> Result<()>,
}

/// Link-time declarations for runtime transport factories.
///
/// Public so the `$crate`-anchored [`register_transport!`](crate::register_transport)
/// wrapper can name it from a registering crate; declarations still activate
/// only through their bundle's `apply`.
#[distributed_slice]
pub static TRANSPORT_REGISTRATIONS: [TransportRegistration];

/// Declare a [`TransportRegistration`] literal in [`TRANSPORT_REGISTRATIONS`].
///
/// The invoking crate depends on `linkme` and `aiperf-core` directly.
#[macro_export]
macro_rules! register_transport {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::runtime::extensions::declaration::TRANSPORT_REGISTRATIONS,
            ty: $crate::runtime::extensions::declaration::TransportRegistration,
            value: $value
        }
    };
}

/// Link-time declaration for a transport and its alternate workload execution.
///
/// The pair is one declaration because either member alone is invalid: the
/// alternate execution names the transport it extends.
pub struct AlternateTransportRegistration {
    pub bundle_type_id: fn() -> TypeId,
    pub origin: DeclarationOrigin,
    pub id: &'static str,
    pub register: fn(&mut AIPerfRegistry) -> Result<()>,
}

/// Link-time declarations for transport/alternate-execution pairs.
#[distributed_slice]
pub static ALTERNATE_TRANSPORT_REGISTRATIONS: [AlternateTransportRegistration];

/// Declare an [`AlternateTransportRegistration`] literal in
/// [`ALTERNATE_TRANSPORT_REGISTRATIONS`].
///
/// The invoking crate depends on `linkme` and `aiperf-core` directly.
#[macro_export]
macro_rules! register_alternate_transport {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::runtime::extensions::declaration::ALTERNATE_TRANSPORT_REGISTRATIONS,
            ty: $crate::runtime::extensions::declaration::AlternateTransportRegistration,
            value: $value
        }
    };
}

/// Behavior-time collaborators for workload factory construction.
#[derive(Clone)]
pub struct WorkloadFactoryBindings {
    tokenizers: Arc<dyn OnlineTokenizerSourceResolver>,
    static_accuracy_evaluator: Option<Arc<dyn StaticAccuracyEvaluatorFactory>>,
    agent_environment:
        Option<Arc<dyn aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource>>,
}

impl WorkloadFactoryBindings {
    /// Construct bindings with the tokenizer resolver selected by the composition root.
    #[must_use]
    pub fn new(tokenizers: Arc<dyn OnlineTokenizerSourceResolver>) -> Self {
        Self {
            tokenizers,
            static_accuracy_evaluator: None,
            agent_environment: None,
        }
    }

    /// Bind the agent environment source the `agent` workload's Docker
    /// opt-in requires (each worker builds its own factory from it).
    #[must_use]
    pub fn with_agent_environment(
        mut self,
        source: Arc<dyn aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource>,
    ) -> Self {
        self.agent_environment = Some(source);
        self
    }

    /// Return the agent environment source selected by the composition root,
    /// when configured.
    #[must_use]
    pub fn agent_environment(
        &self,
    ) -> Option<Arc<dyn aiperf_workloads::agent::api::environment::AgentEnvironmentFactorySource>>
    {
        self.agent_environment.clone()
    }

    /// Bind an evaluator factory required by the engine-owned static-accuracy workload.
    #[must_use]
    pub fn with_static_accuracy_evaluator(
        mut self,
        evaluator: Arc<dyn StaticAccuracyEvaluatorFactory>,
    ) -> Self {
        self.static_accuracy_evaluator = Some(evaluator);
        self
    }

    /// Return the tokenizer resolver selected by the composition root.
    #[must_use]
    pub fn tokenizers(&self) -> Arc<dyn OnlineTokenizerSourceResolver> {
        self.tokenizers.clone()
    }

    /// Return the static-accuracy evaluator selected by the engine, when configured.
    #[must_use]
    pub fn static_accuracy_evaluator(&self) -> Option<Arc<dyn StaticAccuracyEvaluatorFactory>> {
        self.static_accuracy_evaluator.clone()
    }
}

impl Default for WorkloadFactoryBindings {
    fn default() -> Self {
        Self::new(Arc::new(HfHubOnlineTokenizerSourceResolver::default()))
    }
}

/// Link-time declaration for one workload factory.
pub struct WorkloadRegistration {
    pub bundle_type_id: fn() -> TypeId,
    pub origin: DeclarationOrigin,
    pub id: &'static str,
    pub register: fn(&mut AIPerfRegistry, &WorkloadFactoryBindings) -> Result<()>,
}

/// Link-time declarations for workload factories.
#[distributed_slice]
pub static WORKLOAD_REGISTRATIONS: [WorkloadRegistration];

/// Declare a [`WorkloadRegistration`] literal in [`WORKLOAD_REGISTRATIONS`].
///
/// The invoking crate depends on `linkme` and `aiperf-core` directly.
#[macro_export]
macro_rules! register_workload {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::runtime::extensions::declaration::WORKLOAD_REGISTRATIONS,
            ty: $crate::runtime::extensions::declaration::WorkloadRegistration,
            value: $value
        }
    };
}

/// Link-time declaration for distributed execution hooks.
pub struct DistributedHooksRegistration {
    pub bundle_type_id: fn() -> TypeId,
    pub origin: DeclarationOrigin,
    pub id: &'static str,
    pub register: fn(&mut AIPerfRegistry) -> Result<()>,
}

/// Link-time declarations for distributed execution hooks.
#[distributed_slice]
pub static DISTRIBUTED_HOOKS_REGISTRATIONS: [DistributedHooksRegistration];

/// Declare a [`DistributedHooksRegistration`] literal in
/// [`DISTRIBUTED_HOOKS_REGISTRATIONS`].
///
/// The invoking crate depends on `linkme` and `aiperf-core` directly.
#[macro_export]
macro_rules! register_distributed_hooks {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::runtime::extensions::declaration::DISTRIBUTED_HOOKS_REGISTRATIONS,
            ty: $crate::runtime::extensions::declaration::DistributedHooksRegistration,
            value: $value
        }
    };
}

pub(crate) fn apply_transport_bundle<M: 'static>(registry: &mut AIPerfRegistry) -> Result<()> {
    apply_transport_declarations(registry, TypeId::of::<M>(), &TRANSPORT_REGISTRATIONS)
}

pub(crate) fn apply_transport_declarations(
    registry: &mut AIPerfRegistry,
    bundle_type_id: TypeId,
    registrations: &[TransportRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (canonical_id(registration.id), registration.origin));
    validate_transport_declarations(&declarations)?;

    commit_on_clone(registry, |staged| {
        for registration in declarations {
            (registration.register)(staged)?;
        }
        Ok(())
    })
}

/// Apply one selected alternate-transport bundle to a registry.
pub fn apply_alternate_transport_bundle<M: 'static>(registry: &mut AIPerfRegistry) -> Result<()> {
    apply_alternate_transport_declarations(
        registry,
        TypeId::of::<M>(),
        &ALTERNATE_TRANSPORT_REGISTRATIONS,
    )
}

/// Apply explicit alternate-transport declarations transactionally.
pub fn apply_alternate_transport_declarations(
    registry: &mut AIPerfRegistry,
    bundle_type_id: TypeId,
    registrations: &[AlternateTransportRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (canonical_id(registration.id), registration.origin));
    validate_alternate_transport_declarations(&declarations)?;

    commit_on_clone(registry, |staged| {
        for registration in declarations {
            (registration.register)(staged)?;
        }
        Ok(())
    })
}

/// Apply one selected distributed-hooks bundle to a registry.
pub fn apply_distributed_hooks_bundle<M: 'static>(registry: &mut AIPerfRegistry) -> Result<()> {
    apply_distributed_hooks_declarations(
        registry,
        TypeId::of::<M>(),
        &DISTRIBUTED_HOOKS_REGISTRATIONS,
    )
}

/// Apply explicit distributed-hooks declarations transactionally.
pub fn apply_distributed_hooks_declarations(
    registry: &mut AIPerfRegistry,
    bundle_type_id: TypeId,
    registrations: &[DistributedHooksRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (canonical_id(registration.id), registration.origin));
    validate_distributed_hooks_declarations(&declarations)?;

    commit_on_clone(registry, |staged| {
        for registration in declarations {
            (registration.register)(staged)?;
        }
        Ok(())
    })
}

/// Apply one selected workload bundle to a registry.
pub fn apply_workload_bundle<M: 'static>(
    registry: &mut AIPerfRegistry,
    bindings: &WorkloadFactoryBindings,
) -> Result<()> {
    apply_workload_declarations(
        registry,
        TypeId::of::<M>(),
        bindings,
        &WORKLOAD_REGISTRATIONS,
    )
}

/// Apply explicit workload declarations transactionally.
pub fn apply_workload_declarations(
    registry: &mut AIPerfRegistry,
    bundle_type_id: TypeId,
    bindings: &WorkloadFactoryBindings,
    registrations: &[WorkloadRegistration],
) -> Result<()> {
    let mut declarations = registrations
        .iter()
        .filter(|registration| (registration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|registration| (canonical_id(registration.id), registration.origin));
    validate_workload_declarations(&declarations)?;

    commit_on_clone(registry, |staged| {
        for registration in declarations {
            (registration.register)(staged, bindings)?;
        }
        Ok(())
    })
}

/// Register one transport after enforcing declared versus constructed identity.
pub fn register_declared_transport(
    registry: &mut AIPerfRegistry,
    declared_id: &str,
    factory: Arc<dyn TransportFactory>,
) -> Result<()> {
    let declared = registry_id(declared_id, "transport declaration")?;
    let actual_id = factory.descriptor().id;
    let actual = registry_id(actual_id, "transport factory")?;
    if declared != actual {
        return Err(anyhow!(
            "declared transport ID {declared_id:?} does not match constructed transport ID {actual_id:?}"
        ));
    }
    registry.register_transport(factory)
}

/// Register a transport and its alternate execution as one atomic declaration.
pub fn register_declared_alternate_transport(
    registry: &mut AIPerfRegistry,
    declared_id: &str,
    transport: Arc<dyn TransportFactory>,
    execution: Arc<dyn CanonicalWorkloadExecution>,
) -> Result<()> {
    let declared = registry_id(declared_id, "alternate transport declaration")?;
    let transport_id = transport.descriptor().id;
    let registered_transport = registry_id(transport_id, "alternate transport factory")?;
    if declared != registered_transport {
        return Err(anyhow!(
            "declared alternate transport ID {declared_id:?} does not match constructed transport ID {transport_id:?}"
        ));
    }

    let execution_id = execution.transport_id();
    let registered_execution = registry_id(execution_id, "alternate execution")?;
    if declared != registered_execution {
        return Err(anyhow!(
            "declared alternate transport ID {declared_id:?} does not match constructed alternate execution ID {execution_id:?}"
        ));
    }

    commit_on_clone(registry, |staged| {
        staged.register_transport(transport)?;
        staged.register_canonical_execution(execution)
    })
}

/// Register the process-local distributed hooks after validating their declaration ID.
pub fn register_declared_distributed_hooks(
    registry: &mut AIPerfRegistry,
    declared_id: &str,
    hooks: Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
) -> Result<()> {
    let declared = registry_id(declared_id, "distributed hooks declaration")?;
    let expected = registry_id(
        crate::kernel::distributed_hooks::DISTRIBUTED_HOOKS_KEY,
        "distributed hooks registry key",
    )?;
    if declared != expected {
        return Err(anyhow!(
            "declared distributed hooks ID {declared_id:?} does not match registry ID {:?}",
            crate::kernel::distributed_hooks::DISTRIBUTED_HOOKS_KEY
        ));
    }
    registry.register_distributed_hooks(hooks)
}

/// Register one workload after enforcing declared versus constructed identity.
pub fn register_declared_workload(
    registry: &mut AIPerfRegistry,
    declared_id: &str,
    factory: Arc<dyn WorkloadFactory>,
) -> Result<()> {
    let declared = registry_id(declared_id, "workload declaration")?;
    let actual_id = factory.descriptor().id;
    let actual = registry_id(actual_id, "workload factory")?;
    if declared != actual {
        return Err(anyhow!(
            "declared workload ID {declared_id:?} does not match constructed workload ID {actual_id:?}"
        ));
    }
    registry.register_workload(factory)
}

fn validate_transport_declarations(declarations: &[&TransportRegistration]) -> Result<()> {
    validate_declarations(
        declarations
            .iter()
            .map(|registration| (registration.id, registration.origin)),
        "transport",
    )
}

fn validate_alternate_transport_declarations(
    declarations: &[&AlternateTransportRegistration],
) -> Result<()> {
    validate_declarations(
        declarations
            .iter()
            .map(|registration| (registration.id, registration.origin)),
        "alternate transport",
    )
}

fn validate_distributed_hooks_declarations(
    declarations: &[&DistributedHooksRegistration],
) -> Result<()> {
    validate_declarations(
        declarations
            .iter()
            .map(|registration| (registration.id, registration.origin)),
        "distributed hooks",
    )
}

fn validate_workload_declarations(declarations: &[&WorkloadRegistration]) -> Result<()> {
    validate_declarations(
        declarations
            .iter()
            .map(|registration| (registration.id, registration.origin)),
        "workload",
    )
}

pub(crate) fn extension_error(error: anyhow::Error) -> ExtensionError {
    ExtensionError::rejected(format!("{error:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::run_requirements::{ValidatedTransportConfig, WorkloadRequirements};
    use crate::runtime::registry::{PreparedRunnerOperation, RunContext};
    use aiperf_workloads::scheduling::extensions::declaration::{
        apply_actuator_declarations, register_declared_actuator,
    };

    fn marker_one() -> TypeId {
        TypeId::of::<MarkerOne>()
    }

    fn marker_two() -> TypeId {
        TypeId::of::<MarkerTwo>()
    }

    struct MarkerOne;
    struct MarkerTwo;

    #[derive(Clone, Copy)]
    struct FixtureActuator {
        id: &'static str,
    }

    impl ActuatorFactory for FixtureActuator {
        fn id(&self) -> &'static str {
            self.id
        }

        fn build(
            &self,
            _: aiperf_workloads::adaptive::ActuatorBuildContext,
        ) -> Result<std::rc::Rc<dyn aiperf_workloads::adaptive::ControlActuator>> {
            Err(anyhow!("fixture actuator must not build"))
        }
    }

    fn register_fixture_actuator(registry: &mut dyn ActuatorRegistrySink) -> Result<()> {
        register_declared_actuator(registry, "first", Arc::new(FixtureActuator { id: "first" }))
    }

    fn reject_fixture_actuator(_: &mut dyn ActuatorRegistrySink) -> Result<()> {
        Err(anyhow!("fixture registration failure"))
    }

    fn origin(implementation: &'static str) -> aiperf_workloads::adaptive::DeclarationOrigin {
        aiperf_workloads::adaptive::DeclarationOrigin {
            package: "fixture",
            version: "1",
            module: "fixture::declaration",
            line: 1,
            column: 1,
            implementation,
        }
    }

    #[test]
    fn declaration_validation_rejects_normalized_collisions_deterministically() {
        let registrations = [
            ActuatorRegistration {
                bundle_type_id: marker_one,
                origin: origin("First"),
                id: "foo-bar",
                register: |_| Ok(()),
            },
            ActuatorRegistration {
                bundle_type_id: marker_one,
                origin: origin("Second"),
                id: "foo_bar",
                register: |_| Ok(()),
            },
        ];
        let mut registry = ActuatorRegistry::new();
        let error = apply_actuator_declarations(&mut registry, marker_one(), &registrations)
            .expect_err("normalized declaration collision");

        assert!(error.to_string().contains("duplicate actuator declaration"));
        assert!(registry.names().next().is_none());
    }

    #[test]
    fn failed_registration_rolls_back_the_staged_actuator_bundle() {
        let registrations = [
            ActuatorRegistration {
                bundle_type_id: marker_one,
                origin: origin("First"),
                id: "first",
                register: register_fixture_actuator,
            },
            ActuatorRegistration {
                bundle_type_id: marker_one,
                origin: origin("Reject"),
                id: "second",
                register: reject_fixture_actuator,
            },
        ];
        let mut registry = ActuatorRegistry::new();
        let error = apply_actuator_declarations(&mut registry, marker_one(), &registrations)
            .expect_err("registration failure must reject bundle");

        assert!(error.to_string().contains("fixture registration failure"));
        assert!(registry.names().next().is_none());
    }

    #[test]
    fn declared_actuator_identity_must_match_constructed_factory() {
        let mut registry = ActuatorRegistry::new();
        let error = register_declared_actuator(
            &mut registry,
            "declared",
            Arc::new(FixtureActuator { id: "constructed" }),
        )
        .expect_err("mismatched declared actuator identity");

        assert!(error.to_string().contains("does not match"));
        assert!(registry.names().next().is_none());
    }

    #[derive(Debug)]
    struct FixtureTransport;

    static FIXTURE_TRANSPORT_DESCRIPTOR:
        aiperf_core::model::exchange::catalog::TransportDescriptor =
        aiperf_core::model::exchange::catalog::TransportDescriptor {
            id: "fixture",
            description: "fixture transport",
            clock: aiperf_core::model::exchange::catalog::ClockKind::Real,
            features: &[],
            url_schemes: &[],
        };

    impl TransportFactory for FixtureTransport {
        fn descriptor(
            &self,
        ) -> &'static aiperf_core::model::exchange::catalog::TransportDescriptor {
            &FIXTURE_TRANSPORT_DESCRIPTOR
        }

        fn validate(
            &self,
            _: &serde_json::value::RawValue,
            _: &WorkloadRequirements,
        ) -> Result<Box<dyn ValidatedTransportConfig>> {
            Err(anyhow!("fixture transport must not validate"))
        }
    }

    #[derive(Debug)]
    struct FixtureAlternateExecution {
        transport_id: &'static str,
    }

    impl CanonicalWorkloadExecution for FixtureAlternateExecution {
        fn transport_id(&self) -> &'static str {
            self.transport_id
        }

        fn validate_transport(
            &self,
            _: &aiperf_core::config::model::BenchmarkRun,
            _: &RunContext,
            _: &dyn ValidatedTransportConfig,
            _: &crate::runtime::registry::CanonicalWorkloadValidation,
        ) -> Result<()> {
            Err(anyhow!("fixture canonical execution must not validate"))
        }

        fn prepare(
            &self,
            _: &aiperf_core::config::model::BenchmarkRun,
            _: &RunContext,
            _: Box<dyn ValidatedTransportConfig>,
            _: crate::phase::execute::plan::NativeWorkloadPlan,
        ) -> Result<Box<dyn PreparedRunnerOperation>> {
            Err(anyhow!("fixture canonical execution must not prepare"))
        }
    }

    #[test]
    fn paired_transport_registration_commits_both_bindings() {
        let mut registry = AIPerfRegistry::empty_or_base();
        register_declared_alternate_transport(
            &mut registry,
            "fixture",
            Arc::new(FixtureTransport),
            Arc::new(FixtureAlternateExecution {
                transport_id: "fixture",
            }),
        )
        .expect("matching paired declaration registers both bindings");

        assert!(
            registry
                .transport_descriptors()
                .into_iter()
                .any(|descriptor| descriptor.id == "fixture")
        );
        assert!(registry.canonical_execution("fixture").is_some());
    }

    #[test]
    fn paired_transport_registration_rejects_mismatched_execution_atomically() {
        let mut registry = AIPerfRegistry::empty_or_base();
        let error = register_declared_alternate_transport(
            &mut registry,
            "fixture",
            Arc::new(FixtureTransport),
            Arc::new(FixtureAlternateExecution {
                transport_id: "other",
            }),
        )
        .expect_err("mismatched alternate execution identity");

        assert!(error.to_string().contains("alternate execution ID"));
        assert!(
            !registry
                .transport_descriptors()
                .into_iter()
                .any(|descriptor| descriptor.id == "fixture")
        );
        assert!(registry.canonical_execution("fixture").is_none());
    }

    crate::register_alternate_transport!(AlternateTransportRegistration {
        bundle_type_id: marker_two,
        origin: DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: aiperf_core::version::VERSION,
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "FixtureTransport",
        },
        id: "fixture",
        register: |registry| {
            register_declared_alternate_transport(
                registry,
                "fixture",
                Arc::new(FixtureTransport),
                Arc::new(FixtureAlternateExecution {
                    transport_id: "fixture",
                }),
            )
        },
    });

    #[test]
    fn wrapper_declared_alternate_transport_links_and_applies() {
        assert!(
            ALTERNATE_TRANSPORT_REGISTRATIONS
                .iter()
                .any(|registration| registration.id == "fixture"),
            "register_alternate_transport! must place its literal in the slice"
        );
        let mut registry = AIPerfRegistry::empty_or_base();
        apply_alternate_transport_bundle::<MarkerTwo>(&mut registry)
            .expect("the wrapper-declared alternate transport applies");

        assert!(registry.canonical_execution("fixture").is_some());
    }

    #[test]
    fn fixture_markers_are_distinct() {
        assert_ne!(marker_one(), marker_two());
    }
}
