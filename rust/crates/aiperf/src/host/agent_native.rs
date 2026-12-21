// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf profile` live-agent workload as the shipped CLI composes it.
//!
//! `aiperf-workloads` owns the `agent` workload but cannot depend on the
//! binary's Docker agent environment. The CLI composition root bridges
//! the two: it registers the engine's [`AgentWorkloadFactoryV2`] with a
//! [`DockerAgentEnvironmentSource`] bound, so a run that opts into
//! `agent.environment.kind: docker` with `allow_docker: true`
//! gets one eval Docker factory per worker. No credential enters a profile
//! container: the sandbox runs with `--network none` and the run label only.
//! The Docker source is compiled only with this crate's `eval` feature.

#[cfg(feature = "eval")]
use std::rc::Rc;
use std::sync::Arc;
#[cfg(feature = "eval")]
use std::time::Duration;

#[cfg(feature = "eval")]
use aiperf_core::clock::Clock;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;
use aiperf_engine::kernel::run_requirements::{
    ValidatedTransportConfig, ValidatedWorkloadConfig, WorkloadRequirements,
};
use aiperf_engine::runtime::online_execution::AgentWorkloadFactoryV2;
use aiperf_engine::runtime::registry::{PreparedRunnerOperation, RunContext, WorkloadFactory};
#[cfg(feature = "eval")]
use aiperf_eval::docker::{DockerAgentEnvironmentFactory, DockerAgentEnvironmentFactoryConfig};
#[cfg(feature = "eval")]
use aiperf_workloads::agent::api::environment::{
    AgentEnvironmentFactory, AgentEnvironmentFactorySource, EnvironmentError,
};
use anyhow::Result;
use serde_json::value::RawValue;

use aiperf_engine::runtime::extensions::declaration::WorkloadFactoryBindings;

/// Bound on each sandbox create/start provider call while opening.
#[cfg(feature = "eval")]
const SANDBOX_OPEN_TIMEOUT: Duration = Duration::from_secs(120);
/// Bound on the container removal inside a sandbox close.
#[cfg(feature = "eval")]
const SANDBOX_CLOSE_TIMEOUT: Duration = Duration::from_secs(60);
/// The observation byte bound handed to each sandbox's tool dispatcher.
#[cfg(feature = "eval")]
const SANDBOX_OBSERVATION_BYTES: usize = 10_000;

/// The Docker environment source: one host-Docker-CLI agent environment factory
/// per worker, built on the worker's thread and clock.
#[cfg(feature = "eval")]
#[derive(Debug, Default)]
pub struct DockerAgentEnvironmentSource;

#[cfg(feature = "eval")]
impl AgentEnvironmentFactorySource for DockerAgentEnvironmentSource {
    fn build(
        &self,
        worker_id: &str,
        clock: &Rc<dyn Clock>,
    ) -> Result<Rc<dyn AgentEnvironmentFactory>, EnvironmentError> {
        let factory = DockerAgentEnvironmentFactory::cli(
            clock.clone(),
            DockerAgentEnvironmentFactoryConfig {
                worker_id: worker_id.to_owned(),
                open_timeout: SANDBOX_OPEN_TIMEOUT,
                close_timeout: SANDBOX_CLOSE_TIMEOUT,
                observation_bytes: SANDBOX_OBSERVATION_BYTES,
            },
        )?;
        Ok(Rc::new(factory))
    }
}

/// The CLI-composed `agent` workload: the runtime factory with the Docker
/// environment source bound. `NativeAIPerfRegistryFactory::build`
/// (`accuracy_native.rs`, the composition root both the parent and the
/// `--execute-v2` child build) applies the [`NativeAgentWorkloads`] bundle.
#[derive(Debug)]
struct NativeAgentWorkloadFactory(AgentWorkloadFactoryV2);

fn native_agent_workload_factory(
    bindings: &WorkloadFactoryBindings,
) -> Result<Arc<dyn WorkloadFactory>> {
    Ok(Arc::new(NativeAgentWorkloadFactory(
        AgentWorkloadFactoryV2::new(bindings.tokenizers(), bindings.agent_environment()),
    )))
}

aiperf_engine::register_workload!(
    aiperf_engine::runtime::extensions::declaration::WorkloadRegistration {
        bundle_type_id: crate::host::extensions::native_agent_workloads_bundle_type_id,
        origin: aiperf_workloads::scheduling::extensions::declaration::DeclarationOrigin {
            package: env!("CARGO_PKG_NAME"),
            version: env!("CARGO_PKG_VERSION"),
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: "NativeAgentWorkloadFactory",
        },
        id: "agent",
        register: |registry, bindings| {
            aiperf_engine::runtime::extensions::declaration::register_declared_workload(
                registry,
                "agent",
                native_agent_workload_factory(bindings)?,
            )
        },
    }
);

impl WorkloadFactory for NativeAgentWorkloadFactory {
    fn descriptor(&self) -> &'static WorkloadDescriptor {
        self.0.descriptor()
    }

    fn validate(&self, authored: &RawValue) -> Result<Box<dyn ValidatedWorkloadConfig>> {
        self.0.validate(authored)
    }

    fn requirements(&self, config: &dyn ValidatedWorkloadConfig) -> Result<WorkloadRequirements> {
        self.0.requirements(config)
    }

    fn validate_run(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<()> {
        self.0
            .validate_run(run, context, transport, workload, transport_id)
    }

    fn distributed_corpus_facts(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: &dyn ValidatedTransportConfig,
        workload: &dyn ValidatedWorkloadConfig,
        transport_id: &str,
    ) -> Result<Option<aiperf_engine::kernel::distributed_hooks::DistributedCorpusFacts>> {
        self.0
            .distributed_corpus_facts(run, context, transport, workload, transport_id)
    }

    fn prepare_with_context(
        &self,
        run: &BenchmarkRun,
        context: &RunContext,
        transport: Box<dyn ValidatedTransportConfig>,
        workload: Box<dyn ValidatedWorkloadConfig>,
        transport_id: &str,
    ) -> Result<Box<dyn PreparedRunnerOperation>> {
        self.0
            .prepare_with_context(run, context, transport, workload, transport_id)
    }
}
