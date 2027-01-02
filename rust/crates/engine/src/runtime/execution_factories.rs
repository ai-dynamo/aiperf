// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen execution-placement composition for one runner process.
//!
//! The aggregate is intentionally a value, not a mode enum: every replaceable
//! member is an object-safe trait, keeping placement and readiness independent
//! from pair selection, scheduling, metrics, and reporting.

use std::fmt;
use std::sync::Arc;

use crate::endpoint_control::{
    EndpointControlHttpProviderFactory, NativeEndpointControlHttpProviderFactory,
};
use crate::readiness::{
    NativeReadinessPlanFactory, NativeReadinessTransportFactory, OnlineReadinessPlanFactory,
    ReadinessTransportFactory,
};
use aiperf_workloads::graph::driver::TraceDriverError;
use aiperf_workloads::graph::tools::TraceProgramDriverFactory;
use {
    crate::graph::execution::GraphPlacementFactory,
    crate::graph::execution::NativeRunnerGraphPlacementFactory,
};
use {
    crate::request::turn_execution::HttpExecutionFactory,
    crate::request::turn_execution::RequestExecutorFactory,
};

/// Exact execution-factory universe retained from coordinator construction.
///
/// This holds only the seams shared across native transports: the base HTTP
/// turn-placement factory (the primary injectable placement seam), graph
/// placement, readiness, and the isolated endpoint-control HTTP provider. A
/// transport's own turn-placement — the gRPC Tonic backend, the `dry_run` fake
/// leaf — is owned by its [`NativeTransportExecution`] binding, not named here,
/// so a transport is added by registering it, never by growing this struct.
///
/// [`NativeTransportExecution`]: crate::runtime::registry::NativeTransportExecution
#[derive(Clone)]
pub struct ExecutionFactories {
    http: Arc<dyn RequestExecutorFactory>,
    graph: Arc<dyn GraphPlacementFactory>,
    trace_driver: Arc<dyn TraceProgramDriverFactory>,
    readiness_plans: Arc<dyn OnlineReadinessPlanFactory>,
    readiness_transport: Arc<dyn ReadinessTransportFactory>,
    endpoint_control_http: Arc<dyn EndpointControlHttpProviderFactory>,
}

impl ExecutionFactories {
    /// Compose one frozen set of independently replaceable execution seams.
    pub fn new(
        http: Arc<dyn RequestExecutorFactory>,
        graph: Arc<dyn GraphPlacementFactory>,
        readiness_plans: Arc<dyn OnlineReadinessPlanFactory>,
        readiness_transport: Arc<dyn ReadinessTransportFactory>,
        endpoint_control_http: Arc<dyn EndpointControlHttpProviderFactory>,
    ) -> Self {
        Self {
            http,
            graph,
            trace_driver: Arc::new(crate::graph::execution::RegisteredTraceProgramDrivers::stock()),
            readiness_plans,
            readiness_transport,
            endpoint_control_http,
        }
    }

    /// Borrow the HTTP turn-placement factory used below the one dispatcher.
    pub fn http(&self) -> &dyn RequestExecutorFactory {
        self.http.as_ref()
    }

    /// Retain the HTTP turn-placement factory in a prepared operation.
    pub fn http_handle(&self) -> Arc<dyn RequestExecutorFactory> {
        self.http.clone()
    }

    /// Borrow the whole-trace graph-placement factory.
    pub fn graph(&self) -> &dyn GraphPlacementFactory {
        self.graph.as_ref()
    }

    /// Retain the whole-trace graph-placement factory in a prepared operation.
    pub fn graph_handle(&self) -> Arc<dyn GraphPlacementFactory> {
        self.graph.clone()
    }

    /// Borrow the frozen trace-driver registry used for capability preflight.
    pub fn trace_driver(&self) -> &dyn TraceProgramDriverFactory {
        self.trace_driver.as_ref()
    }

    /// Retain the frozen trace-driver registry in a prepared graph operation.
    pub fn trace_driver_handle(&self) -> Arc<dyn TraceProgramDriverFactory> {
        self.trace_driver.clone()
    }

    /// Borrow the side-effect-free readiness-plan factory.
    pub fn readiness_plans(&self) -> &dyn OnlineReadinessPlanFactory {
        self.readiness_plans.as_ref()
    }

    /// Borrow the readiness control-transport factory.
    pub fn readiness_transport(&self) -> &dyn ReadinessTransportFactory {
        self.readiness_transport.as_ref()
    }

    /// Borrow the factory for run-local, inference-isolated control handles.
    pub fn endpoint_control_http(&self) -> &dyn EndpointControlHttpProviderFactory {
        self.endpoint_control_http.as_ref()
    }

    /// Retain the factory for run-local, inference-isolated control handles.
    pub fn endpoint_control_http_handle(&self) -> Arc<dyn EndpointControlHttpProviderFactory> {
        self.endpoint_control_http.clone()
    }
}

impl fmt::Debug for ExecutionFactories {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExecutionFactories")
            .finish_non_exhaustive()
    }
}

/// Compose the stock in-process HTTP, graph, and readiness implementations.
///
/// gRPC and `dry_run` turn placement are not composed here: each is owned by its
/// transport's [`NativeTransportExecution`] binding, resolved from the registry
/// at prepare time.
///
/// [`NativeTransportExecution`]: crate::runtime::registry::NativeTransportExecution
pub fn native_execution_factories() -> ExecutionFactories {
    ExecutionFactories::new(
        Arc::new(HttpExecutionFactory),
        Arc::new(NativeRunnerGraphPlacementFactory),
        Arc::new(NativeReadinessPlanFactory),
        Arc::new(NativeReadinessTransportFactory),
        Arc::new(NativeEndpointControlHttpProviderFactory::default()),
    )
}

/// Compose the stock execution factories with one additional named trace-program
/// driver. Applications may extend the frozen driver set without making
/// `aiperf-engine` depend on their source-family implementation.
pub fn native_execution_factories_with_extra_trace_program_driver(
    name: &str,
    factory: Arc<dyn TraceProgramDriverFactory>,
) -> Result<ExecutionFactories, TraceDriverError> {
    let mut drivers = crate::graph::execution::RegisteredTraceProgramDrivers::stock();
    drivers.insert(name, factory)?;
    Ok(ExecutionFactories {
        trace_driver: Arc::new(drivers),
        ..native_execution_factories()
    })
}

#[cfg(test)]
mod tests {
    use aiperf_core::model::graph::driver::TraceDriverSpec;
    use aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory;

    use super::*;

    #[test]
    fn extra_driver_registration_keeps_stock_drivers_and_refuses_collisions() {
        let factories = native_execution_factories_with_extra_trace_program_driver(
            "custom_static",
            Arc::new(StaticGraphTraceProgramDriverFactory),
        )
        .unwrap();
        assert!(
            factories
                .trace_driver()
                .capabilities(&TraceDriverSpec::static_graph())
                .is_ok()
        );
        assert!(
            factories
                .trace_driver()
                .capabilities(&TraceDriverSpec::recorded_replay())
                .is_ok()
        );
        assert!(
            native_execution_factories_with_extra_trace_program_driver(
                "static_graph",
                Arc::new(StaticGraphTraceProgramDriverFactory),
            )
            .is_err()
        );
    }

    #[test]
    fn retains_injected_endpoint_control_factory() {
        let endpoint_control_http: Arc<dyn EndpointControlHttpProviderFactory> =
            Arc::new(NativeEndpointControlHttpProviderFactory::default());
        let execution_factories = ExecutionFactories::new(
            Arc::new(HttpExecutionFactory),
            Arc::new(NativeRunnerGraphPlacementFactory),
            Arc::new(NativeReadinessPlanFactory),
            Arc::new(NativeReadinessTransportFactory),
            endpoint_control_http.clone(),
        );

        assert!(Arc::ptr_eq(
            &endpoint_control_http,
            &execution_factories.endpoint_control_http_handle()
        ));
    }
}
