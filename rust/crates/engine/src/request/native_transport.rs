// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The execution binding a validated native transport (`http`, `grpc`,
//! `dry_run`, `websocket`) hands the scheduled and graph workloads.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use anyhow::Result;
use std::{collections::BTreeMap, sync::Arc};

/// Execution binding produced by a validated *native* transport — one that
/// drives the `RequestExecutor` seam (`http`, `grpc`, `dry_run`, and
/// `websocket` under its feature).
///
/// The scheduled and graph workloads resolve one of these and drive the entire
/// native runtime (pacing, admission, phase orchestration, metrics, export)
/// through it. Built-in variants resolve through the exhaustive `match` in
/// `resolve_native_execution`; the `Plugin` variant invokes this trait on its
/// exact frozen-registry factory. A transport whose execution mode is not the
/// `RequestExecutor` seam (a plugin alternate) resolves to
/// `None`, and its feature-gated variants carry explicit rejection arms naming
/// the missing build feature.
pub trait NativeTransportExecution: Send + Sync {
    /// Turn-placement factory this transport drives below the shared dispatcher.
    fn executor_factory(&self) -> Arc<dyn crate::request::turn_execution::RequestExecutorFactory>;

    /// Bind a resolved endpoint profile's transport-local settings at the
    /// protocol boundary. The shared executor config remains transport-neutral.
    fn executor_factory_for_endpoint(
        &self,
        _profile: Option<&ValidatedEndpointProfileV2>,
    ) -> Arc<dyn crate::request::turn_execution::RequestExecutorFactory> {
        self.executor_factory()
    }

    /// Transport-selected lowering while the dataset segment store is available.
    fn request_materializer(&self) -> Arc<dyn aiperf_workloads::dataset::RequestMaterializer> {
        Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer)
    }

    /// Whether endpoint-owned readiness probes run before profiling. HTTP and
    /// gRPC poll their native control paths; `websocket` and `dry_run` skip it.
    fn readiness_enabled(&self) -> bool;

    /// Whether this transport dials endpoint URLs. `http`/`grpc`/`websocket`
    /// require at least one endpoint URL; `dry_run` fabricates every outcome
    /// from its analytic model and never opens a connection, so `validate_plan`
    /// waives its URL requirement for it. The wire-level validators key the
    /// same exemption on the run's transport (`validate_endpoint_profiles_v2`,
    /// `lower_server_metrics`); the keyings must agree.
    fn requires_endpoint_urls(&self) -> bool {
        true
    }

    /// Whether this transport drives the run on a virtual `SimClock` (idle-pumped
    /// deterministic virtual time) rather than the real wall clock. The single
    /// native driver layer reads this to construct the clock — and thereby select
    /// the reactor discipline ([`aiperf_core::clock::Clock::drive`]),
    /// graph placement, and worker count. Default real; only the `dry_run`
    /// transport with `clock: sim` overrides it.
    fn uses_virtual_clock(&self) -> bool {
        false
    }

    /// Build one graph endpoint profile's dispatcher for this transport, or
    /// return an error when it does not (yet) drive the whole-trace graph
    /// workload. The graph runtime dispatches over the returned
    /// `Rc<dyn Dispatcher>` and never matches on a transport kind — adding a
    /// transport is implementing this method, nothing else.
    #[allow(clippy::too_many_arguments)]
    fn build_graph_dispatcher(
        &self,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
        run_origin_ns: i64,
        urls: &[String],
        model: &str,
        token_accounting: Option<
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
        >,
        transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        content_server_base: Option<std::sync::Arc<str>>,
        endpoints: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<std::rc::Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>>;

    /// Bind a resolved HTTP-local client only at the transport boundary.
    #[allow(clippy::too_many_arguments)]
    fn build_graph_dispatcher_with_http_client(
        &self,
        clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
        run_origin_ns: i64,
        urls: &[String],
        model: &str,
        token_accounting: Option<
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
        >,
        transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        _http_client: aiperf_core::transport_http_wire::config::ClientConfig,
        content_server_base: Option<std::sync::Arc<str>>,
        endpoints: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<std::rc::Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        self.build_graph_dispatcher(
            clock,
            run_origin_ns,
            urls,
            model,
            token_accounting,
            transport_policy,
            content_server_base,
            endpoints,
        )
    }

    /// Human-readable transport label used in graph tracing/diagnostics.
    fn graph_grpc_capture_policy(
        &self,
        raw_enabled: bool,
    ) -> Option<aiperf_core::endpoints::RawCapturePolicy> {
        let _ = raw_enabled;
        None
    }
    fn graph_transport_label(&self) -> &'static str {
        "unknown"
    }

    /// Resolve an optional logical worker width from the authored physical width.
    fn virtual_worker_width(&self, _authored_workers: usize) -> Option<usize> {
        None
    }

    /// Transport-specific run-level validation (endpoint URL schemes, server
    /// reachability policy, …), performed after component configs decode.
    fn validate_run(&self, run: &BenchmarkRun, profiles: &EndpointProfileSet<'_>) -> Result<()>;

    /// Additive transport run metadata stamped onto the terminal response.
    fn run_metadata(&self) -> BTreeMap<String, String>;
}

/// The validated endpoint profiles of one run plus the endpoint registry they
/// resolve against: everything a native transport reads to validate a run.
#[derive(Clone, Copy)]
pub struct EndpointProfileSet<'a> {
    profiles: &'a [ValidatedEndpointProfileV2],
    indexes: &'a BTreeMap<String, usize>,
    endpoints: &'a aiperf_core::endpoints::EndpointRegistry,
}

impl<'a> EndpointProfileSet<'a> {
    /// View `profiles` (indexed by profile id through `indexes`) over `endpoints`.
    #[must_use]
    pub fn new(
        profiles: &'a [ValidatedEndpointProfileV2],
        indexes: &'a BTreeMap<String, usize>,
        endpoints: &'a aiperf_core::endpoints::EndpointRegistry,
    ) -> Self {
        Self {
            profiles,
            indexes,
            endpoints,
        }
    }

    /// Resolve one validated profile by id.
    pub fn endpoint_profile(&self, profile_id: &str) -> Result<&'a ValidatedEndpointProfileV2> {
        self.indexes
            .get(profile_id)
            .and_then(|index| self.profiles.get(*index))
            .filter(|profile| profile.profile_id == profile_id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "endpoint profile {profile_id:?} is not defined; available: {}",
                    self.profiles
                        .iter()
                        .map(|profile| profile.profile_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }

    /// The `default` profile every run must define.
    pub fn default_endpoint_profile(&self) -> Result<&'a ValidatedEndpointProfileV2> {
        self.endpoint_profile("default")
    }

    /// Iterate profiles in authored order.
    pub fn endpoint_profiles(
        &self,
    ) -> impl ExactSizeIterator<Item = (&'a str, &'a ValidatedEndpointProfileV2)> + 'a {
        self.profiles
            .iter()
            .map(|profile| (profile.profile_id.as_str(), profile))
    }

    /// The frozen endpoint registry the profiles resolve against.
    #[must_use]
    pub fn endpoint_registry(&self) -> &'a aiperf_core::endpoints::EndpointRegistry {
        self.endpoints
    }
}

#[cfg(test)]
mod tests;
