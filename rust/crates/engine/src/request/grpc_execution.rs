// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-level validation and binding for the native gRPC transport.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::transport_http_wire::config::ClientConfig;
use anyhow::{Context, Result, ensure};
use url::Url;

use crate::request::grpc_turn_execution::GrpcExecutionFactory;
use crate::request::turn_execution::RequestExecutorFactory;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::ReadinessPolicy;
use aiperf_core::registry::EndpointId;
use {
    crate::request::native_transport::EndpointProfileSet,
    crate::request::native_transport::NativeTransportExecution,
};

/// Native execution binding for the built-in `grpc` transport.
///
/// Owns the gRPC executor, graph dispatcher, and binding-owned readiness path.
#[derive(Debug, Default)]
pub struct GrpcNativeExecution;

impl GrpcNativeExecution {
    /// Construct the stateless gRPC execution binding.
    pub fn new() -> Self {
        Self
    }
}

impl NativeTransportExecution for GrpcNativeExecution {
    fn executor_factory(&self) -> Arc<dyn RequestExecutorFactory> {
        Arc::new(GrpcExecutionFactory::new())
    }

    fn readiness_enabled(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn build_graph_dispatcher(
        &self,
        clock: Rc<dyn aiperf_core::clock::Clock>,
        run_origin_ns: i64,
        urls: &[String],
        model: &str,
        token_accounting: Option<
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
        >,
        transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        _content_server_base: Option<std::sync::Arc<str>>,
        endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        Ok(Rc::new(
            crate::request::grpc_turn_execution::grpc_sink_with_endpoints(
                clock,
                run_origin_ns,
                urls,
                model.to_string(),
                transport_policy,
                endpoints,
                token_accounting,
            )?,
        ))
    }

    fn graph_grpc_capture_policy(
        &self,
        raw_enabled: bool,
    ) -> Option<aiperf_core::endpoints::RawCapturePolicy> {
        Some(aiperf_core::endpoints::RawCapturePolicy::from(raw_enabled))
    }
    fn graph_transport_label(&self) -> &'static str {
        "grpc"
    }

    fn validate_run(&self, run: &BenchmarkRun, context: &EndpointProfileSet<'_>) -> Result<()> {
        validate_grpc_run(run, context)
    }

    fn run_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("transport".to_owned(), "grpc".to_owned())])
    }
}

/// Validate the gRPC-specific endpoint policy for one authored run.
///
/// Requires gRPC bindings and schemes and shared routing policy.
pub fn validate_grpc_run(run: &BenchmarkRun, context: &EndpointProfileSet<'_>) -> Result<()> {
    ensure!(
        !aiperf_workloads::input::execution_input::has_enabled_telemetry_sidecar_policy(run),
        "grpc execution does not support enabled telemetry sidecar policies"
    );
    let default = context.default_endpoint_profile()?;
    let default_http_client = ClientConfig::default();

    for (profile_id, profile) in context.endpoint_profiles() {
        ensure!(
            !profile.config.urls.is_empty(),
            "endpoint profile {profile_id:?} has no gRPC URL"
        );
        let schemes = profile
            .config
            .urls
            .iter()
            .map(|url| {
                let parsed = Url::parse(url)
                    .with_context(|| format!("parsing endpoint profile {profile_id:?} URL"))?;
                let scheme = parsed.scheme().to_ascii_lowercase();
                ensure!(
                    matches!(scheme.as_str(), "grpc" | "grpcs"),
                    "grpc endpoint profile {profile_id:?} requires grpc:// or grpcs:// URLs, got {url:?}"
                );
                Ok(scheme)
            })
            .collect::<Result<BTreeSet<_>>>()?;
        ensure!(
            schemes.len() == 1,
            "endpoint profile {profile_id:?} mixes grpc:// and grpcs:// URLs"
        );
        // `ssl_verify` is intentionally NOT part of this guard: it is honored by
        // the gRPC TLS builder (grpcs cert verification toggle), so an authored
        // `ssl_verify=false` is supported rather than rejected as HTTP-specific.
        ensure!(
            profile.client.http_version == default_http_client.http_version
                && profile.client.keepalive_ns == default_http_client.keepalive_ns
                && profile.client.max_connections_per_origin
                    == default_http_client.max_connections_per_origin,
            "endpoint profile {profile_id:?} authors HTTP-specific client policy unsupported by grpc"
        );
        // Every selected profile must own a byte-native gRPC operation. The
        // capability is fail-closed and dialect-owned, so a transport/profile
        // pair that cannot dispatch over gRPC — for example the HTTP/JSON
        // `kserve_v1_predict` `instances`/`predictions` dialect — is refused
        // here, before the run starts, rather than starting and failing every
        // dispatch late in protobuf decoding.
        let endpoint = context
            .endpoint_registry()
            .prepare(&profile.endpoint_id, profile.config.clone())
            .with_context(|| format!("preparing gRPC endpoint profile {profile_id:?}"))?;
        ensure!(
            endpoint.supports_grpc_operation(),
            "gRPC endpoint profile {profile_id:?} selects {:?}, which does not own a byte-native gRPC operation; \
             use transport `http`, or a gRPC-capable endpoint (see docs/rust/tutorials/grpc-transport.md)",
            endpoint.descriptor().id
        );
        if profile.endpoint_id.as_str() == "vllm_grpc_generate"
            && profile.config.wait_for_model_timeout > 0.0
        {
            let models = run.cfg.models.as_ref().ok_or_else(|| {
                anyhow::anyhow!("native vLLM control preflight requires run.cfg.models")
            })?;
            ensure!(
                !models.items.is_empty(),
                "native vLLM control preflight requires at least one configured model"
            );
        } else if profile.config.wait_for_model_timeout > 0.0 {
            let models = run
                .cfg
                .models
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("endpoint readiness requires run.cfg.models"))?;
            for model in &models.items {
                validate_grpc_readiness_policy(
                    profile_id,
                    &profile.endpoint_id,
                    endpoint.readiness_policy(&model.name)?,
                )?;
            }
        }
        // The prepared execution factory has one transport policy, so secondary
        // profiles must match the default rather than silently diverge.
        ensure!(
            profile.config.urls == default.config.urls,
            "grpc requires every endpoint profile to share the default profile URL list"
        );
        ensure!(
            profile.connection_reuse == default.connection_reuse,
            "grpc requires one connection_reuse policy across endpoint profiles"
        );
        ensure!(
            profile.session_header == default.session_header,
            "grpc requires one session_header across endpoint profiles"
        );
        ensure!(
            profile.config.timeout_seconds == default.config.timeout_seconds,
            "grpc requires one request timeout across endpoint profiles"
        );
        ensure!(
            shares_grpc_dial_settings(&default.client, &profile.client),
            "grpc requires one resolved UDS/proxy policy across endpoint profiles"
        );
    }
    Ok(())
}

fn validate_grpc_readiness_policy(
    profile_id: &str,
    endpoint_id: &EndpointId,
    policy: ReadinessPolicy,
) -> Result<()> {
    ensure!(
        matches!(policy, ReadinessPolicy::Grpc(_)),
        "grpc endpoint profile {profile_id:?} endpoint {endpoint_id:?} requires an endpoint-owned byte-native gRPC readiness policy"
    );
    Ok(())
}

fn shares_grpc_dial_settings(default: &ClientConfig, profile: &ClientConfig) -> bool {
    default.uds_path == profile.uds_path && default.proxy == profile.proxy
}

#[cfg(test)]
mod tests;
