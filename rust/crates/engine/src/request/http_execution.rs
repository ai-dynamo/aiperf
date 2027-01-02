// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native HTTP transport binding: executor factories, graph dispatchers and
//! run validation over the shared HTTP request sink.

use aiperf_core::config::model::BenchmarkRun;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use std::{collections::BTreeMap, rc::Rc, sync::Arc};
use url::Url;
use {
    crate::request::native_transport::NativeTransportExecution,
    crate::request::turn_execution::RequestExecutorFactory,
};

/// Native execution binding for the built-in `http` transport.
#[derive(Clone)]
pub struct HttpNativeExecution {
    executor: Arc<dyn RequestExecutorFactory>,
}

impl HttpNativeExecution {
    pub fn new(executor: Arc<dyn RequestExecutorFactory>) -> Self {
        Self { executor }
    }
}

impl NativeTransportExecution for HttpNativeExecution {
    fn executor_factory(&self) -> Arc<dyn RequestExecutorFactory> {
        self.executor.clone()
    }

    fn executor_factory_for_endpoint(
        &self,
        profile: Option<&aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2>,
    ) -> Arc<dyn RequestExecutorFactory> {
        profile.map_or_else(
            || self.executor_factory(),
            |profile| {
                Arc::new(
                    crate::request::turn_execution::ConfiguredHttpExecutionFactory::new(
                        self.executor.clone(),
                        profile.client.clone(),
                    ),
                )
            },
        )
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
        content_server_base: Option<std::sync::Arc<str>>,
        endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        self.build_graph_dispatcher_with_http_client(
            clock,
            run_origin_ns,
            urls,
            model,
            token_accounting,
            transport_policy,
            aiperf_core::transport_http_wire::config::ClientConfig::default(),
            content_server_base,
            endpoints,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_graph_dispatcher_with_http_client(
        &self,
        clock: Rc<dyn aiperf_core::clock::Clock>,
        run_origin_ns: i64,
        urls: &[String],
        model: &str,
        token_accounting: Option<
            aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
        >,
        transport_policy: crate::request::turn_execution::ExecutionTransportPolicy,
        http_client: aiperf_core::transport_http_wire::config::ClientConfig,
        content_server_base: Option<std::sync::Arc<str>>,
        endpoints: Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    ) -> Result<Rc<dyn aiperf_core::request_execution::dispatch::Dispatcher>> {
        // The request payload's only consumer is the raw artifact
        // (`CapturedHttpExchange`), so the handle is taken only under raw capture.
        let transport_config =
            graph_http_sink_config(&transport_policy, http_client, content_server_base);
        Ok(Rc::new(
            crate::transports::http::sink::TransportSink::new_multi_configured(
                clock,
                run_origin_ns,
                urls,
                model,
                transport_config,
            )?
            .with_prepared_endpoints(endpoints)
            .with_optional_token_accounting(token_accounting),
        ))
    }

    fn graph_transport_label(&self) -> &'static str {
        HTTP_GRAPH_TRANSPORT_LABEL
    }

    fn validate_run(
        &self,
        _run: &BenchmarkRun,
        profiles: &crate::request::native_transport::EndpointProfileSet<'_>,
    ) -> Result<()> {
        validate_online_run(profiles)
    }

    fn run_metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }
}

pub fn graph_http_sink_config(
    policy: &crate::request::turn_execution::ExecutionTransportPolicy,
    client: aiperf_core::transport_http_wire::config::ClientConfig,
    content_server_base: Option<std::sync::Arc<str>>,
) -> crate::transports::http::sink::TransportSinkConfig {
    let mut config = crate::request::turn_execution::http_sink_config_with_client(policy, client);
    config.content_server_base = content_server_base;
    config
}

/// Statically admit the endpoint profiles an HTTP-transport run will dial.
///
/// Every URL must carry an `http`/`https` scheme. This is the guard that keeps
/// `aiperf_core::transport_http_wire::transport::url::build_url`'s scheme fallback
/// unreachable for the endpoint profile's own URLs: that builder prepends
/// `http://` to any base that is not `http(s)://`, so an authored
/// `grpc://host:50051` would become the malformed — but still parseable, hence
/// silent — `http://grpc//host:50051`. A gRPC or WebSocket endpoint therefore
/// reaches its own transport or is refused here, never rewritten into a
/// nonsense HTTP URL. (Readiness, endpoint preflight, and the per-request
/// absolute endpoint target carry independent scheme guards of their own.)
pub fn validate_online_run(
    context: &crate::request::native_transport::EndpointProfileSet<'_>,
) -> Result<()> {
    context.default_endpoint_profile()?;
    for (profile_id, profile) in context.endpoint_profiles() {
        ensure!(
            !profile.config.urls.is_empty(),
            "endpoint profile {profile_id:?} has no URL"
        );
        for url in &profile.config.urls {
            let scheme = Url::parse(url)
                .with_context(|| format!("parsing endpoint profile {profile_id:?} URL"))?
                .scheme()
                .to_string();
            if matches!(scheme.as_str(), "grpc" | "grpcs") {
                bail!(
                    "http endpoint profile {profile_id:?} requires http:// or https:// URLs; for gRPC use aiperf profile --config <file.yaml> with benchmark.transport.type: grpc and a grpc:// or grpcs:// endpoint URL; see docs/rust/tutorials/grpc-transport.md"
                );
            }
            ensure!(
                matches!(scheme.as_str(), "http" | "https"),
                "http endpoint profile {profile_id:?} requires http:// or https:// URLs, got {url:?}"
            );
        }
    }
    Ok(())
}

/// Shared identity for the HTTP graph binding and its protocol admission check.
pub const HTTP_GRAPH_TRANSPORT_LABEL: &str = "http";

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::model::exchange::query::QueryParams;
    use aiperf_core::registry::EndpointId;

    fn profile_with_urls(urls: &[&str]) -> ValidatedEndpointProfileV2 {
        ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: EndpointId::new("chat").unwrap(),
            config: RawEndpointConfig {
                urls: urls.iter().map(|url| (*url).to_owned()).collect(),
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }
    }

    fn validate(urls: &[&str]) -> Result<()> {
        let profiles = [profile_with_urls(urls)];
        let indexes = BTreeMap::from([("default".to_owned(), 0_usize)]);
        let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::new().freeze();
        let view = crate::request::native_transport::EndpointProfileSet::new(
            &profiles, &indexes, &endpoints,
        );
        validate_online_run(&view)
    }

    /// The http transport refuses every scheme the URL builder would rewrite.
    ///
    /// `build_url` prepends `http://` to any base that is not `http(s)://`, so
    /// an endpoint URL of `grpc://gpu-host:50051` becomes a URL whose authority
    /// is the literal scheme text. That URL still parses, so nothing downstream
    /// would notice the corruption: the static refusal here is what keeps the
    /// rewrite unreachable for the endpoint profile's own URLs. (A per-request
    /// absolute target is guarded separately, at the HTTP binding.)
    #[test]
    fn http_transport_refuses_every_scheme_the_url_builder_would_rewrite() {
        for url in [
            "grpc://gpu-host:50051",
            "grpcs://gpu-host:50051",
            "ws://gpu-host:8000",
            "wss://gpu-host:8000",
        ] {
            // The hazard is real: the builder rewrites the base and the result
            // still parses, so the corruption would be silent.
            let rewritten = aiperf_core::transport_http_wire::transport::url::build_url(
                url,
                "",
                &QueryParams::new(),
            )
            .expect("the rewrite parses, which is what makes it silent");
            assert!(rewritten.starts_with("http://"), "{rewritten}");
            assert_ne!(
                url::Url::parse(&rewritten)
                    .expect("the rewritten URL parses")
                    .host_str(),
                Some("gpu-host"),
                "the rewrite must not preserve the authored host: {rewritten}"
            );

            // The guard fires first, so the rewrite is unreachable.
            let error = validate(&[url]).expect_err("a non-http scheme must be refused");
            assert!(
                error
                    .to_string()
                    .contains("requires http:// or https:// URLs"),
                "unexpected refusal for {url}: {error}"
            );
        }
    }

    /// The refusal is not over-broad: the transport's own schemes pass.
    #[test]
    fn http_transport_accepts_http_and_https_urls() {
        for url in ["http://gpu-host:8000", "https://gpu-host:8000/v1"] {
            validate(&[url]).unwrap_or_else(|error| panic!("{url} must be accepted: {error}"));
        }
    }
}
