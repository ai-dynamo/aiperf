// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin native integration access to the actual endpoint and WebSocket owners.

use super::*;

/// Opaque policy parsed by the production endpoint owner.
#[derive(Clone, Copy)]
pub struct EndpointProbePolicyForProbe(EndpointProbePolicy);

impl EndpointProbePolicyForProbe {
    /// Applies the actual numeric bounds and redacted diagnostics.
    pub fn from_values(
        timeout: Option<&str>,
        trials: Option<&str>,
        delay: Option<&str>,
    ) -> Result<Self> {
        EndpointProbePolicy::from_values(timeout, trials, delay).map(Self)
    }
}

/// Endpoint observations, without any credential or runtime authority.
pub struct EndpointObservation {
    /// Whether the endpoint check ran.
    pub checked: bool,
    /// Whether HTTP probing succeeded.
    pub reachable: bool,
    /// Whether address resolution failed.
    pub dns_failed: bool,
}

fn observation(probe: PrivateEndpointProbe) -> EndpointObservation {
    EndpointObservation {
        checked: probe.checked,
        reachable: probe.reachable,
        dns_failed: probe.dns_failed,
    }
}

/// Drives the original bounded resolver with caller-owned resolution work.
pub async fn resolve_endpoint_with_retry<T, F, Fut>(
    policy: EndpointProbePolicyForProbe,
    resolve: F,
) -> Option<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Option<T>>,
{
    super::resolve_endpoint_with_retry(policy.0, resolve).await
}

/// Runs the original runtime construction and bounded blocking-pool teardown.
pub fn run_private_endpoint_probe(
    probe: impl std::future::Future<Output = EndpointObservation>,
) -> Result<EndpointObservation> {
    super::run_private_endpoint_probe(async {
        let probe = probe.await;
        PrivateEndpointProbe {
            checked: probe.checked,
            reachable: probe.reachable,
            dns_failed: probe.dns_failed,
        }
    })
    .map(observation)
}

/// Invokes the original DNS-pinned and proxy-aware HTTP probe under the
/// default verifying policy of an endpoint that authors no TLS material.
pub async fn private_http_endpoint_probe(
    url: &reqwest::Url,
    policy: EndpointProbePolicyForProbe,
) -> EndpointObservation {
    observation(
        super::private_http_endpoint_probe(
            url,
            policy.0,
            EndpointProbeTls::Native { ssl_verify: true },
        )
        .await,
    )
}

/// Formats fixture responses through the original JSON response owner.
pub fn json_response(status: StatusCode, value: serde_json::Value) -> Response<ResultsBody> {
    super::json_response(status, value)
}

/// Uses the actual upgrade, controller URL validation, and bidirectional bridge.
/// Only the controller lookup inputs come from the caller, rather than an SDK query.
pub async fn results_websocket(
    request: Request<hyper::body::Incoming>,
    job: serde_json::Value,
    endpoint: Option<String>,
) -> Response<ResultsBody> {
    super::results_websocket_with_resolver(request, move |path| {
        // The resolver is `Fn`, so the captures are cloned per call rather
        // than moved out of the closure.
        let job = job.clone();
        let endpoint = endpoint.clone();
        async move {
            let url = super::controller_ws_url_from_job(&path, &job, endpoint.as_deref())?;
            Ok((url, super::job_run_epoch(&job)))
        }
    })
    .await
}
