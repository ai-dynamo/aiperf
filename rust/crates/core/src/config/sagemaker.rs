// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SageMaker transport derivation and validation messages.
//!
//! Ports the oracle's `_apply_sagemaker_before_validation` /
//! `_derive_sagemaker_settings` (pinned ai-dynamo/aiperf @ 80662af4). The CLI's
//! canonical-plan materialization owns
//! the mutation (transport fill, URL derivation, auth fill); this module owns
//! the shared messages and the derivation math so the CLI fold and the typed
//! validation layer cannot drift.

use anyhow::{Result, bail};

use crate::model::exchange::endpoint::EndpointAuthType;
use crate::model::exchange::endpoint::SageMakerRouting;

use crate::config::aws_regions::{dns_suffix, is_region_id};
use crate::config::model::endpoint::Endpoint;
use crate::config::model::transport::Transport;

/// The SageMaker transport with nothing to put in its request path (raised
/// from both the pre- and post-validation paths, so a YAML input without
/// `urls` names the same missing flag the CLI path does).
pub const MISSING_ENDPOINT_NAME: &str = "The SageMaker transport requires --sagemaker-endpoint-name (or an explicit --endpoint path to use instead); without it the request path would be /endpoints//invocations.";

/// A SageMaker endpoint with no region to derive its host and scope from.
pub const MISSING_REGION: &str = "SageMaker endpoints require --aws-region: it selects both the runtime hostname and the SigV4 credential scope, and there is no safe default to guess.";

/// The readiness probe only knows OpenAI routes; under SageMaker it would
/// sign and send a request to a route the endpoint does not serve.
pub const READINESS_UNSUPPORTED: &str = "--wait-for-model-timeout is not supported with the SageMaker transport: the readiness probe targets OpenAI routes such as /v1/models, but a SageMaker endpoint serves only /endpoints/{name}/invocations. Drop --wait-for-model-timeout.";

/// The oracle's transport-conflict message (`{transport}` is the explicitly
/// authored value's canonical id).
pub fn transport_conflict(transport_id: &str) -> String {
    format!(
        "--sagemaker-endpoint-name selects the SageMaker transport, but --transport \
         {transport_id} was set explicitly. Drop --transport to benchmark the SageMaker \
         endpoint, or drop --sagemaker-endpoint-name to use {transport_id} against --url."
    )
}

/// The oracle's region-shape message; `{region!r}` is a Python repr, so the
/// value is single-quoted.
pub fn region_shape_error(region: &str) -> String {
    let quoted = crate::cpython_compat::repr::python_repr_str(region);
    format!(
        "--aws-region {quoted} is not an AWS region id such as us-west-2. It becomes \
         part of the derived SageMaker hostname, so anything else could send signed \
         requests to a host outside AWS. To use a custom host, pass it with --url."
    )
}

/// The endpoint's SageMaker endpoint name, when set non-empty.
pub fn endpoint_name(endpoint: &Endpoint) -> Option<&str> {
    endpoint
        .sagemaker
        .as_ref()
        .and_then(|routing| routing.endpoint_name.as_deref())
        .filter(|name| !name.is_empty())
}

/// The oracle's orphaned-routing message (flag order: target-model,
/// inference-component-name, target-variant). `transport` is the explicitly
/// authored transport's canonical id; `None` renders "the http transport".
pub fn orphaned_routing_error(endpoint: &Endpoint, transport: Option<&str>) -> Option<String> {
    let routing = endpoint.sagemaker.as_ref()?;
    // The oracle tests truthiness (`if getattr(sagemaker, field)`): an
    // explicitly authored empty string authors the flag but is not one.
    let mut flags = Vec::new();
    if routing
        .target_model
        .as_deref()
        .is_some_and(|v| !v.is_empty())
    {
        flags.push("--sagemaker-target-model");
    }
    if routing
        .inference_component_name
        .as_deref()
        .is_some_and(|v| !v.is_empty())
    {
        flags.push("--sagemaker-inference-component-name");
    }
    if routing
        .target_variant
        .as_deref()
        .is_some_and(|v| !v.is_empty())
    {
        flags.push("--sagemaker-target-variant");
    }
    if flags.is_empty() {
        return None;
    }
    let selected = match transport {
        Some(id) => format!("--transport {id}"),
        None => "the http transport".to_owned(),
    };
    Some(format!(
        "SageMaker routing options require the SageMaker transport, but {selected} is \
         selected and would silently ignore {}. Set --sagemaker-endpoint-name (or \
         --transport sagemaker), or drop those flags.",
        flags.join(", ")
    ))
}

/// The derived runtime base URL for a region: region shape first (it lands
/// between two DNS labels, so anything else could redirect signed requests),
/// then the partition's DNS suffix. The region keeps its original casing in
/// the host (oracle behavior; the suffix match lowercases a copy).
pub fn derive_runtime_url(region: &str) -> Result<String> {
    if !is_region_id(region) {
        bail!("{}", region_shape_error(region));
    }
    Ok(format!(
        "https://runtime.sagemaker.{region}.{}",
        dns_suffix(region)
    ))
}

/// Provenance the materialize layer supplies: which values were authored
/// versus filled from a default. The derivation replaces defaults but never
/// an authored value (oracle: "anything the user set explicitly wins").
pub struct SageMakerDerivation {
    /// `benchmark.transport` was explicitly authored (CLI `--transport`,
    /// YAML `benchmark.transport`, or the routed `endpoint.transport` leaf).
    pub transport_explicit: bool,
    /// `endpoint.urls` was explicitly authored on any surface, so the
    /// derivation must not replace it with the derived runtime host.
    pub urls_authored: bool,
}

/// Everything `--sagemaker-endpoint-name` (or an explicit
/// `transport: sagemaker`) implies, applied to the materialized typed
/// configuration in the oracle's error precedence
/// (`_apply_sagemaker_before_validation` then
/// `_derive_sagemaker_settings`, the pinned oracle @ 80662af4):
///
/// 1. A set endpoint name conflicts with an explicitly authored non-sagemaker
///    transport, and otherwise fills the transport; with no authored URLs it
///    then requires the region and derives the runtime host.
/// 2. The sagemaker transport without a name or an explicit `--endpoint`
///    path fails with the missing-name message.
/// 3. Any other transport with orphaned routing flags fails; a no-op section
///    under another transport is normalized away.
/// 4. On the sagemaker transport the readiness probe is rejected, the auth
///    type defaults to SigV4, and the region is required even with an
///    authored URL (it selects the SigV4 credential scope).
///
/// After this runs, `endpoint.sagemaker.is_some()` exactly when the run is on
/// the SageMaker transport, so the endpoint binding and the HTTP wire layer
/// key every SageMaker behavior off the one carrier.
pub fn apply_sagemaker_derivation(
    endpoint: &mut Endpoint,
    transport: &mut Transport,
    provenance: SageMakerDerivation,
) -> Result<()> {
    if endpoint_name(endpoint).is_some() {
        if provenance.transport_explicit && !transport.is_sagemaker() {
            bail!("{}", transport_conflict(transport.canonical_id()));
        }
        if !provenance.transport_explicit {
            *transport = Transport::SageMaker;
        }
        if !provenance.urls_authored {
            let region = endpoint
                .aws_region
                .as_deref()
                .filter(|region| !region.is_empty());
            let Some(region) = region else {
                bail!("{MISSING_REGION}");
            };
            endpoint.urls = vec![derive_runtime_url(region)?];
        }
    } else if transport.is_sagemaker() && endpoint.path.is_none() {
        bail!("{MISSING_ENDPOINT_NAME}");
    }
    if !transport.is_sagemaker() {
        let authored_id = provenance
            .transport_explicit
            .then(|| transport.canonical_id());
        if let Some(message) = orphaned_routing_error(endpoint, authored_id) {
            bail!("{message}");
        }
        // A section carrying no usable routing (for example YAML
        // `sagemaker: {}`) is the oracle's all-None SageMakerConfig: a no-op.
        // Normalize it away so section presence stays the exact
        // transport-is-sagemaker signal the binding layers key on.
        endpoint.sagemaker = None;
        return Ok(());
    }
    if endpoint.sagemaker.is_none() {
        endpoint.sagemaker = Some(SageMakerRouting::default());
    }
    if endpoint.wait_for_model_timeout > 0.0 {
        bail!("{READINESS_UNSUPPORTED}");
    }
    if endpoint.auth_type.is_none() {
        endpoint.auth_type = Some(EndpointAuthType::Sigv4);
    }
    if endpoint.aws_region.as_deref().is_none_or(str::is_empty) {
        bail!("{MISSING_REGION}");
    }
    // The control hooks target plain-HTTP control planes; under the SageMaker
    // transport they would sign and POST to routes the endpoint does not
    // serve (the oracle's `_validate_control_hooks_require_http`).
    if endpoint.reset_kv_cache.is_some() || endpoint.server_profiler.is_some() {
        bail!(
            "endpoint.reset_kv_cache and endpoint.server_profiler require HTTP transport; \
             unsupported transport 'sagemaker'"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_the_runtime_url_per_partition() {
        assert_eq!(
            derive_runtime_url("us-west-2").unwrap(),
            "https://runtime.sagemaker.us-west-2.amazonaws.com"
        );
        assert_eq!(
            derive_runtime_url("cn-north-1").unwrap(),
            "https://runtime.sagemaker.cn-north-1.amazonaws.com.cn"
        );
        assert_eq!(
            derive_runtime_url("eu-isoe-west-1").unwrap(),
            "https://runtime.sagemaker.eu-isoe-west-1.cloud.adc-e.uk"
        );
        // The region keeps its original casing in the derived host.
        assert_eq!(
            derive_runtime_url("US-WEST-2").unwrap(),
            "https://runtime.sagemaker.US-WEST-2.amazonaws.com"
        );
    }

    #[test]
    fn rejects_non_region_shapes_with_the_oracle_message() {
        let error = derive_runtime_url("not-a-region").unwrap_err();
        assert_eq!(
            error.to_string(),
            "--aws-region 'not-a-region' is not an AWS region id such as us-west-2. It \
             becomes part of the derived SageMaker hostname, so anything else could send \
             signed requests to a host outside AWS. To use a custom host, pass it with --url."
        );
    }
}
