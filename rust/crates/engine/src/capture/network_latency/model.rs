// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed probe records and aggregate result shapes.

use std::collections::BTreeMap;

use serde::Serialize;

/// A unique TCP target derived from the first endpoint URL for one host/port.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NetworkLatencyTarget {
    /// Credential-redacted endpoint URL retained in compatibility artifacts.
    pub target_url: String,
    /// Parsed hostname used for DNS and TCP connect.
    pub target_host: String,
    /// Parsed or scheme-defaulted TCP port.
    pub target_port: u16,
}

impl NetworkLatencyTarget {
    /// Parse an endpoint using the compatibility scheme and default-port rules.
    ///
    /// Sources without a host, such as Unix-domain socket URLs, return `None`
    /// and are not probe targets.
    pub fn from_endpoint_url(
        endpoint_url: &str,
    ) -> Result<Option<Self>, NetworkLatencyTargetParseError> {
        if endpoint_url.starts_with("unix:") {
            return Ok(None);
        }
        let parse_url = if endpoint_url.contains("://") {
            endpoint_url.to_string()
        } else {
            format!("http://{endpoint_url}")
        };
        let parsed =
            url::Url::parse(&parse_url).map_err(|source| NetworkLatencyTargetParseError {
                endpoint_url: endpoint_url.to_string(),
                message: source.to_string(),
            })?;
        let Some(host) = parsed.host_str() else {
            return Ok(None);
        };
        let port = parsed.port().unwrap_or_else(|| match parsed.scheme() {
            "https" => 443,
            _ => 80,
        });
        Ok(Some(Self {
            target_url: aiperf_core::model::exchange::redact::redact_url(endpoint_url),
            // `Url::host_str` spells an IPv6 literal as an RFC 3986 authority
            // (`[::1]`); the artifact names a host, so it carries the bare
            // address (the oracle's `urlparse(...).hostname`).
            target_host: aiperf_core::fsio::net::strip_ip_literal_brackets(host).to_string(),
            target_port: port,
        }))
    }

    /// Stable deduplication key; see [`target_key`].
    pub fn key(&self) -> String {
        target_key(&self.target_host, self.target_port)
    }
}

/// The stable `host:port` target key. An IPv6 literal is bracketed so the join
/// stays unambiguous (`::1` + `80` never reads as `::` + `1:80`).
pub fn target_key(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Invalid endpoint URL supplied to target discovery.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid network-latency endpoint {endpoint_url:?}: {message}")]
pub struct NetworkLatencyTargetParseError {
    endpoint_url: String,
    message: String,
}

/// Compatibility details for a failed connect probe.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkLatencyErrorDetails {
    /// Optional platform error number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<i32>,
    /// Stable exception-style category.
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub error_type: Option<String>,
    /// Human-readable failure text.
    pub message: String,
    /// Nested cause text when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    /// Ordered exception categories in a nested cause chain.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cause_chain: Option<Vec<String>>,
}

/// One fresh TCP-handshake RTT observation.
///
/// Optional fields are omitted from the buffered JSONL shape.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkLatencySample {
    /// Clock timestamp immediately before connect issuance.
    pub timestamp_ns: i64,
    /// Credential-redacted source endpoint.
    pub target_url: String,
    /// Parsed target host.
    pub target_host: String,
    /// Parsed target port.
    pub target_port: u16,
    /// Probe mechanism; always `tcp_connect` in the built-in source.
    pub probe_type: &'static str,
    /// Successful connect duration in nanoseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtt_ns: Option<i64>,
    /// Whether the TCP connection completed before its deadline.
    pub success: bool,
    /// Captured connection failure.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<NetworkLatencyErrorDetails>,
}

/// Distribution statistics over successful RTTs.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct NetworkLatencyStats {
    /// Minimum RTT.
    pub min_ns: Option<f64>,
    /// Arithmetic mean RTT.
    pub mean_ns: Option<f64>,
    /// Median RTT using NumPy-compatible linear interpolation.
    pub median_ns: Option<f64>,
    /// 90th percentile RTT using linear interpolation.
    pub p90_ns: Option<f64>,
    /// 99th percentile RTT using linear interpolation.
    pub p99_ns: Option<f64>,
    /// Population standard deviation (`ddof=0`).
    pub stddev_ns: Option<f64>,
}

/// Aggregate RTT statistics for one target.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkLatencyTargetSummary {
    /// Credential-redacted source endpoint.
    pub target_url: String,
    /// Parsed target host.
    pub target_host: String,
    /// Parsed target port.
    pub target_port: u16,
    /// Total probes issued.
    pub count: usize,
    /// Successful probes.
    pub success_count: usize,
    /// Failed probes.
    pub failure_count: usize,
    /// Successful RTT distribution.
    #[serde(flatten)]
    pub stats: NetworkLatencyStats,
}

/// Count for one distinct structured probe failure.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkLatencyErrorDetailsCount {
    /// Failure identity.
    pub error_details: NetworkLatencyErrorDetails,
    /// Number of matching failures.
    pub count: usize,
}

/// Full per-target and aggregate calibration result.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetworkLatencyResults {
    /// Benchmark identifier shared across run artifacts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub benchmark_id: Option<String>,
    /// Per-target results keyed by `host:port`.
    pub target_summaries: BTreeMap<String, NetworkLatencyTargetSummary>,
    /// Total probes issued.
    pub count: usize,
    /// Successful probes.
    pub success_count: usize,
    /// Failed probes.
    pub failure_count: usize,
    /// Aggregate successful RTT distribution.
    #[serde(flatten)]
    pub stats: NetworkLatencyStats,
    /// Counts for distinct failures.
    pub error_summary: Vec<NetworkLatencyErrorDetailsCount>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_discovery_defaults_ports_and_redacts_userinfo() {
        let http = NetworkLatencyTarget::from_endpoint_url("host.test/v1")
            .unwrap()
            .unwrap();
        assert_eq!(http.target_host, "host.test");
        assert_eq!(http.target_port, 80);

        let https =
            NetworkLatencyTarget::from_endpoint_url("https://user:super-secret@host.test/v1")
                .unwrap()
                .unwrap();
        assert_eq!(https.target_port, 443);
        assert_eq!(https.target_url, "https://<redacted>@host.test/v1");
    }

    #[test]
    fn parity_target_discovery_redacts_sensitive_query_parameters() {
        for url in [
            "https://host.test/v1?key=key-sentinel&token=token-sentinel&sig=sig-sentinel&tenant=blue",
            "host.test/v1?key=key-sentinel&token=token-sentinel&sig=sig-sentinel&tenant=blue",
        ] {
            let target = NetworkLatencyTarget::from_endpoint_url(url)
                .unwrap()
                .unwrap();
            for secret in ["key-sentinel", "token-sentinel", "sig-sentinel"] {
                assert!(!target.target_url.contains(secret));
            }
            assert!(
                target
                    .target_url
                    .ends_with("?key=<redacted>&token=<redacted>&sig=<redacted>&tenant=blue")
            );
        }
    }

    #[test]
    fn target_discovery_skips_hostless_urls() {
        assert!(
            NetworkLatencyTarget::from_endpoint_url("unix:/tmp/aiperf.sock")
                .unwrap()
                .is_none()
        );
    }
}
