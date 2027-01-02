// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared Clock-injected HTTP [`MetricsFetcher`] implementation.

use std::rc::Rc;

use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::measure::{ErrorDetails, RequestRecord};
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic;
use async_trait::async_trait;
use base64::Engine;

use crate::server_metrics::MetricsFetcher;

/// Binds the server-metrics scrape seam to the shared Clock-injected HTTP
/// transport.
pub struct HttpMetricsFetcher {
    transport: Rc<HttpTransport>,
    follow_cross_origin: bool,
}

impl HttpMetricsFetcher {
    /// Wrap one shared transport for every configured metrics endpoint.
    ///
    /// Probe GETs follow cross-origin redirects with headers stripped on the
    /// foreign hop — the aiohttp oracle's default for its server-metrics and
    /// DCGM probes.
    pub fn new(transport: Rc<HttpTransport>) -> Self {
        Self {
            transport,
            follow_cross_origin: true,
        }
    }
}

/// Derive only this scrape URL's credentials, never inference endpoint headers.
fn metrics_request(url: &str) -> Result<RequestConfig, ErrorDetails> {
    let mut cfg = RequestConfig::new(url);
    if let Some(authorization) = raw_url_userinfo_basic(url).map_err(|_| {
        // The shared derivation error may quote an invalid credential character.
        ErrorDetails::other("server metrics URL credentials cannot be encoded as Basic auth")
    })? {
        let encoded = authorization.strip_prefix("Basic ").unwrap_or_default();
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|_| ErrorDetails::other("invalid server metrics Basic auth encoding"))?;
        // Basic auth uses Latin-1; retain both decoded parts and wire spellings
        // as secret provenance before a peer has an opportunity to echo them.
        let decoded: String = decoded.into_iter().map(char::from).collect();
        let mut secrets = vec![authorization.clone(), encoded.to_owned(), decoded.clone()];
        if let Some((user, password)) = decoded.split_once(':') {
            secrets.extend([user.to_owned(), password.to_owned()]);
        }
        cfg.secret_values = SecretValues::new(secrets);
        // Relative redirects must not inherit URL userinfo and look like fresh
        // server-selected credentials. Authorization owns the initial auth.
        let mut dispatch = aiperf_core::transport_http_wire::transport::url::build_url_parsed(
            url,
            "",
            &Default::default(),
        )
        .map_err(|_| ErrorDetails::other("invalid server metrics URL"))?;
        dispatch
            .set_username("")
            .map_err(|_| ErrorDetails::other("invalid server metrics URL authority"))?;
        dispatch
            .set_password(None)
            .map_err(|_| ErrorDetails::other("invalid server metrics URL authority"))?;
        cfg.url = dispatch.into();
        cfg = cfg.header("Authorization", authorization);
    }
    Ok(cfg)
}

#[async_trait(?Send)]
impl MetricsFetcher for HttpMetricsFetcher {
    async fn fetch(&self, url: &str) -> RequestRecord {
        let cfg = match metrics_request(url) {
            Ok(cfg) => cfg,
            Err(error) => {
                return RequestRecord {
                    error: Some(error),
                    ..Default::default()
                };
            }
        };
        let mut record = if self.follow_cross_origin {
            self.transport.get_metrics(&cfg).await
        } else {
            self.transport.get(&cfg).await
        };
        // A failing peer can echo credentials in its response/error body.
        if let Some(error) = &mut record.error {
            error.message = cfg.secret_values.redact_text(&error.message);
        }
        // Scrapes use text decoding independently of inference response classification.
        for response in &mut record.responses {
            if let Response::Binary(binary) = response {
                *response = Response::Text(TextResponse {
                    perf_ns: binary.perf_ns,
                    text: String::from_utf8_lossy(&binary.raw_bytes).into_owned(),
                    body: binary.raw_bytes.clone(),
                    content_type: binary.content_type.clone(),
                });
            }
        }
        record
    }
}
