// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Bounded injectable HTTP transport; credentials never enter diagnostics.

use std::{
    io::Read,
    time::{Duration, Instant},
};

use reqwest::{Method, blocking::Client, redirect::Policy};
use url::Url;

use crate::source::hub::HubError;

/// One Hub request. Intentionally not Debug: headers and bodies can hold credentials.
pub struct HubRequest {
    /// GET or POST method.
    pub method: Method,
    /// Fully composed service URL.
    pub url: Url,
    /// Explicit service headers, including private authentication when configured.
    pub headers: Vec<(String, String)>,
    /// Serialized request body; empty for GET.
    pub body: Vec<u8>,
    /// Independent response-byte admission bound.
    pub max_bytes: u64,
    /// Whole-request deadline, including body reads.
    pub timeout: Duration,
}

/// A response retained before protocol decoding.
pub struct HubResponse {
    /// HTTP status code.
    pub status: u16,
    /// Complete bounded response bytes.
    pub body: Vec<u8>,
    /// Server-supplied `Retry-After` hint, bounded to one minute.
    pub retry_after: Option<Duration>,
    /// TUS creation `Location`, retained for the resumable-upload protocol.
    /// This is *sensitive protocol
    /// metadata*: the upload URL is a bearer-equivalent capability (its holder
    /// may PATCH the object), so it is kept in memory for the upload's
    /// duration and never logged or included in diagnostics.
    pub location: Option<String>,
    /// TUS `Upload-Offset`, retained raw for the resumable-upload protocol;
    /// the TUS layer
    /// distinguishes a missing header from an unparsable one. Same sensitivity
    /// class as `location`.
    pub upload_offset: Option<String>,
}

/// Injection seam for protocol tests and alternative HTTP implementations.
pub trait HubTransport {
    /// Sends exactly one request, without redirecting or logging private material.
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError>;

    /// Applies Harbor's retry backoff; deterministic transports can inject a clock.
    fn retry_delay(&self, delay: Duration) {
        std::thread::sleep(delay);
    }
}

/// Native HTTP transport with a separate proxy-free loopback client.
pub struct HttpTransport {
    client: Client,
    loopback: Client,
}

impl HttpTransport {
    /// Constructs the reusable remote and loopback HTTP clients.
    pub fn new() -> Result<Self, HubError> {
        let builder = || {
            Client::builder()
                .redirect(Policy::none())
                .connect_timeout(Duration::from_secs(5))
        };
        let transport = Self {
            client: builder()
                .build()
                .map_err(|_| HubError::Transport("client setup"))?,
            loopback: builder()
                .no_proxy()
                .build()
                .map_err(|_| HubError::Transport("loopback client setup"))?,
        };
        tracing::debug!("hub HTTP connection pools opened (remote and proxy-free loopback)");
        Ok(transport)
    }
}

/// The diagnostic path for a request: the route path, except the TUS
/// resumable-upload resource — its URL is a bearer-equivalent capability
/// (the same class as the `.tus-url` sidecar), so the resource suffix is redacted on success
/// and failure alike.
fn log_path(url: &Url) -> String {
    const RESUMABLE_PREFIX: &str = "/storage/v1/upload/resumable/";
    let path = url.path();
    if path.starts_with(RESUMABLE_PREFIX) {
        "/storage/v1/upload/resumable/<redacted>".to_owned()
    } else {
        path.to_owned()
    }
}

impl HubTransport for HttpTransport {
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
        // Diagnostics keep the method and route path only: the query can carry
        // filter/select material and headers/bodies can hold credentials.
        let method = request.method.clone();
        let path = log_path(&request.url);
        let started = Instant::now();
        let client = if is_loopback(&request.url) {
            &self.loopback
        } else {
            &self.client
        };
        let mut builder = client
            .request(request.method, request.url)
            .timeout(request.timeout);
        for (name, value) in request.headers {
            let header = reqwest::header::HeaderName::from_bytes(name.as_bytes())
                .map_err(|_| HubError::Protocol("invalid service header name"))?;
            let mut value = reqwest::header::HeaderValue::from_str(&value)
                .map_err(|_| HubError::Protocol("invalid service header value"))?;
            if header == reqwest::header::AUTHORIZATION || header.as_str() == "apikey" {
                value.set_sensitive(true);
            }
            builder = builder.header(header, value);
        }
        let response = builder.body(request.body).send().map_err(|error| {
            let failure = if error.is_timeout() {
                "timeout"
            } else if error.is_connect() {
                "connect"
            } else {
                "HTTP request"
            };
            tracing::debug!(
                method = %method,
                path = %path,
                failure,
                elapsed_ms = started.elapsed().as_millis(),
                "hub request transport failure"
            );
            HubError::Transport(failure)
        })?;
        let status = response.status().as_u16();
        // Exactly three response headers are retained: `Retry-After` (retry
        // policy) plus the two allowlisted TUS protocol headers. `Location`
        // and `Upload-Offset` are sensitive protocol metadata — the TUS upload
        // URL is a bearer-equivalent capability — so they are never logged and
        // never enter diagnostics; no other response headers are retained.
        let retry_after = response
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .and_then(parse_retry_after);
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let upload_offset = response
            .headers()
            .get("upload-offset")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        if response
            .content_length()
            .is_some_and(|length| length > request.max_bytes)
        {
            return Err(HubError::ResponseTooLarge);
        }
        let mut bytes = Vec::new();
        response
            .take(request.max_bytes.saturating_add(1))
            .read_to_end(&mut bytes)
            .map_err(|_| HubError::Transport("response read"))?;
        if bytes.len() as u64 > request.max_bytes {
            return Err(HubError::ResponseTooLarge);
        }
        tracing::debug!(
            method = %method,
            path = %path,
            status,
            bytes = bytes.len(),
            elapsed_ms = started.elapsed().as_millis(),
            "hub request completed"
        );
        Ok(HubResponse {
            status,
            body: bytes,
            retry_after,
            location,
            upload_offset,
        })
    }
}

/// Longest Retry-After hint a retry will honor; longer server demands are
/// clamped to this bound, never refused.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

/// Parses a `Retry-After` hint (delay-seconds or HTTP-date), bounded to one minute.
fn parse_retry_after(value: &str) -> Option<Duration> {
    let delay = match value.trim().parse::<u64>() {
        Ok(seconds) => Duration::from_secs(seconds),
        Err(_) => httpdate::parse_http_date(value.trim())
            .ok()?
            .duration_since(std::time::SystemTime::now())
            .unwrap_or(Duration::ZERO),
    };
    Some(delay.min(MAX_RETRY_AFTER))
}

pub(crate) fn is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(url::Host::Domain("localhost")) => true,
        Some(url::Host::Ipv4(address)) => address.is_loopback(),
        Some(url::Host::Ipv6(address)) => address.is_loopback(),
        _ => false,
    }
}

pub(crate) fn service_url(value: &str) -> Result<Url, HubError> {
    let mut url = Url::parse(value).map_err(|_| HubError::Protocol("invalid service URL"))?;
    if !(url.scheme() == "https" || url.scheme() == "http" && is_loopback(&url))
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(HubError::Protocol(
            "service URL must use TLS (or loopback HTTP) without embedded credentials",
        ));
    }
    if !url.path().ends_with('/') {
        let path = format!("{}/", url.path());
        url.set_path(&path);
    }
    Ok(url)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, SystemTime};

    use super::{MAX_RETRY_AFTER, parse_retry_after};

    #[test]
    fn retry_after_delay_seconds_are_bounded() {
        assert_eq!(parse_retry_after("7"), Some(Duration::from_secs(7)));
        assert_eq!(parse_retry_after(" 2 "), Some(Duration::from_secs(2)));
        assert_eq!(parse_retry_after("3600"), Some(MAX_RETRY_AFTER));
    }

    #[test]
    fn retry_after_http_date_uses_remaining_time_and_rejects_garbage() {
        let future = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(30));
        let parsed = parse_retry_after(&future).expect("valid HTTP-date");
        assert!(parsed > Duration::from_secs(20) && parsed <= Duration::from_secs(30));
        let past = httpdate::fmt_http_date(SystemTime::now() - Duration::from_secs(30));
        assert_eq!(parse_retry_after(&past), Some(Duration::ZERO));
        assert_eq!(parse_retry_after("not-a-date"), None);
    }
}

#[cfg(test)]
mod redaction_tests {
    use super::*;

    #[test]
    fn tus_capability_paths_are_redacted_in_diagnostics() {
        let url = Url::parse(
            "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/REVIEW-CAPABILITY-0",
        )
        .unwrap();
        let logged = log_path(&url);
        assert_eq!(logged, "/storage/v1/upload/resumable/<redacted>");
        assert!(!logged.contains("REVIEW-CAPABILITY-0"));

        // The creation endpoint itself carries no capability.
        let creation = Url::parse(
            "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable",
        )
        .unwrap();
        assert_eq!(log_path(&creation), "/storage/v1/upload/resumable");
        // Table and object routes keep their paths (public identities).
        let table = Url::parse("https://ofhuhcpkvzjlejydnvyd.supabase.co/rest/v1/trial").unwrap();
        assert_eq!(log_path(&table), "/rest/v1/trial");
        let object = Url::parse(
            "https://ofhuhcpkvzjlejydnvyd.supabase.co/storage/v1/object/results/trials/t/trial.tar.gz",
        )
        .unwrap();
        assert_eq!(
            log_path(&object),
            "/storage/v1/object/results/trials/t/trial.tar.gz"
        );
    }
}
