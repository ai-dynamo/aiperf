// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-owned reusable OTLP/HTTP connection.

use http_body_util::Full;
use hyper::body::Bytes;
use hyper::http::{HeaderMap, HeaderName, HeaderValue};
use percent_encoding::percent_decode_str;

use crate::export::otel::{OtelHttpResponse, read_response_body, tls_connect};

/// Parse a bounded Retry-After delta-seconds value without reading wall time.
pub(crate) fn retry_after_ns(value: Option<&str>) -> Option<i64> {
    const MAX_DELAY_NS: i64 = 5_000_000_000;
    value?
        .parse::<i64>()
        .ok()
        .filter(|seconds| *seconds >= 0)
        .map(|seconds| seconds.saturating_mul(1_000_000_000).min(MAX_DELAY_NS))
}

const MAX_OTEL_HEADERS_BYTES: usize = 8 * 1024;
const MAX_OTEL_HEADERS: usize = 32;

fn valid_percent_escapes(input: &str) -> bool {
    let mut bytes = input.bytes();
    while let Some(byte) = bytes.next() {
        if byte == b'%'
            && !matches!((bytes.next(), bytes.next()), (Some(a), Some(b)) if a.is_ascii_hexdigit() && b.is_ascii_hexdigit())
        {
            return false;
        }
    }
    true
}

/// Parse the OTLP comma-separated, percent-encoded header environment variable.
/// Never include input or parser errors in diagnostics: values may be credentials.
pub(crate) fn parse_otel_headers(raw: Option<&str>) -> anyhow::Result<HeaderMap> {
    let mut headers = HeaderMap::new();
    let Some(raw) = raw else {
        return Ok(headers);
    };
    anyhow::ensure!(
        raw.len() <= MAX_OTEL_HEADERS_BYTES,
        "otel: OTEL_EXPORTER_OTLP_HEADERS exceeds size limit"
    );
    anyhow::ensure!(
        raw.is_ascii(),
        "otel: OTEL_EXPORTER_OTLP_HEADERS must be URL-encoded ASCII"
    );
    if raw.is_empty() {
        return Ok(headers);
    }
    for (index, pair) in raw.split(',').enumerate() {
        anyhow::ensure!(
            index < MAX_OTEL_HEADERS,
            "otel: OTEL_EXPORTER_OTLP_HEADERS exceeds header count limit"
        );
        let (name, value) = pair
            .trim_matches([' ', '\t'])
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("otel: invalid OTEL_EXPORTER_OTLP_HEADERS entry"))?;
        anyhow::ensure!(
            valid_percent_escapes(name) && valid_percent_escapes(value),
            "otel: invalid OTEL_EXPORTER_OTLP_HEADERS encoding"
        );
        let name = percent_decode_str(name.trim_matches([' ', '\t']))
            .decode_utf8()
            .map_err(|_| anyhow::anyhow!("otel: invalid OTEL_EXPORTER_OTLP_HEADERS name"))?;
        let name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| anyhow::anyhow!("otel: invalid OTEL_EXPORTER_OTLP_HEADERS name"))?;
        anyhow::ensure!(
            !matches!(
                name.as_str(),
                "host"
                    | "content-type"
                    | "content-length"
                    | "content-encoding"
                    | "content-digest"
                    | "content-md5"
                    | "transfer-encoding"
                    | "accept"
                    | "accept-encoding"
                    | "proxy-authorization"
                    | "proxy-authenticate"
                    | "connection"
                    | "trailer"
                    | "upgrade"
                    | "expect"
                    | "keep-alive"
                    | "proxy-connection"
            ) && name != hyper::header::TE,
            "otel: OTEL_EXPORTER_OTLP_HEADERS cannot override transport headers"
        );
        let value = percent_decode_str(value.trim_matches([' ', '\t']))
            .decode_utf8()
            .map_err(|_| anyhow::anyhow!("otel: invalid OTEL_EXPORTER_OTLP_HEADERS value"))?;
        let value = HeaderValue::from_str(value.trim_matches([' ', '\t']))
            .map_err(|_| anyhow::anyhow!("otel: invalid OTEL_EXPORTER_OTLP_HEADERS value"))?;
        headers.insert(name, value);
    }
    Ok(headers)
}

/// One header environment variable, `None` when unset.
fn read_header_env(name: &str) -> anyhow::Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            anyhow::bail!("otel: {name} is not UTF-8")
        }
    }
}

/// Serial OTLP/HTTP client that retains one HTTP/1.1 connection and reconnects
/// only after a failed send or a `Connection: close` response.
pub(crate) struct OtelHttpClient {
    authority: String,
    host: String,
    is_https: bool,
    path: String,
    headers: HeaderMap,
    sender: Option<hyper::client::conn::http1::SendRequest<Full<Bytes>>>,
}

impl OtelHttpClient {
    /// Parse a normalized OTLP HTTP(S) endpoint without opening a socket.
    ///
    /// Request headers come from `OTEL_EXPORTER_OTLP_METRICS_HEADERS` when it is
    /// set, otherwise from `OTEL_EXPORTER_OTLP_HEADERS`. Unsupported TLS settings
    /// fail here rather than silently ignoring an authored trust/identity policy.
    pub(crate) fn new(endpoint: url::Url) -> anyhow::Result<Self> {
        for name in [
            "OTEL_EXPORTER_OTLP_CERTIFICATE",
            "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE",
            "OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE",
            "OTEL_EXPORTER_OTLP_METRICS_CLIENT_CERTIFICATE",
            "OTEL_EXPORTER_OTLP_CLIENT_KEY",
            "OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY",
            "OTEL_EXPORTER_OTLP_INSECURE",
            "OTEL_EXPORTER_OTLP_METRICS_INSECURE",
        ] {
            anyhow::ensure!(
                !aiperf_core::env::read_raw_os(name).is_some_and(|value| !value.is_empty()),
                "otel: unsupported TLS setting {name}; native HTTPS uses bundled roots without client certificates or an insecure mode"
            );
        }
        let raw = match read_header_env("OTEL_EXPORTER_OTLP_METRICS_HEADERS")? {
            Some(value) => Some(value),
            None => read_header_env("OTEL_EXPORTER_OTLP_HEADERS")?,
        };
        Self::with_header_env(endpoint, raw.as_deref())
    }

    pub(crate) fn with_header_env(endpoint: url::Url, raw: Option<&str>) -> anyhow::Result<Self> {
        let headers = parse_otel_headers(raw)?;
        let is_https = match endpoint.scheme() {
            "http" => false,
            "https" => true,
            scheme => anyhow::bail!("otel: unsupported endpoint scheme {scheme:?}"),
        };
        let host = endpoint
            .host_str()
            .ok_or_else(|| anyhow::anyhow!("otel: endpoint has no host: {endpoint:?}"))?
            .to_string();
        let port = endpoint.port().unwrap_or(if is_https { 443 } else { 80 });
        let path = match endpoint.query() {
            Some(query) => format!("{}?{query}", endpoint.path()),
            None => endpoint.path().to_string(),
        };
        Ok(Self {
            authority: format!("{host}:{port}"),
            host,
            is_https,
            path,
            headers,
            sender: None,
        })
    }

    /// Send one OTLP request over the retained connection.
    ///
    /// Accepts anything convertible into `Bytes` so a caller holding an already
    /// shared body handle passes it without copying the encoded snapshot.
    pub(crate) async fn send(
        &mut self,
        body: impl Into<Bytes>,
    ) -> anyhow::Result<OtelHttpResponse> {
        if self.sender.is_none() {
            self.connect().await?;
        }
        let mut request = hyper::Request::builder()
            .method(hyper::Method::POST)
            .uri(&self.path)
            .header(hyper::header::HOST, &self.authority)
            .header(hyper::header::CONTENT_TYPE, "application/x-protobuf")
            .body(Full::new(body.into()))
            .map_err(|_| anyhow::anyhow!("otel: build request failed"))?;
        request.headers_mut().extend(self.headers.clone());
        let response = match self.sender.as_mut() {
            Some(sender) => sender.send_request(request).await,
            None => anyhow::bail!("otel: OTLP client lost its connection sender"),
        };
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                self.sender = None;
                return Err(anyhow::anyhow!("otel: send: {error}"));
            }
        };
        let status = response.status();
        let retry_after_ns = retry_after_ns(
            response
                .headers()
                .get(hyper::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
        );
        let should_reconnect = response
            .headers()
            .get(hyper::header::CONNECTION)
            .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"close"));
        // Delivery requires aborting the body *and* the connection when a
        // response exceeds the 64 KiB cap: the response stream was abandoned
        // mid-body, so the pooled sender must not be reused for the next request.
        let body = match read_response_body(response).await {
            Ok(body) => body,
            Err(error) => {
                self.sender = None;
                return Err(error);
            }
        };
        if should_reconnect {
            self.sender = None;
        }
        Ok(OtelHttpResponse {
            status,
            retry_after_ns,
            body,
        })
    }

    /// Whether a pooled connection sender is currently retained.
    #[cfg(test)]
    pub(crate) fn is_connected(&self) -> bool {
        self.sender.is_some()
    }

    async fn connect(&mut self) -> anyhow::Result<()> {
        let tcp = tokio::net::TcpStream::connect(&self.authority)
            .await
            .map_err(|error| anyhow::anyhow!("otel: connect {}: {error}", self.authority))?;
        self.sender = Some(if self.is_https {
            self.start_connection(tls_connect(tcp, &self.host).await?)
                .await?
        } else {
            self.start_connection(tcp).await?
        });
        Ok(())
    }

    async fn start_connection<I>(
        &self,
        io: I,
    ) -> anyhow::Result<hyper::client::conn::http1::SendRequest<Full<Bytes>>>
    where
        I: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let (sender, connection) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(io))
                .await
                .map_err(|error| anyhow::anyhow!("otel: handshake: {error}"))?;
        tokio::task::spawn(async move {
            if let Err(error) = connection.await {
                tracing::debug!(error = %error, "native OTLP connection closed");
            }
        });
        Ok(sender)
    }
}
