// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimal S3 transport for the remote `--input-file` resolver.
//!
//! Policy (manifest selection, listing identity, cache, and provenance) stays in
//! `resolve.rs`. This module only performs and classifies AWS SDK operations.

use async_trait::async_trait;
use aws_config::BehaviorVersion;
use aws_config::Region;
use aws_sdk_s3::config::http::HttpResponse;
use aws_sdk_s3::config::retry::RetryConfig;
use aws_sdk_s3::error::{ProvideErrorMetadata, SdkError};
use aws_smithy_http_client::{Builder as HttpClientBuilder, Connector, proxy::ProxyConfig, tls};
use aws_smithy_runtime_api::client::dns::{DnsFuture, ResolveDns, ResolveDnsError};
use aws_smithy_runtime_api::client::http::SharedHttpClient;
use bytes::Bytes;

use crate::dataset::remote::error::RemoteErrorKind;

const DEFAULT_REGION: &str = "us-east-1";
const MAX_DOWNLOAD_BYTES: usize = 8 << 30;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct S3ObjectMetadata {
    pub(crate) etag: Option<String>,
    pub(crate) version_id: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct S3Object {
    pub(crate) bytes: Bytes,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct S3ListedObject {
    pub(crate) key: String,
    pub(crate) etag: Option<String>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct S3ListPage {
    pub(crate) objects: Vec<S3ListedObject>,
    pub(crate) next_token: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum S3Absence {
    MissingObject,
    MissingVersion,
    Terminal,
}

#[derive(Clone, Debug)]
pub(crate) struct S3Error {
    pub(crate) kind: RemoteErrorKind,
    pub(crate) absence: S3Absence,
    pub(crate) message: String,
    /// Positive transport evidence, rather than an HTTP response or local error.
    pub(crate) network: bool,
}

impl S3Error {
    pub(crate) fn new(kind: RemoteErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            absence: S3Absence::Terminal,
            message: message.into(),
            network: false,
        }
    }

    pub(crate) fn network(message: impl Into<String>) -> Self {
        Self {
            kind: RemoteErrorKind::Transient,
            absence: S3Absence::Terminal,
            message: message.into(),
            network: true,
        }
    }

    #[cfg(test)]
    pub(crate) fn missing_object(message: impl Into<String>) -> Self {
        Self {
            kind: RemoteErrorKind::NotFound,
            absence: S3Absence::MissingObject,
            message: message.into(),
            network: false,
        }
    }

    fn with_absence(kind: RemoteErrorKind, absence: S3Absence, message: impl Into<String>) -> Self {
        Self {
            kind,
            absence,
            message: message.into(),
            network: false,
        }
    }
}

#[async_trait]
pub(crate) trait S3Transport: Send + Sync {
    async fn head(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<S3ObjectMetadata, S3Error>;

    async fn get(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
        if_match: Option<&str>,
        range: Option<(u64, u64)>,
    ) -> Result<S3Object, S3Error>;

    async fn list(
        &self,
        bucket: &str,
        prefix: &str,
        continuation: Option<&str>,
    ) -> Result<S3ListPage, S3Error>;
}

pub(crate) struct AwsS3Transport {
    client: aws_sdk_s3::Client,
}

/// DNS evidence travels in the failed request's source chain, never a shared
/// "last lookup failed" flag. A later TLS failure or another concurrent request
/// therefore cannot inherit evidence from a failed lookup.
#[derive(Clone, Debug)]
struct S3DnsResolver;

impl ResolveDns for S3DnsResolver {
    fn resolve_dns<'a>(&'a self, name: &'a str) -> DnsFuture<'a> {
        DnsFuture::new(async move {
            // Like the SDK's default GAI resolver, use the system resolver via
            // Tokio's blocking pool. No speculative lookup before dispatch.
            let addresses = tokio::net::lookup_host((name, 0))
                .await
                .map_err(|_| ResolveDnsError::new("the S3 DNS lookup failed"))?
                .map(|address| address.ip())
                .collect::<Vec<_>>();
            if addresses.is_empty() {
                return Err(ResolveDnsError::new(
                    "the S3 DNS lookup returned no addresses",
                ));
            }
            Ok(addresses)
        })
    }
}

fn s3_http_client(
    resolver: impl ResolveDns + Clone + 'static,
    proxy: ProxyConfig,
) -> SharedHttpClient {
    // Keep the SDK TLS provider, trust defaults, timeout and pooling behavior.
    // The custom resolver belongs only to S3, not the credential-provider chain.
    HttpClientBuilder::new().build_with_connector_fn(move |settings, components| {
        let mut builder = Connector::builder().tls_provider(tls::Provider::Rustls(
            tls::rustls_provider::CryptoMode::AwsLc,
        ));
        builder.set_connector_settings(settings.cloned());
        if let Some(components) = components {
            builder.set_sleep_impl(components.sleep_impl());
        }
        builder.set_proxy_config(Some(proxy.clone()));
        builder.build_with_resolver(resolver.clone())
    })
}

fn s3_proxy(endpoint: Option<&str>) -> ProxyConfig {
    // Preserve the SDK's ambient proxy/NO_PROXY handling, but never proxy a
    // loopback gateway. The SDK matcher has no implicit loopback exclusion.
    let is_local = endpoint
        .and_then(|endpoint| url::Url::parse(endpoint).ok())
        .and_then(|endpoint| endpoint.host_str().map(str::to_owned))
        .is_some_and(|host| {
            let host = host
                .trim_end_matches('.')
                .trim_start_matches('[')
                .trim_end_matches(']');
            host.eq_ignore_ascii_case("localhost")
                || host.parse::<std::net::IpAddr>().is_ok_and(|ip| {
                    ip.is_loopback()
                        || ip.is_unspecified()
                        || matches!(ip, std::net::IpAddr::V6(ip) if ip.to_ipv4_mapped()
                            .is_some_and(|ip| ip.is_loopback() || ip.is_unspecified()))
                })
        });
    if is_local {
        ProxyConfig::disabled()
    } else {
        ProxyConfig::from_env()
    }
}

impl AwsS3Transport {
    pub(crate) async fn from_environment() -> Result<Self, S3Error> {
        let region = read_non_empty("AWS_REGION")
            .or_else(|| read_non_empty("AWS_DEFAULT_REGION"))
            .unwrap_or_else(|| DEFAULT_REGION.to_owned());
        let endpoint =
            read_non_empty("AWS_ENDPOINT_URL_S3").or_else(|| read_non_empty("AWS_ENDPOINT_URL"));
        let loader = aws_config::defaults(BehaviorVersion::latest())
            .region(Region::new(region))
            // The remote service owns its three-attempt policy; two retry
            // authorities would multiply attempts and delay a definite answer.
            .retry_config(RetryConfig::disabled());
        let sdk = loader.load().await;
        let proxy = s3_proxy(endpoint.as_deref().or_else(|| sdk.endpoint_url()));
        let mut builder = aws_sdk_s3::config::Builder::from(&sdk)
            .force_path_style(endpoint.is_some())
            .http_client(s3_http_client(S3DnsResolver, proxy));
        if let Some(endpoint) = endpoint {
            builder = builder.endpoint_url(endpoint);
        }
        Ok(Self {
            client: aws_sdk_s3::Client::from_conf(builder.build()),
        })
    }
}

fn read_non_empty(name: &'static str) -> Option<String> {
    aiperf_core::env::read_raw(name)
        .ok()
        .flatten()
        .filter(|value| !value.is_empty())
}

#[async_trait]
impl S3Transport for AwsS3Transport {
    async fn head(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
    ) -> Result<S3ObjectMetadata, S3Error> {
        let mut call = self.client.head_object().bucket(bucket).key(key);
        if let Some(version_id) = version_id {
            call = call.version_id(version_id);
        }
        let output = call
            .send()
            .await
            .map_err(|error| classify_sdk_error(error, version_id.is_some()))?;
        Ok(S3ObjectMetadata {
            etag: output.e_tag().map(str::to_owned),
            version_id: output.version_id().map(str::to_owned),
        })
    }

    async fn get(
        &self,
        bucket: &str,
        key: &str,
        version_id: Option<&str>,
        if_match: Option<&str>,
        range: Option<(u64, u64)>,
    ) -> Result<S3Object, S3Error> {
        let mut call = self.client.get_object().bucket(bucket).key(key);
        if let Some(version_id) = version_id {
            call = call.version_id(version_id);
        }
        if let Some(etag) = if_match {
            call = call.if_match(etag);
        }
        if let Some((offset, length)) = range {
            if length == 0 {
                return Err(malformed("an empty byte range"));
            }
            let end = offset
                .checked_add(length - 1)
                .ok_or_else(|| malformed("a byte range overflows u64"))?;
            call = call.range(format!("bytes={offset}-{end}"));
        }
        let mut output = call
            .send()
            .await
            .map_err(|error| classify_sdk_error(error, false))?;
        let limit = range
            .map(|(_, length)| length.min(MAX_DOWNLOAD_BYTES as u64) as usize)
            .unwrap_or(MAX_DOWNLOAD_BYTES);
        let mut bytes = Vec::new();
        while let Some(chunk) = output.body.next().await {
            let chunk = chunk.map_err(|_| {
                S3Error::new(RemoteErrorKind::Transient, "the S3 response body failed")
            })?;
            if bytes.len().saturating_add(chunk.len()) > limit {
                return Err(S3Error::new(
                    RemoteErrorKind::Incompatible,
                    format!("the S3 object exceeds the {limit}-byte download bound"),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(S3Object {
            bytes: Bytes::from(bytes),
        })
    }

    async fn list(
        &self,
        bucket: &str,
        prefix: &str,
        continuation: Option<&str>,
    ) -> Result<S3ListPage, S3Error> {
        let mut call = self.client.list_objects_v2().bucket(bucket).prefix(prefix);
        if let Some(token) = continuation {
            call = call.continuation_token(token);
        }
        let output = call
            .send()
            .await
            .map_err(|error| classify_sdk_error(error, false))?;
        let mut objects = Vec::with_capacity(output.contents().len());
        for object in output.contents() {
            let key = object
                .key()
                .ok_or_else(|| malformed("an S3 listing entry has no key"))?;
            objects.push(S3ListedObject {
                key: key.to_owned(),
                etag: object.e_tag().map(str::to_owned),
            });
        }
        Ok(S3ListPage {
            objects,
            next_token: output.next_continuation_token().map(str::to_owned),
        })
    }
}

fn malformed(message: impl Into<String>) -> S3Error {
    S3Error::new(RemoteErrorKind::ManifestInvalid, message)
}

fn classify_response(
    status: u16,
    service_code: &str,
    is_versioned_head: bool,
) -> (RemoteErrorKind, S3Absence) {
    match service_code {
        "NoSuchKey" | "NotFound" => (RemoteErrorKind::NotFound, S3Absence::MissingObject),
        "NoSuchVersion" => (RemoteErrorKind::RevisionNotFound, S3Absence::MissingVersion),
        "NoSuchBucket" => (RemoteErrorKind::NotFound, S3Absence::Terminal),
        "AccessDenied" => (RemoteErrorKind::AuthDenied, S3Absence::Terminal),
        "ExpiredToken" | "ExpiredTokenException" | "InvalidToken" | "TokenRefreshRequired" => {
            (RemoteErrorKind::AuthMissing, S3Absence::Terminal)
        }
        "PreconditionFailed" => (RemoteErrorKind::ChecksumMismatch, S3Absence::Terminal),
        "SlowDown" | "Throttling" | "ThrottlingException" | "RequestTimeout" => {
            (RemoteErrorKind::Transient, S3Absence::Terminal)
        }
        "InvalidArgument" if status == 400 && is_versioned_head => {
            (RemoteErrorKind::RevisionNotFound, S3Absence::MissingVersion)
        }
        _ => match status {
            401 => (RemoteErrorKind::AuthMissing, S3Absence::Terminal),
            403 => (RemoteErrorKind::AuthDenied, S3Absence::Terminal),
            404 | 410 => (RemoteErrorKind::NotFound, S3Absence::MissingObject),
            412 => (RemoteErrorKind::ChecksumMismatch, S3Absence::Terminal),
            429 | 500..=599 => (RemoteErrorKind::Transient, S3Absence::Terminal),
            400 if is_versioned_head => {
                (RemoteErrorKind::RevisionNotFound, S3Absence::MissingVersion)
            }
            _ => (RemoteErrorKind::NotFound, S3Absence::Terminal),
        },
    }
}

// The SDK's generic IO category also includes TLS and protocol failures.
// Only typed DNS/connection/timeout evidence permits acquisition to move to a
// pod. Resolver errors are attached to this dispatch, not observed out of band;
// unknown connector causes remain terminal.
fn is_deferrable_connector_error(error: &aws_sdk_s3::error::ConnectorError) -> bool {
    if error.is_timeout() {
        return true;
    }
    if !error.is_io() {
        return false;
    }
    let mut cause: &(dyn std::error::Error + 'static) = error;
    let mut is_connection_io = None;
    loop {
        if cause.is::<ResolveDnsError>() {
            return true;
        }
        if is_connection_io.is_none()
            && let Some(io) = cause.downcast_ref::<std::io::Error>()
        {
            is_connection_io = Some(matches!(
                io.kind(),
                std::io::ErrorKind::ConnectionRefused
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::NotConnected
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::NetworkUnreachable
                    | std::io::ErrorKind::HostUnreachable
            ));
        }
        let Some(source) = cause.source() else {
            return is_connection_io.unwrap_or(false);
        };
        cause = source;
    }
}

fn classify_sdk_error<E>(error: SdkError<E, HttpResponse>, is_versioned_head: bool) -> S3Error
where
    E: ProvideErrorMetadata,
{
    let service_code = error
        .as_service_error()
        .and_then(ProvideErrorMetadata::code)
        .unwrap_or_default();
    if let Some(response) = error.raw_response() {
        let status = response.status().as_u16();
        let (kind, absence) = classify_response(status, service_code, is_versioned_head);
        return S3Error::with_absence(kind, absence, format!("S3 returned HTTP {status}"));
    }
    match error {
        SdkError::TimeoutError(_) => S3Error::network("the S3 request timed out"),
        SdkError::DispatchFailure(failure)
            if failure
                .as_connector_error()
                .is_some_and(is_deferrable_connector_error) =>
        {
            S3Error::network("the S3 connection failed")
        }
        // The SDK does not separate connect from post-connect send failures;
        // both end before any origin response.
        SdkError::DispatchFailure(_) => S3Error::new(
            RemoteErrorKind::ConnectionFailed,
            "the S3 request could not be dispatched without eligible connection evidence; \
             unclassified DNS, TLS, and protocol failures cannot defer to a pod. Resolve the \
             submitter's DNS, certificate, or endpoint configuration and retry, or materialize \
             the dataset locally",
        ),
        SdkError::ConstructionFailure(_) => malformed("the S3 request could not be constructed"),
        _ => S3Error::new(
            RemoteErrorKind::Transient,
            "the S3 transport failed without eligible connection evidence; unclassified DNS, \
             TLS, and protocol failures cannot defer to a pod. Resolve the submitter's DNS, \
             certificate, or endpoint configuration and retry, or materialize the dataset locally",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_deferral_requires_positive_connection_or_timeout_evidence() {
        use aws_sdk_s3::error::ConnectorError;
        use std::io::{Error, ErrorKind};

        let classify = |connector| {
            classify_sdk_error::<aws_sdk_s3::operation::head_object::HeadObjectError>(
                SdkError::dispatch_failure(connector),
                false,
            )
        };
        let timeout = classify(ConnectorError::timeout("request timeout".into()));
        assert!(timeout.network);
        for kind in [
            ErrorKind::ConnectionRefused,
            ErrorKind::ConnectionReset,
            ErrorKind::ConnectionAborted,
            ErrorKind::NotConnected,
            ErrorKind::TimedOut,
            ErrorKind::NetworkUnreachable,
            ErrorKind::HostUnreachable,
        ] {
            let classified = classify(ConnectorError::io(Error::new(kind, "connection").into()));
            assert!(classified.network, "{kind:?}");
        }
        for kind in [
            ErrorKind::InvalidData,
            ErrorKind::InvalidInput,
            ErrorKind::PermissionDenied,
            ErrorKind::Other,
        ] {
            let classified = classify(ConnectorError::io(
                Error::new(kind, "private-canary").into(),
            ));
            assert!(!classified.network, "{kind:?}");
            assert_eq!(classified.kind, RemoteErrorKind::ConnectionFailed);
            assert!(classified.message.contains("cannot defer to a pod"));
            assert!(
                classified
                    .message
                    .contains("materialize the dataset locally")
            );
            assert!(!classified.message.contains("private-canary"));
        }
        for connector in [
            ConnectorError::io("unclassified DNS or TLS cause".into()),
            ConnectorError::user("invalid protocol request".into()),
            ConnectorError::other("unknown connector cause".into(), None),
        ] {
            assert!(!classify(connector).network);
        }
    }

    #[test]
    fn dns_evidence_is_only_eligible_on_an_io_dispatch() {
        type HeadError = aws_sdk_s3::operation::head_object::HeadObjectError;
        let io = classify_sdk_error::<HeadError>(
            SdkError::dispatch_failure(aws_sdk_s3::error::ConnectorError::io(
                ResolveDnsError::new("private-dns-canary").into(),
            )),
            false,
        );
        assert_dns_network(io);
        let construction = classify_sdk_error::<HeadError>(
            SdkError::construction_failure(ResolveDnsError::new("private-dns-canary")),
            false,
        );
        assert!(!construction.network);
        assert_eq!(construction.kind, RemoteErrorKind::ManifestInvalid);
        let unknown = classify_sdk_error::<HeadError>(
            SdkError::dispatch_failure(aws_sdk_s3::error::ConnectorError::other(
                ResolveDnsError::new("private-dns-canary").into(),
                None,
            )),
            false,
        );
        assert!(!unknown.network);
        assert!(!format!("{construction:?} {unknown:?}").contains("private-dns-canary"));
    }

    #[test]
    fn s3_connector_keeps_ambient_proxy_policy_but_bypasses_local_endpoints() {
        for endpoint in [
            "http://localhost:9000",
            "http://localhost.:9000",
            "http://127.0.0.1:9000",
            "http://127.4.3.2:9000",
            "http://[::1]:9000",
            "http://[::ffff:127.0.0.1]:9000",
            "http://0.0.0.0:9000",
            "http://[::]:9000",
        ] {
            assert!(s3_proxy(Some(endpoint)).is_disabled(), "{endpoint}");
        }
        assert!(s3_proxy(None).is_from_env());
        assert!(s3_proxy(Some("https://cluster-only.invalid")).is_from_env());
        assert!(s3_proxy(Some("https://localhost.example.test")).is_from_env());
    }

    #[derive(Clone, Debug)]
    struct ScriptedDnsResolver;

    impl ResolveDns for ScriptedDnsResolver {
        fn resolve_dns<'a>(&'a self, name: &'a str) -> DnsFuture<'a> {
            DnsFuture::new(async move {
                if name == "localhost" {
                    Ok(vec![std::net::Ipv4Addr::LOCALHOST.into()])
                } else {
                    Err(ResolveDnsError::new("private-dns-canary"))
                }
            })
        }
    }

    fn test_transport(endpoint: &str, http_client: SharedHttpClient) -> AwsS3Transport {
        let config = aws_sdk_s3::config::Builder::new()
            .behavior_version(BehaviorVersion::latest())
            .region(Region::new(DEFAULT_REGION))
            .credentials_provider(aws_sdk_s3::config::Credentials::new(
                "test-key",
                "test-secret",
                None,
                None,
                "test",
            ))
            .retry_config(RetryConfig::disabled())
            .force_path_style(true)
            .endpoint_url(endpoint)
            .http_client(http_client)
            .build();
        AwsS3Transport {
            client: aws_sdk_s3::Client::from_conf(config),
        }
    }

    fn assert_dns_network(error: S3Error) {
        assert!(error.network, "{error:?}");
        assert_eq!(error.kind, RemoteErrorKind::Transient);
        assert!(!format!("{error:?}").contains("private-dns-canary"));
    }

    #[tokio::test]
    async fn sdk_head_get_and_list_preserve_request_bound_dns_evidence() {
        let transport = test_transport(
            "https://cluster-only.invalid",
            s3_http_client(ScriptedDnsResolver, ProxyConfig::disabled()),
        );
        // Exercise the real SDK signing/dispatch/Hyper source chain, without
        // relying on the host's DNS, credentials, proxy or external network.
        let (head, get, list) = tokio::join!(
            transport.head("bucket", "data.jsonl", Some("version")),
            transport.get("bucket", "data.jsonl", None, None, None),
            transport.list("bucket", "prefix/", None),
        );
        assert_dns_network(head.unwrap_err());
        assert_dns_network(get.unwrap_err());
        assert_dns_network(list.unwrap_err());
    }

    #[tokio::test]
    async fn sdk_dns_failure_cannot_taint_concurrent_or_later_tls_failures() {
        use aiperf_test_support::private_tls::{PrivatePki, TlsPeer};

        let pki = PrivatePki::generate();
        let peer = TlsPeer::serve(pki.server_config(false), |_, _| (200, Vec::new()));
        let http_client = s3_http_client(ScriptedDnsResolver, ProxyConfig::disabled());
        let dns = test_transport("https://cluster-only.invalid", http_client.clone());
        // The scripted resolver succeeds for this name, but the private CA is
        // not trusted. Both clients share the same connector/pool and resolver.
        let tls = test_transport(
            &peer.origin().replace("127.0.0.1", "localhost"),
            http_client,
        );
        assert_dns_network(dns.head("bucket", "key", None).await.unwrap_err());
        let (dns_error, tls_error) = tokio::join!(
            dns.head("bucket", "key", None),
            tls.head("bucket", "key", None),
        );
        assert_dns_network(dns_error.unwrap_err());
        for error in [
            tls_error.unwrap_err(),
            tls.head("bucket", "key", None).await.unwrap_err(),
        ] {
            assert!(!error.network, "{error:?}");
            assert_eq!(error.kind, RemoteErrorKind::ConnectionFailed);
            assert!(error.message.contains("cannot defer to a pod"));
            assert!(!error.message.contains("private-dns-canary"));
        }
        assert!(peer.connections() >= 2);
        assert!(peer.requests().is_empty(), "TLS refusal sent an S3 request");
    }

    #[tokio::test]
    async fn sdk_dns_failure_cannot_taint_a_later_http_response() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let peer = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.ends_with(b"\r\n\r\n") {
                let byte = stream.read_u8().await.unwrap();
                request.push(byte);
                assert!(request.len() < 16384);
            }
            stream
                .write_all(
                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await
                .unwrap();
        });
        let http_client = s3_http_client(ScriptedDnsResolver, ProxyConfig::disabled());
        let dns = test_transport("https://cluster-only.invalid", http_client.clone());
        let http = test_transport(&endpoint, http_client);
        assert_dns_network(dns.head("bucket", "key", None).await.unwrap_err());
        let error = http.head("bucket", "key", None).await.unwrap_err();
        assert!(!error.network);
        assert_eq!(error.kind, RemoteErrorKind::AuthDenied);
        assert_eq!(error.message, "S3 returned HTTP 403");
        peer.await.unwrap();
    }

    #[test]
    fn absence_evidence_is_service_code_and_operation_specific() {
        assert_eq!(
            classify_response(400, "", false),
            (RemoteErrorKind::NotFound, S3Absence::Terminal)
        );
        assert_eq!(
            classify_response(404, "NoSuchBucket", false),
            (RemoteErrorKind::NotFound, S3Absence::Terminal)
        );
        assert_eq!(
            classify_response(400, "", true),
            (RemoteErrorKind::RevisionNotFound, S3Absence::MissingVersion)
        );
        assert_eq!(
            classify_response(400, "", false),
            (RemoteErrorKind::NotFound, S3Absence::Terminal)
        );
        assert_eq!(
            classify_response(400, "ExpiredTokenException", false),
            (RemoteErrorKind::AuthMissing, S3Absence::Terminal)
        );
        assert_eq!(
            classify_response(400, "ThrottlingException", false),
            (RemoteErrorKind::Transient, S3Absence::Terminal)
        );
        assert_eq!(
            classify_response(404, "", false),
            (RemoteErrorKind::NotFound, S3Absence::MissingObject)
        );
    }
}
