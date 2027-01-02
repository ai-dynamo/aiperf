// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-loopback TLS verification tests.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::Arc;

use crate::transports_integration::local_runtime::run_local;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::endpoints::EndpointRegistry;
use aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2;
use aiperf_core::model::exchange::measure::ErrorKind;
#[cfg(unix)]
use aiperf_core::model::exchange::query::QueryParams;
use aiperf_core::transport_http_wire::client::pool::ConnectionPool;
use aiperf_core::transport_http_wire::config::{ClientConfig, PreparedTlsClientConfig};
use aiperf_core::transport_http_wire::models::{HttpVersion, RequestConfig};
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_sdk::resolver::{CachingDnsResolver, HostLookup};
use bytes::Bytes;
use http_body_util::Full;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
use tokio::net::TcpListener;
use tokio_rustls::TlsAcceptor;

// Test-only certificate chain and key from tokio-rustls's public test fixture.
// The chain is intentionally outside the web PKI trust store.
const CHAIN: &str = r#"-----BEGIN CERTIFICATE-----
MIIBszCCAVmgAwIBAgIUUg3keFcU1xXWK8BNVb1KynPulV8wCgYIKoZIzj0EAwIw
JjEkMCIGA1UEAwwbUnVzdGxzIFJvYnVzdCBSb290IC0gUnVuZyAyMCAXDTc1MDEw
MTAwMDAwMFoYDzQwOTYwMTAxMDAwMDAwWjAhMR8wHQYDVQQDDBZyY2dlbiBzZWxm
IHNpZ25lZCBjZXJ0MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEud6w4gtZ0xbw
J3E69SSMy5TZfdIifl9L5ZY+hgEe4UiUsBWS32f6Y5NR5Jo8FO1f6o13b3+FvVHR
EHCGdvppL6NoMGYwFQYDVR0RBA4wDIIKZm9vYmFyLmNvbTAdBgNVHSUEFjAUBggr
BgEFBQcDAQYIKwYBBQUHAwIwHQYDVR0OBBYEFELvxbj5tD75n4pYFvJyr+c8qVEi
MA8GA1UdEwEB/wQFMAMBAQAwCgYIKoZIzj0EAwIDSAAwRQIhALxSSdUsrRFnwNMu
/doBqI8i8u5HdohVAheFTDwObkOMAiASSjULUtkWSD15u/7Sr01Wm9J1MpqW1pob
BVqU3CNRlA==
-----END CERTIFICATE-----
-----BEGIN CERTIFICATE-----
MIIBiTCCATCgAwIBAgIUHWiVYIvMMWoZEFYvSz46COf2FqowCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSUnVzdGxzIFJvYnVzdCBSb290MCAXDTc1MDEwMTAwMDAwMFoY
DzQwOTYwMTAxMDAwMDAwWjAmMSQwIgYDVQQDDBtSdXN0bHMgUm9idXN0IFJvb3Qg
LSBSdW5nIDIwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATAOCcBD7dXjmAZ3te5
D47cCJ9ec93PWv7BKYIL826CJsKfXQOGrBTthLm77hXLhHu6uv8E5QXNLZpfowLQ
Do1ao0MwQTAPBgNVHQ8BAf8EBQMDB4QAMB0GA1UdDgQWBBRdza76r11Ok9vRmlg6
Nn/wL/N+jTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCIFmZrXeK
hnfkahocvkhhNT3cDv1LWf6WBoFaCiBwZXFPAiARaKRiSCMG7PCHmSqFe82TBVmL
odHGogAVax1Dh/aYAA==
-----END CERTIFICATE-----
"#;

const KEY: &str = r#"-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgTbAQpfjAT46fgF4B
mP15n37woNG5ZNJmwcqsred/7tmhRANCAAS53rDiC1nTFvAncTr1JIzLlNl90iJ+
X0vllj6GAR7hSJSwFZLfZ/pjk1HkmjwU7V/qjXdvf4W9UdEQcIZ2+mkv
-----END PRIVATE KEY-----
"#;

#[cfg(unix)]
mod video_download_policy {
    use super::*;
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::transport_http_wire::transport::polling::{
        JsonVideoPollingProtocol, PollingOptions, submit_and_poll,
    };
    use aiperf_core::transport_sdk::proxy::ProxyConfig;
    use aiperf_engine::transports::endpoint_binding::{
        HttpEndpointRequest, MetadataHttpEndpointBinding, prepare_request,
    };
    use std::time::Duration;
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

    trait VideoIo: AsyncRead + AsyncWrite + Unpin + Send {}
    impl<T: AsyncRead + AsyncWrite + Unpin + Send> VideoIo for T {}

    enum Listener {
        Tcp(TcpListener),
        Unix(tokio::net::UnixListener),
    }

    impl Listener {
        async fn accept(&self) -> Box<dyn VideoIo> {
            match self {
                Self::Tcp(listener) => Box::new(listener.accept().await.unwrap().0),
                Self::Unix(listener) => Box::new(listener.accept().await.unwrap().0),
            }
        }
    }

    async fn request(stream: &mut (dyn VideoIo + 'static)) -> String {
        let mut bytes = Vec::new();
        let end = loop {
            let mut chunk = [0; 4096];
            let count = stream.read(&mut chunk).await.unwrap();
            assert!(count > 0 && bytes.len() < 1024 * 1024);
            bytes.extend_from_slice(&chunk[..count]);
            if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                break end + 4;
            }
        };
        let headers = String::from_utf8(bytes[..end].to_vec()).unwrap();
        let length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .unwrap_or(0);
        assert!(length < 1024 * 1024);
        while bytes.len() < end + length {
            let mut chunk = [0; 4096];
            let count = stream.read(&mut chunk).await.unwrap();
            assert!(count > 0);
            bytes.extend_from_slice(&chunk[..count]);
        }
        headers
    }

    async fn accept_request(listener: &Listener, proxy: bool) -> (Box<dyn VideoIo>, String) {
        let mut stream = tokio::time::timeout(Duration::from_secs(3), listener.accept())
            .await
            .unwrap();
        if proxy {
            let connect = request(stream.as_mut()).await.to_ascii_lowercase();
            assert!(connect.starts_with("connect "), "{connect}");
            assert!(connect.contains("proxy-authorization: basic "), "{connect}");
            stream
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .await
                .unwrap();
        }
        let headers = request(stream.as_mut()).await;
        (stream, headers)
    }

    async fn reply(stream: &mut (dyn VideoIo + 'static), body: &[u8]) {
        reply_with_content_type(stream, body, "application/json").await;
    }

    async fn reply_with_content_type(
        stream: &mut (dyn VideoIo + 'static),
        body: &[u8],
        content_type: &str,
    ) {
        stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();
    }

    #[test]
    fn native_video_binding_preserves_lexical_credential_origin_before_idna() {
        run_local(async {
            // The injected DNS lookup makes both lexical spellings reach the
            // same capture server without modifying DNS or host configuration.
            for content_host in [Some("xn--bcher-kva.example"), Some("bücher.example"), None] {
                let source = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = source.local_addr().unwrap();
                let base_urls = vec![format!("http://bücher.example:{}", address.port())];
                let content_url =
                    content_host.map(|host| format!("http://{host}:{}/content", address.port()));
                let source = Listener::Tcp(source);
                let server = tokio::spawn(async move {
                    let (mut submit, headers) = accept_request(&source, false).await;
                    assert!(
                        headers
                            .to_ascii_lowercase()
                            .contains("authorization: bearer lexical-key")
                    );
                    reply(submit.as_mut(), br#"{"id":"j1"}"#).await;
                    drop(submit);
                    let (mut poll, _) = accept_request(&source, false).await;
                    reply(poll.as_mut(), serde_json::to_vec(&serde_json::json!({"id":"j1", "status":"completed", "url":content_url})).unwrap().as_slice()).await;
                    drop(poll);
                    let (mut download, headers) = accept_request(&source, false).await;
                    reply_with_content_type(download.as_mut(), b"video-bytes", "video/mp4").await;
                    headers.to_ascii_lowercase()
                });
                let endpoint = EndpointRegistry::builtin()
                    .unwrap()
                    .prepare(
                        &aiperf_core::registry::registry_id::RegistryId::new("video_generation")
                            .unwrap(),
                        RawEndpointConfig {
                            download_video_content: true,
                            ..RawEndpointConfig::default()
                        },
                    )
                    .unwrap();
                let binding = MetadataHttpEndpointBinding::from_prepared(
                    endpoint.as_ref(),
                    &base_urls,
                    "fixture-model",
                );
                let prepared = prepare_request(
                    &binding,
                    &mut HttpEndpointRequest {
                        body: Bytes::from_static(br#"{"model":"fixture-model","prompt":"test"}"#)
                            .into(),
                        headers: aiperf_core::model::exchange::headers::HeaderList::from([(
                            "Authorization",
                            "Bearer lexical-key",
                        )]),
                        parameters: QueryParams::new(),
                        endpoint_path: None,
                        streaming: false,
                        correlation_id: Some("lexical-session".into()),
                        request_id: Some("lexical-request".into()),
                        is_final_turn: true,
                        cancel_after_ns: None,
                        url_index: None,
                        reuse: ConnectionReuseStrategy::Pooled,
                    },
                )
                .await
                .unwrap();
                assert!(prepared.url().as_str().contains("xn--bcher-kva.example"));
                assert_eq!(
                    prepared.request_config().credential_origin_url.as_deref(),
                    Some(base_urls[0].as_str())
                );
                let clock: Rc<dyn Clock> = RealClock::new();
                let transport = transport_with_fixed_lookup(
                    clock.clone(),
                    ClientConfig {
                        total_timeout_ns: Some(2_000_000_000),
                        ..ClientConfig::default()
                    },
                    address,
                );
                let mut record =
                    aiperf_core::model::exchange::measure::RequestRecord::started(clock.now_ns());
                prepared
                    .dispatch(&transport, clock, &binding, &mut |_, _| true, &mut record)
                    .await;
                assert!(record.error.is_none(), "{:?}", record.error);
                let headers = server.await.unwrap();
                if content_host == Some("xn--bcher-kva.example") {
                    for name in [
                        "authorization:",
                        "x-request-id:",
                        "x-correlation-id:",
                        "x-session-affinity:",
                    ] {
                        assert!(!headers.contains(name), "{headers}");
                    }
                } else {
                    assert!(
                        headers.contains("authorization: bearer lexical-key"),
                        "{headers}"
                    );
                }
            }
        });
    }

    #[test]
    fn video_download_scoped_connection_policies_refuse_foreign_and_allow_same_origin() {
        run_local(async {
            // Disabled TLS verification is deliberately absent: the oracle
            // honors `AIPERF_HTTP_SSL_VERIFY=false` on a foreign hop, so it is
            // not a refusal. See
            // `disabled_tls_verification_does_not_refuse_a_foreign_content_hop`.
            for policy in [
                "prepared TLS policy",
                "Unix-socket routing",
                "authenticated proxy policy",
            ] {
                for foreign in [true, false] {
                    let directory = tempfile::tempdir().unwrap();
                    let socket = directory.path().join("video.sock");
                    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let address = tcp.local_addr().unwrap();
                    let destination = TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let destination_address = destination.local_addr().unwrap();
                    let is_uds = policy == "Unix-socket routing";
                    let is_proxy = policy == "authenticated proxy policy";
                    let source = if is_uds {
                        Listener::Unix(tokio::net::UnixListener::bind(&socket).unwrap())
                    } else {
                        Listener::Tcp(tcp)
                    };
                    let source_url = if is_uds || is_proxy {
                        "http://video-origin.example:4444/v1/videos".to_owned()
                    } else {
                        format!("http://{address}/v1/videos")
                    };
                    let content_url = if foreign {
                        format!("http://{destination_address}/content")
                    } else {
                        format!("{source_url}/j1/content")
                    };
                    let server = tokio::spawn(async move {
                        let (mut submit, headers) = accept_request(&source, is_proxy).await;
                        assert!(headers.starts_with("POST /v1/videos "), "{headers}");
                        reply(submit.as_mut(), br#"{"id":"j1"}"#).await;
                        drop(submit);
                        let (mut poll, headers) = accept_request(&source, is_proxy).await;
                        assert!(headers.starts_with("GET /v1/videos/j1 "), "{headers}");
                        reply(poll.as_mut(), serde_json::to_vec(&serde_json::json!({"id":"j1", "status":"completed", "url":content_url})).unwrap().as_slice()).await;
                        drop(poll);
                        if foreign {
                            // UDS and proxy dispatch could hit the original socket
                            // rather than the named foreign TCP destination.
                            assert!(
                                tokio::time::timeout(Duration::from_millis(150), source.accept())
                                    .await
                                    .is_err(),
                                "foreign download redialed scoped transport under {policy}"
                            );
                            None
                        } else {
                            let (mut download, headers) = accept_request(&source, is_proxy).await;
                            assert!(
                                headers.starts_with("GET /v1/videos/j1/content "),
                                "{headers}"
                            );
                            assert!(
                                headers
                                    .to_ascii_lowercase()
                                    .contains("authorization: bearer policy-key")
                            );
                            reply_with_content_type(download.as_mut(), b"video-bytes", "video/mp4")
                                .await;
                            Some(headers)
                        }
                    });
                    let mut client = ClientConfig {
                        total_timeout_ns: Some(2_000_000_000),
                        ..ClientConfig::default()
                    };
                    match policy {
                        "prepared TLS policy" => {
                            client.prepared_tls = Some(
                                PreparedTlsClientConfig::from_provider_pem(
                                    Some(CHAIN.as_bytes()),
                                    None,
                                    None,
                                )
                                .unwrap(),
                            )
                        }
                        "Unix-socket routing" => {
                            client.uds_path = Some(socket.to_string_lossy().into_owned())
                        }
                        "authenticated proxy policy" => {
                            client.proxy = ProxyConfig::parse(&format!(
                                "http://fixture-user:fixture-pass@{address}"
                            ))
                        }
                        _ => unreachable!(),
                    }
                    let clock: Rc<dyn Clock> = RealClock::new();
                    let transport = HttpTransport::new(clock.clone(), client);
                    let config =
                        RequestConfig::new(source_url).header("Authorization", "Bearer policy-key");
                    let result = submit_and_poll(
                        &transport,
                        clock,
                        &config,
                        Bytes::from_static(b"{}"),
                        PollingOptions {
                            timeout_ns: 5_000_000_000,
                            interval_ns: 1,
                            download_content: true,
                            max_redirects: 5,
                        },
                        &JsonVideoPollingProtocol,
                    )
                    .await;
                    if foreign {
                        let error = result.record.error.unwrap();
                        assert!(error.message.contains(policy), "{}", error.message);
                        assert!(
                            error.message.contains("same-origin content URL")
                                && error.message.contains("omit --download-video-content"),
                            "{}",
                            error.message
                        );
                        assert!(
                            !error.message.contains(&destination_address.to_string()),
                            "{}",
                            error.message
                        );
                        assert!(result.downloaded_content.is_none());
                        assert!(server.await.unwrap().is_none());
                        assert!(
                            tokio::time::timeout(Duration::from_millis(150), destination.accept())
                                .await
                                .is_err(),
                            "foreign TCP dispatch occurred under {policy}"
                        );
                    } else {
                        assert!(result.record.error.is_none(), "{:?}", result.record.error);
                        assert_eq!(
                            result.downloaded_content,
                            Some(Bytes::from_static(b"video-bytes"))
                        );
                        assert!(server.await.unwrap().is_some());
                    }
                }
            }
        });
    }

    /// A foreign content hop inherits the configured TLS-verification policy:
    /// the oracle honors `AIPERF_HTTP_SSL_VERIFY=false` on a foreign hop, so
    /// the download proceeds (dialed direct) rather than being refused.
    #[test]
    fn disabled_tls_verification_does_not_refuse_a_foreign_content_hop() {
        run_local(async {
            let source = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let source_address = source.local_addr().unwrap();
            let destination = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let destination_address = destination.local_addr().unwrap();
            let source = Listener::Tcp(source);
            let destination = Listener::Tcp(destination);
            let source_url = format!("http://{source_address}/v1/videos");
            let content_url = format!("http://{destination_address}/content");
            let server = tokio::spawn(async move {
                let (mut submit, _) = accept_request(&source, false).await;
                reply(submit.as_mut(), br#"{"id":"j1"}"#).await;
                drop(submit);
                let (mut poll, _) = accept_request(&source, false).await;
                reply(
                    poll.as_mut(),
                    serde_json::to_vec(&serde_json::json!({
                        "id": "j1", "status": "completed", "url": content_url
                    }))
                    .unwrap()
                    .as_slice(),
                )
                .await;
                drop(poll);
                // The foreign hop is reached directly, and only the
                // User-Agent allowlist survives the credential reduction.
                let (mut download, headers) = accept_request(&destination, false).await;
                assert!(headers.starts_with("GET /content "), "{headers}");
                assert!(
                    !headers.to_ascii_lowercase().contains("authorization:"),
                    "{headers}"
                );
                reply_with_content_type(download.as_mut(), b"video-bytes", "video/mp4").await;
            });
            let client = ClientConfig {
                total_timeout_ns: Some(2_000_000_000),
                ssl_verify: false,
                ..ClientConfig::default()
            };
            let clock: Rc<dyn Clock> = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), client);
            let config =
                RequestConfig::new(source_url).header("Authorization", "Bearer policy-key");
            let result = submit_and_poll(
                &transport,
                clock,
                &config,
                Bytes::from_static(b"{}"),
                PollingOptions {
                    timeout_ns: 5_000_000_000,
                    interval_ns: 1,
                    download_content: true,
                    max_redirects: 5,
                },
                &JsonVideoPollingProtocol,
            )
            .await;
            assert!(result.record.error.is_none(), "{:?}", result.record.error);
            assert_eq!(
                result.downloaded_content,
                Some(Bytes::from_static(b"video-bytes"))
            );
            server.await.unwrap();
        });
    }
}

struct FixedLookup(SocketAddr);

#[async_trait::async_trait(?Send)]
impl HostLookup for FixedLookup {
    async fn lookup(
        &self,
        _host: &str,
        _port: u16,
    ) -> Result<Vec<SocketAddr>, aiperf_core::model::exchange::measure::ErrorDetails> {
        Ok(vec![self.0])
    }
}

fn transport_with_fixed_lookup(
    clock: Rc<dyn Clock>,
    config: ClientConfig,
    address: SocketAddr,
) -> HttpTransport {
    let resolver = CachingDnsResolver::new(Rc::new(FixedLookup(address)));
    HttpTransport::with_connection_manager(
        clock,
        config,
        Rc::new(ConnectionPool::with_resolver(Rc::new(resolver))),
    )
}

async fn spawn_untrusted_https(
    require_client_auth: bool,
    alpn_protocols: &[&[u8]],
    serve_h2: bool,
) -> (String, SocketAddr, tokio::task::JoinHandle<()>) {
    // HTTP and gRPC features link different rustls crypto providers, so install
    // the HTTP provider explicitly for process-global test builders.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let certificates = CertificateDer::pem_slice_iter(CHAIN.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    let key = PrivateKeyDer::from_pem_slice(KEY.as_bytes()).unwrap();
    let builder = rustls::ServerConfig::builder();
    let mut server_config = if require_client_auth {
        let mut roots = rustls::RootCertStore::empty();
        for certificate in CertificateDer::pem_slice_iter(CHAIN.as_bytes()) {
            roots.add(certificate.unwrap()).unwrap();
        }
        let verifier = rustls::server::WebPkiClientVerifier::builder(Arc::new(roots))
            .build()
            .unwrap();
        builder
            .with_client_cert_verifier(verifier)
            .with_single_cert(certificates, key)
            .unwrap()
    } else {
        builder
            .with_no_client_auth()
            .with_single_cert(certificates, key)
            .unwrap()
    };
    server_config.alpn_protocols = alpn_protocols
        .iter()
        .map(|protocol| protocol.to_vec())
        .collect();
    let acceptor = TlsAcceptor::from(Arc::new(server_config));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();

    let task = tokio::task::spawn_local(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let acceptor = acceptor.clone();
            tokio::task::spawn_local(async move {
                let Ok(tls) = acceptor.accept(stream).await else {
                    return;
                };
                let service = service_fn(|_request: Request<hyper::body::Incoming>| async {
                    Ok::<_, Infallible>(
                        Response::builder()
                            .header("content-type", "application/json")
                            .body(Full::new(Bytes::from_static(b"{\"ok\":true}")))
                            .unwrap(),
                    )
                });
                if serve_h2 {
                    let _ = hyper::server::conn::http2::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    )
                    .serve_connection(TokioIo::new(tls), service)
                    .await;
                } else {
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(tls), service)
                        .await;
                }
            });
        }
    });
    (
        format!("https://foobar.com:{}/health", address.port()),
        address,
        task,
    )
}

// --- HTTP/2 over TLS is negotiated with ALPN --------------------------------

/// Selecting `http/1.1` prevents h2 on this connection, even when the server
/// also supports h2. The run must refuse after TLS negotiation rather than
/// driving the h2 preface into a peer that will read it as garbage and
/// reporting the opaque `send: http2 error` that failure produces much later.
#[test]
fn http2_prior_knowledge_names_the_negotiated_alpn_when_the_server_selects_http1() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::http2_prior_knowledge_names_the_negotiated_alpn_when_the_server_selects_http1"
        ),
        &[],
    ) {
        return;
    }
    run_local(async {
        // Both protocols are supported, but the server prefers HTTP/1.1.
        let (url, address, server) =
            spawn_untrusted_https(false, &[b"http/1.1", b"h2"], false).await;
        let prepared =
            PreparedTlsClientConfig::from_provider_pem(Some(CHAIN.as_bytes()), None, None).unwrap();
        let transport = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http2PriorKnowledge,
                prepared_tls: Some(prepared),
                ..ClientConfig::default()
            },
            address,
        );
        let record = transport.get(&RequestConfig::new(url)).await;
        assert!(record.status.is_none());
        let error = record
            .error
            .expect("a server that negotiated http/1.1 cannot serve h2");
        assert!(
            error.message.contains("negotiated ALPN"),
            "the error must name the negotiation, got: {}",
            error.message
        );
        assert!(
            error.message.contains("http/1.1"),
            "the error must name the protocol the server selected, got: {}",
            error.message
        );
        assert!(
            error.message.contains("requires HTTP/2"),
            "the error must say what the run demanded, got: {}",
            error.message
        );
        assert_eq!(error.report_type(), "ClientConnectorSSLError");
        assert_eq!(error.kind, ErrorKind::Connect);
        assert!(error.message.contains("configure the server to select h2"));
        assert!(error.message.contains("or disable endpoint.http2"));
        assert!(!error.message.contains("does not offer h2"));
        server.abort();
    });
}

#[test]
fn http2_prior_knowledge_accepts_selected_h2_and_absent_alpn() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::http2_prior_knowledge_accepts_selected_h2_and_absent_alpn"
        ),
        &[],
    ) {
        return;
    }
    run_local(async {
        for protocols in [vec![b"h2".as_slice()], Vec::new()] {
            let (url, address, server) = spawn_untrusted_https(false, &protocols, true).await;
            let prepared =
                PreparedTlsClientConfig::from_provider_pem(Some(CHAIN.as_bytes()), None, None)
                    .unwrap();
            let record = transport_with_fixed_lookup(
                RealClock::new(),
                ClientConfig {
                    http_version: HttpVersion::Http2PriorKnowledge,
                    prepared_tls: Some(prepared),
                    ..ClientConfig::default()
                },
                address,
            )
            .get(&RequestConfig::new(url))
            .await;
            assert!(
                !record.has_error(),
                "ALPN {protocols:?}: {:?}",
                record.error
            );
            assert_eq!(record.status, Some(200), "ALPN {protocols:?}");
            server.abort();
        }
    });
}

#[test]
fn ssl_verify_rejects_untrusted_chain_and_no_verify_accepts_it() {
    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let request = RequestConfig::new(url);
        let verified_clock: Rc<dyn Clock> = RealClock::new();
        let verified = transport_with_fixed_lookup(
            verified_clock,
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                ssl_verify: true,
                ..ClientConfig::default()
            },
            address,
        )
        .get(&request)
        .await;
        assert_eq!(
            verified.error.as_ref().map(|error| error.kind),
            Some(ErrorKind::Connect)
        );
        assert!(verified.status.is_none());

        let insecure_clock: Rc<dyn Clock> = RealClock::new();
        let insecure = transport_with_fixed_lookup(
            insecure_clock,
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                ssl_verify: false,
                ..ClientConfig::default()
            },
            address,
        )
        .get(&request)
        .await;
        assert!(
            !insecure.has_error(),
            "no-verify request failed: {:?}",
            insecure.error
        );
        assert_eq!(insecure.status, Some(200));

        server.abort();
    });
}

fn native_trust_environment_accepts_private_ca(test_name: &str, variable: &str) {
    let directory = tempfile::tempdir().unwrap();
    let bundle = directory.path().join("private-ca.pem");
    std::fs::write(&bundle, CHAIN).unwrap();
    if variable == "SSL_CERT_DIR" {
        let root = rustls::pki_types::CertificateDer::pem_slice_iter(CHAIN.as_bytes())
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
            .into_iter()
            .last()
            .unwrap();
        // `ef21e5b4.0` is the entry OpenSSL itself writes for this root
        // (`openssl rehash` under OpenSSL 3.0.22 links `ef21e5b4.0` to it), so the
        // live connector is proven against OpenSSL's naming, not only against
        // the native hash it must agree with.
        assert_eq!(
            aiperf_core::transport_sdk::tls::openssl_hash::openssl_subject_hash(root.as_ref()),
            Some(0xef21_e5b4)
        );
        let certificate = directory.path().join("root.pem");
        std::fs::write(&certificate, CHAIN).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&certificate, directory.path().join("ef21e5b4.0")).unwrap();
        #[cfg(not(unix))]
        std::fs::copy(&certificate, directory.path().join("ef21e5b4.0")).unwrap();
    }
    let other_variable = if variable == "SSL_CERT_FILE" {
        "SSL_CERT_DIR"
    } else {
        "SSL_CERT_FILE"
    };
    let trust_path = if variable == "SSL_CERT_FILE" {
        bundle.as_path()
    } else {
        directory.path()
    };
    if aiperf_test_support::isolation::ran_in_child(
        test_name,
        &[(variable, trust_path.to_str()), (other_variable, None)],
    ) {
        return;
    }

    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let record = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                ssl_verify: true,
                prepared_tls: None,
                ..ClientConfig::default()
            },
            address,
        )
        .get(&RequestConfig::new(url))
        .await;
        assert!(
            record.error.is_none(),
            "{variable} must trust the private CA: {:?}",
            record.error
        );
        assert_eq!(record.status, Some(200));
        server.abort();
    });
}

#[test]
fn ssl_cert_file_trusts_a_private_ca_on_the_live_connector() {
    native_trust_environment_accepts_private_ca(
        concat!(
            module_path!(),
            "::ssl_cert_file_trusts_a_private_ca_on_the_live_connector"
        ),
        "SSL_CERT_FILE",
    );
}

#[test]
fn ssl_cert_dir_trusts_a_private_ca_on_the_live_connector() {
    native_trust_environment_accepts_private_ca(
        concat!(
            module_path!(),
            "::ssl_cert_dir_trusts_a_private_ca_on_the_live_connector"
        ),
        "SSL_CERT_DIR",
    );
}

#[test]
fn ssl_cert_dir_does_not_trust_an_unindexed_private_ca() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("private-ca.pem"), CHAIN).unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ssl_cert_dir_does_not_trust_an_unindexed_private_ca"
        ),
        &[
            ("SSL_CERT_FILE", None),
            ("SSL_CERT_DIR", directory.path().to_str()),
        ],
    ) {
        return;
    }

    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let record =
            transport_with_fixed_lookup(RealClock::new(), ClientConfig::default(), address)
                .get(&RequestConfig::new(url))
                .await;
        assert_eq!(
            record.error.as_ref().map(|error| error.kind),
            Some(ErrorKind::Connect),
            "an unindexed CA file must not become an OpenSSL trust anchor"
        );
        assert_eq!(record.status, None);
        server.abort();
    });
}

#[test]
fn ssl_cert_dir_requires_zero_based_collision_indexes() {
    let directory = tempfile::tempdir().unwrap();
    let root = rustls::pki_types::CertificateDer::pem_slice_iter(CHAIN.as_bytes())
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
        .into_iter()
        .last()
        .unwrap();
    let hash =
        aiperf_core::transport_sdk::tls::openssl_hash::openssl_subject_hash(root.as_ref()).unwrap();
    std::fs::write(directory.path().join(format!("{hash:08x}.1")), CHAIN).unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ssl_cert_dir_requires_zero_based_collision_indexes"
        ),
        &[
            ("SSL_CERT_FILE", None),
            ("SSL_CERT_DIR", directory.path().to_str()),
        ],
    ) {
        return;
    }

    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let record =
            transport_with_fixed_lookup(RealClock::new(), ClientConfig::default(), address)
                .get(&RequestConfig::new(url))
                .await;
        assert_eq!(
            record.error.as_ref().map(|error| error.kind),
            Some(ErrorKind::Connect),
            "OpenSSL never probes collision index 1 when index 0 is absent"
        );
        assert_eq!(record.status, None);
        server.abort();
    });
}

#[test]
fn empty_ssl_cert_file_refuses_the_live_connector() {
    let directory = tempfile::tempdir().unwrap();
    let empty = directory.path().join("empty.pem");
    std::fs::write(&empty, "").unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::empty_ssl_cert_file_refuses_the_live_connector"
        ),
        &[("SSL_CERT_FILE", empty.to_str()), ("SSL_CERT_DIR", None)],
    ) {
        return;
    }

    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let record =
            transport_with_fixed_lookup(RealClock::new(), ClientConfig::default(), address)
                .get(&RequestConfig::new(url))
                .await;
        assert_eq!(
            record.error.as_ref().map(|error| error.kind),
            Some(ErrorKind::Connect),
            "an explicitly empty trust file must fail the verified handshake"
        );
        assert_eq!(record.status, None);
        server.abort();
    });
}

#[test]
fn authored_trust_replaces_the_ssl_cert_file_store_on_the_live_connector() {
    let directory = tempfile::tempdir().unwrap();
    let ambient = directory.path().join("ambient-ca.pem");
    std::fs::write(&ambient, CHAIN).unwrap();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::authored_trust_replaces_the_ssl_cert_file_store_on_the_live_connector"
        ),
        &[("SSL_CERT_FILE", ambient.to_str()), ("SSL_CERT_DIR", None)],
    ) {
        return;
    }

    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let unrelated =
            rcgen::generate_simple_self_signed(["unrelated.invalid".to_owned()]).unwrap();
        let prepared = PreparedTlsClientConfig::from_provider_pem(
            Some(unrelated.cert.pem().as_bytes()),
            None,
            None,
        )
        .unwrap();
        let record = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                prepared_tls: Some(prepared),
                ..ClientConfig::default()
            },
            address,
        )
        .get(&RequestConfig::new(url))
        .await;
        assert_eq!(
            record.error.as_ref().map(|error| error.kind),
            Some(ErrorKind::Connect),
            "the authored trust bundle must not inherit the ambient CA"
        );
        assert_eq!(record.status, None);
        server.abort();
    });
}

#[test]
fn provider_trust_roots_are_injected_into_the_live_rustls_connector() {
    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let prepared =
            PreparedTlsClientConfig::from_provider_pem(Some(CHAIN.as_bytes()), None, None).unwrap();
        assert!(!format!("{prepared:?}").contains("BEGIN CERTIFICATE"));
        let transport = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                prepared_tls: Some(prepared),
                ..ClientConfig::default()
            },
            address,
        );
        let record = transport.get(&RequestConfig::new(url)).await;
        assert!(
            !record.has_error(),
            "custom-trust request failed: {:?}",
            record.error
        );
        assert_eq!(record.status, Some(200));
        server.abort();
    });
}

#[test]
fn provider_mtls_identity_is_required_and_injected() {
    run_local(async {
        let (url, address, server) = spawn_untrusted_https(true, &[b"http/1.1"], false).await;
        let trust_only =
            PreparedTlsClientConfig::from_provider_pem(Some(CHAIN.as_bytes()), None, None).unwrap();
        let without_identity = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                prepared_tls: Some(trust_only),
                ..ClientConfig::default()
            },
            address,
        )
        .get(&RequestConfig::new(url.clone()))
        .await;
        assert!(without_identity.has_error());

        let mtls = PreparedTlsClientConfig::from_provider_pem(
            Some(CHAIN.as_bytes()),
            Some(CHAIN.as_bytes()),
            Some(KEY.as_bytes()),
        )
        .unwrap();
        let with_identity = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                prepared_tls: Some(mtls),
                ..ClientConfig::default()
            },
            address,
        )
        .get(&RequestConfig::new(url))
        .await;
        assert!(
            !with_identity.has_error(),
            "mTLS request failed: {:?}",
            with_identity.error
        );
        assert_eq!(with_identity.status, Some(200));
        server.abort();
    });
}

// --- Authored endpoint TLS material -------------------------------
//
// These drive the full authored surface: PEM files on disk → wire BenchmarkRun
// endpoint fields → `validate_endpoint_profiles_v2` → the validated profile's
// `ClientConfig` → a live HTTPS dial. The registry unit tests cover the
// fail-closed rejection matrix; here a real handshake proves the resolved
// policy is the one the connector honors.

fn authored_tls_run(url: &str, material: serde_json::Value) -> BenchmarkRun {
    // The strict endpoint wire requires every materialized member; the fixture
    // authors the dialect, URL, streaming and TLS material over the endpoint
    // owner's declared defaults.
    let mut endpoint = serde_json::to_value(
        aiperf_core::config::model::endpoint::Endpoint::materialized("chat", vec![url.to_owned()]),
    )
    .expect("the materialized endpoint encodes");
    let base = endpoint.as_object_mut().expect("endpoint object");
    base.insert("streaming".to_owned(), serde_json::json!(true));
    base.extend(material.as_object().expect("material object").clone());
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "authored-tls", "artifact_dir": "/tmp/authored-tls",
        "cli_command": null, "label": "authored-tls", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": endpoint, "transport": {"type": "http"},
            "datasets": [{"type": "synthetic", "entries": 1,
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"mean": 1.0, "stddev": 0.0}},
                "sampling": "sequential", "turn_delay_ratio": 1.0}],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": false, "seamless": false, "requests": 1}]
        }
    }))
    .expect("typed authored-TLS run")
}

fn validated_client(run: &BenchmarkRun) -> ClientConfig {
    let profiles = validate_endpoint_profiles_v2(run, &EndpointRegistry::builtin().unwrap())
        .expect("authored TLS profile validates");
    profiles.into_iter().next().expect("one profile").client
}

#[test]
fn authored_ca_bundle_reaches_the_live_connector_through_profile_validation() {
    run_local(async {
        let (url, address, server) = spawn_untrusted_https(false, &[b"http/1.1"], false).await;
        let directory = tempfile::tempdir().expect("tls material directory");
        let ca_path = directory.path().join("ca.pem");
        std::fs::write(&ca_path, CHAIN).expect("write CA bundle");
        let run = authored_tls_run(
            &url,
            serde_json::json!({"ssl_ca_bundle_path": ca_path.to_str().expect("utf8 path")}),
        );

        let client = validated_client(&run);
        assert!(client.prepared_tls.is_some());
        let record = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                ..client
            },
            address,
        )
        .get(&RequestConfig::new(url))
        .await;
        assert!(
            !record.has_error(),
            "authored-CA request failed: {:?}",
            record.error
        );
        assert_eq!(record.status, Some(200));
        server.abort();
    });
}

#[test]
fn authored_mtls_identity_reaches_the_live_connector_through_profile_validation() {
    run_local(async {
        let (url, address, server) = spawn_untrusted_https(true, &[b"http/1.1"], false).await;
        let directory = tempfile::tempdir().expect("tls material directory");
        let ca_path = directory.path().join("ca.pem");
        let cert_path = directory.path().join("cert.pem");
        let key_path = directory.path().join("key.pem");
        std::fs::write(&ca_path, CHAIN).expect("write CA bundle");
        std::fs::write(&cert_path, CHAIN).expect("write client certificate");
        std::fs::write(&key_path, KEY).expect("write client key");

        // Trust without a client identity validates, but the server refuses
        // the handshake.
        let trust_only = validated_client(&authored_tls_run(
            &url,
            serde_json::json!({"ssl_ca_bundle_path": ca_path.to_str().expect("utf8 path")}),
        ));
        let without_identity = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                ..trust_only
            },
            address,
        )
        .get(&RequestConfig::new(url.clone()))
        .await;
        assert!(without_identity.has_error());

        let mtls = validated_client(&authored_tls_run(
            &url,
            serde_json::json!({
                "ssl_ca_bundle_path": ca_path.to_str().expect("utf8 path"),
                "ssl_client_cert_path": cert_path.to_str().expect("utf8 path"),
                "ssl_client_key_path": key_path.to_str().expect("utf8 path"),
            }),
        ));
        let with_identity = transport_with_fixed_lookup(
            RealClock::new(),
            ClientConfig {
                http_version: HttpVersion::Http1Only,
                ..mtls
            },
            address,
        )
        .get(&RequestConfig::new(url))
        .await;
        assert!(
            !with_identity.has_error(),
            "authored-mTLS request failed: {:?}",
            with_identity.error
        );
        assert_eq!(with_identity.status, Some(200));
        server.abort();
    });
}
