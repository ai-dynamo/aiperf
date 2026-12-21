// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real TLS/cleartext same-port controls for registry credential transport.

use super::*;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _};

struct Reply {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: &'static str,
}

impl Reply {
    fn ok(body: &'static str) -> Self {
        Self {
            status: 200,
            headers: Vec::new(),
            body,
        }
    }

    fn redirect(location: String) -> Self {
        Self {
            status: 307,
            headers: vec![("Location", location)],
            body: "",
        }
    }

    fn challenge(realm: String) -> Self {
        Self {
            status: 401,
            headers: vec![("WWW-Authenticate", format!("Bearer realm=\"{realm}\""))],
            body: "",
        }
    }
}

struct Server {
    origin: Url,
    certificate: reqwest::Certificate,
    requests: Arc<Mutex<Vec<(bool, String)>>>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn answer<S: AsyncRead + AsyncWrite + Unpin>(
    mut stream: S,
    is_tls: bool,
    origin: &Url,
    requests: &Mutex<Vec<(bool, String)>>,
    handler: &impl Fn(&Url, &str) -> Reply,
) {
    let mut bytes = Vec::new();
    while !bytes.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        if stream.read(&mut byte).await.expect("request read") == 0 {
            return;
        }
        bytes.push(byte[0]);
        assert!(bytes.len() <= 16 * 1024, "bounded test request");
    }
    let request = String::from_utf8(bytes).expect("request headers");
    requests
        .lock()
        .expect("requests")
        .push((is_tls, request.clone()));
    let reply = handler(origin, &request);
    let mut response = format!("HTTP/1.1 {} Test\r\n", reply.status);
    for (name, value) in reply.headers {
        response.push_str(&format!("{name}: {value}\r\n"));
    }
    response.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        reply.body.len(),
        reply.body
    ));
    stream.write_all(response.as_bytes()).await.expect("reply");
    stream.shutdown().await.expect("close reply");
}

/// One listener accepts both protocols, so only the scheme changes on downgrade.
async fn server(handler: impl Fn(&Url, &str) -> Reply + Send + Sync + 'static) -> Server {
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).expect("certificate");
    let config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .expect("TLS versions")
    .with_no_client_auth()
    .with_single_cert(
        vec![cert.der().clone()],
        rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
    )
    .expect("TLS server");
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("listener");
    let origin = Url::parse(&format!(
        "https://{}/",
        listener.local_addr().expect("address")
    ))
    .expect("origin");
    let certificate = reqwest::Certificate::from_der(cert.der()).expect("test root");
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = requests.clone();
    let base = origin.clone();
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept");
            let mut first = [0];
            if stream.peek(&mut first).await.expect("protocol peek") == 0 {
                continue;
            }
            if first[0] == 0x16 {
                let stream = acceptor
                    .accept(stream)
                    .await
                    .expect("validated TLS handshake");
                answer(stream, true, &base, &recorded, &handler).await;
            } else {
                answer(stream, false, &base, &recorded, &handler).await;
            }
        }
    });
    Server {
        origin,
        certificate,
        requests,
        task,
    }
}

fn reference(server: &Server) -> RegistryReference {
    RegistryReference::parse(&format!("{}/team/images:tag", server.origin.authority()))
        .expect("reference")
}

/// Only trust roots/proxy settings differ from the production transport builder.
/// No test-base override or plaintext allowance is installed here.
fn client(servers: &[&Server]) -> RegistryClient {
    let host = servers[0].origin.authority();
    let document =
        serde_json::to_vec(&serde_json::json!({"auths": {host: {"auth": "dGVzdDp0ZXN0"}}}))
            .expect("credentials");
    let mut client = RegistryClient::from_docker_auths(&document).expect("client");
    let mut builder = RegistryClient::client_builder().no_proxy();
    for server in servers {
        builder = builder.add_root_certificate(server.certificate.clone());
    }
    client.client = builder.build().expect("trusted TLS client");
    client
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
}

#[derive(Clone, Copy)]
enum Downgrade {
    Basic,
    Bearer,
    Token,
}

async fn downgrade_is_refused(mode: Downgrade) {
    let registry = server(move |origin, request| {
        let path = request.split_whitespace().nth(1).expect("path");
        if path == "/tls-hop" {
            let mut plain = origin.join("plain").expect("plain target");
            plain.set_scheme("http").expect("scheme-only change");
            return Reply::redirect(plain.to_string());
        }
        if path == "/plain" {
            return Reply::ok("{}");
        }
        if path.starts_with("/token") {
            return match mode {
                Downgrade::Token => {
                    Reply::redirect(origin.join("tls-hop").expect("hop").to_string())
                }
                _ => Reply::ok(r#"{"token":"dummy-bearer"}"#),
            };
        }
        if matches!(mode, Downgrade::Basic)
            || request
                .to_ascii_lowercase()
                .contains("authorization: bearer ")
        {
            Reply::redirect(origin.join("tls-hop").expect("hop").to_string())
        } else {
            Reply::challenge(origin.join("token").expect("realm").to_string())
        }
    })
    .await;
    let result = client(&[&registry])
        .manifest_exists(&reference(&registry))
        .await;
    let requests = registry.requests.lock().expect("requests");
    // A plain transport completes /plain before returning, so this assertion
    // observes the disclosure, rather than merely asserting a late error.
    assert!(
        requests.iter().all(|(is_tls, _)| *is_tls),
        "a downgrade sent a plaintext request (possibly with Authorization)"
    );
    assert!(
        matches!(result, Err(RegistryClientError::Unavailable)),
        "transport must reject the redirect"
    );
    let expected = match mode {
        Downgrade::Basic => 2,
        Downgrade::Bearer => 4,
        Downgrade::Token => 3,
    };
    assert_eq!(
        requests.len(),
        expected,
        "every intended TLS hop was reached"
    );
    assert!(
        requests[0]
            .1
            .to_ascii_lowercase()
            .contains("authorization: basic ")
    );
    let last = requests
        .last()
        .expect("TLS redirect reached")
        .1
        .to_ascii_lowercase();
    let scheme = if matches!(mode, Downgrade::Bearer) {
        "bearer"
    } else {
        "basic"
    };
    assert!(
        last.contains(&format!("authorization: {scheme} ")),
        "credential reached the final TLS hop"
    );
}

#[test]
fn a_registry_basic_redirect_never_sends_plaintext_on_the_same_port() {
    runtime().block_on(downgrade_is_refused(Downgrade::Basic));
}

#[test]
fn a_registry_bearer_redirect_never_sends_plaintext_on_the_same_port() {
    runtime().block_on(downgrade_is_refused(Downgrade::Bearer));
}

#[test]
fn a_token_service_redirect_never_sends_plaintext_on_the_same_port() {
    runtime().block_on(downgrade_is_refused(Downgrade::Token));
}

#[test]
fn https_auth_delegation_canonicalization_and_cdn_redirects_still_work() {
    runtime().block_on(async {
        let tokens = server(|origin, request| {
            if request.starts_with("GET /token?") {
                Reply::redirect(origin.join("issued").expect("token redirect").to_string())
            } else {
                Reply::ok(r#"{"token":"dummy-bearer"}"#)
            }
        })
        .await;
        let cdn = server(|_, _| Reply::ok("{}")).await;
        let realm = tokens.origin.join("token").expect("realm").to_string();
        let storage = cdn.origin.join("manifest").expect("CDN").to_string();
        let registry = server(move |origin, request| {
            if request.starts_with("GET /v2/") {
                Reply::redirect(origin.join("canonical").expect("canonical").to_string())
            } else if request
                .to_ascii_lowercase()
                .contains("authorization: bearer ")
            {
                Reply::redirect(storage.clone())
            } else {
                Reply::challenge(realm.clone())
            }
        })
        .await;
        assert!(
            client(&[&registry, &tokens, &cdn])
                .manifest_exists(&reference(&registry))
                .await
                .expect("HTTPS flow")
        );
        let token_requests = tokens.requests.lock().expect("tokens");
        assert_eq!(token_requests.len(), 2, "TLS token redirect followed");
        assert!(token_requests.iter().all(|(tls, request)| {
            *tls && request
                .to_ascii_lowercase()
                .contains("authorization: basic ")
        }));
        assert!(
            token_requests[0]
                .1
                .contains("scope=repository%3Ateam%2Fimages%3Apull")
        );
        let registry_requests = registry.requests.lock().expect("registry");
        assert_eq!(registry_requests.len(), 4);
        assert!(registry_requests.iter().all(|(tls, _)| *tls));
        assert!(
            registry_requests[3]
                .1
                .to_ascii_lowercase()
                .contains("authorization: bearer ")
        );
        let cdn_requests = cdn.requests.lock().expect("CDN");
        assert_eq!(cdn_requests.len(), 1);
        assert!(cdn_requests[0].0);
        assert!(
            !cdn_requests[0]
                .1
                .to_ascii_lowercase()
                .contains("authorization:")
        );
    });
}
