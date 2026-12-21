// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real HTTPS fixtures for origin custody, authentication and exact byte acquisition.

use super::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

struct Request {
    method: String,
    target: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}
impl Reply {
    fn ok(bytes: &[u8]) -> Self {
        Self {
            status: 200,
            headers: Vec::new(),
            body: bytes.to_vec(),
        }
    }
    fn challenge(value: String) -> Self {
        Self {
            status: 401,
            headers: vec![("WWW-Authenticate".into(), value)],
            body: Vec::new(),
        }
    }
    fn redirect(location: String) -> Self {
        Self {
            status: 302,
            headers: vec![("Location".into(), location)],
            body: Vec::new(),
        }
    }
}
struct Server {
    origin: String,
    pem: Vec<u8>,
    seen: Arc<AtomicUsize>,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn server(handler: impl Fn(Request) -> Reply + Send + Sync + 'static) -> Server {
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
    let config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_no_client_auth()
    .with_single_cert(
        vec![cert.der().clone()],
        rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
    )
    .unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(config));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("https://{}", listener.local_addr().unwrap());
    let pem = cert.pem().into_bytes();
    let seen = Arc::new(AtomicUsize::new(0));
    let observed = seen.clone();
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let Ok(mut stream) = acceptor.accept(stream).await else {
                continue;
            };
            let mut bytes = Vec::new();
            while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                let mut buffer = [0_u8; 4096];
                let read = stream.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                bytes.extend_from_slice(&buffer[..read]);
                assert!(bytes.len() <= 128 * 1024);
            }
            if bytes.is_empty() {
                continue;
            }
            let header_end = bytes
                .windows(4)
                .position(|window| window == b"\r\n\r\n")
                .unwrap()
                + 4;
            let text = std::str::from_utf8(&bytes[..header_end]).unwrap();
            let mut lines = text.split("\r\n");
            let mut request_line = lines.next().unwrap().split_whitespace();
            let method = request_line.next().unwrap().to_owned();
            let target = request_line.next().unwrap().to_owned();
            let headers: BTreeMap<String, String> = lines
                .filter_map(|line| line.split_once(':'))
                .map(|(key, value)| (key.to_ascii_lowercase(), value.trim().to_owned()))
                .collect();
            let length: usize = headers
                .get("content-length")
                .map(|value| value.parse().unwrap())
                .unwrap_or(0);
            assert!(length <= 2 * 1024 * 1024);
            while bytes.len() < header_end + length {
                let mut buffer = [0; 4096];
                let count = stream.read(&mut buffer).await.unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&buffer[..count]);
            }
            let body = bytes[header_end..header_end + length].to_vec();
            observed.fetch_add(1, Ordering::SeqCst);
            let reply = handler(Request {
                method,
                target,
                headers,
                body,
            });
            let mut head = format!(
                "HTTP/1.1 {} Fixture\r\nContent-Length: {}\r\nConnection: close\r\n",
                reply.status,
                reply.body.len()
            );
            for (key, value) in reply.headers {
                head.push_str(&format!("{key}: {value}\r\n"));
            }
            head.push_str("\r\n");
            stream.write_all(head.as_bytes()).await.unwrap();
            // Integrity refusal may close a response before consuming its body.
            let _ = stream.write_all(&reply.body).await;
            let _ = stream.shutdown().await;
        }
    });
    Server {
        origin,
        pem,
        seen,
        task,
    }
}

fn client(
    server: &Server,
    credentials: Option<RegistryCredentials>,
    roots: &[u8],
) -> RegistryClient {
    RegistryClient::new(
        &server.origin,
        credentials,
        Duration::from_secs(10),
        Some(roots),
    )
    .unwrap()
}

#[test]
fn registry_requests_cannot_escape_repository_or_digest_components() {
    let client = RegistryClient::new(
        "https://registry.example",
        None,
        Duration::from_secs(10),
        None,
    )
    .unwrap();
    let digest = sha256(b"payload");
    for repository in [
        "../escape",
        "repo//part",
        "rePo",
        "repo/./part",
        "repo/%2fescape",
        "repo?x",
        "repo#fragment",
        "https://other/path",
        "repo:tag",
    ] {
        assert_eq!(
            client.url(repository, "blobs", &digest).err(),
            Some(RegistryError::Request)
        );
    }
    assert!(
        client
            .url("valid/repository", "blobs", "sha256:not-a-digest")
            .is_err()
    );
    assert_eq!(
        client
            .url("valid/repository", "blobs", &digest)
            .unwrap()
            .path(),
        format!("/v2/valid/repository/blobs/{digest}")
    );
}

#[tokio::test]
async fn verified_tls_exact_manifest_and_blob_bytes_and_identity_refusals() {
    let fixture = server(|_| Reply::ok(b"immutable bytes")).await;
    let client = client(&fixture, None, &fixture.pem);
    let digest = sha256(b"immutable bytes");
    assert_eq!(
        client
            .manifest("fixture/input", &digest, 100, "application/json")
            .await
            .unwrap(),
        b"immutable bytes"
    );
    let mut output = Vec::new();
    client
        .blob_to(
            "fixture/input",
            BlobRequest {
                digest: &digest,
                size: 15,
                maximum: 100,
            },
            &mut output,
        )
        .await
        .unwrap();
    assert_eq!(output, b"immutable bytes");
    assert_eq!(
        client
            .manifest("fixture/input", &digest, 3, "application/json")
            .await
            .err(),
        Some(RegistryError::Integrity)
    );
    assert_eq!(
        client
            .manifest(
                "fixture/input",
                &format!("sha256:{}", "0".repeat(64)),
                100,
                "application/json"
            )
            .await
            .err(),
        Some(RegistryError::Integrity)
    );
    assert_eq!(
        client
            .blob_to(
                "fixture/input",
                BlobRequest {
                    digest: &digest,
                    size: 14,
                    maximum: 100
                },
                &mut Vec::new()
            )
            .await
            .err(),
        Some(RegistryError::Integrity)
    );
    let untrusted =
        RegistryClient::new(&fixture.origin, None, Duration::from_secs(10), None).unwrap();
    assert_eq!(
        untrusted
            .manifest("fixture/input", &digest, 100, "application/json")
            .await
            .err(),
        Some(RegistryError::Transport)
    );
    assert!(RegistryClient::new("http://127.0.0.1", None, Duration::from_secs(10), None).is_err());
    assert!(std::ptr::eq(
        client.http_for(&Url::parse(&fixture.origin).unwrap()),
        &client.direct_http
    ));
}

#[tokio::test]
async fn basic_credentials_are_challenge_bound_and_diagnostics_are_redacted() {
    let fixture =
        server(
            |request| match request.headers.get("authorization").map(String::as_str) {
                None => Reply::challenge("Basic realm=\"fixture\"".into()),
                Some(value) => {
                    assert_eq!(value, "Basic dXNlcjpwYXNzd29yZA==");
                    Reply::ok(b"payload")
                }
            },
        )
        .await;
    let credentials = RegistryCredentials::basic(&fixture.origin, "user", "password", &[]).unwrap();
    let client = client(&fixture, Some(credentials), &fixture.pem);
    assert_eq!(
        client
            .manifest(
                "fixture/input",
                &sha256(b"payload"),
                100,
                "application/json"
            )
            .await
            .unwrap(),
        b"payload"
    );
    assert_eq!(fixture.seen.load(Ordering::SeqCst), 2);
    assert!(!format!("{client:?}").contains("password"));
    let wrong =
        RegistryCredentials::basic("https://wrong.example", "user", "password", &[]).unwrap();
    assert_eq!(
        RegistryClient::new(&fixture.origin, Some(wrong), Duration::from_secs(10), None).err(),
        Some(RegistryError::CredentialOrigin)
    );
}

#[tokio::test]
async fn private_cross_origin_tokens_require_explicit_authority_and_only_pull_scope() {
    let token = server(|request| {
        assert_eq!(
            request.headers.get("authorization").map(String::as_str),
            Some("Basic dXNlcjpwYXNzd29yZA==")
        );
        let target = Url::parse(&format!("https://unused.example{}", request.target)).unwrap();
        let scopes = target
            .query_pairs()
            .filter(|(key, _)| key == "scope")
            .map(|(_, value)| value.into_owned())
            .collect::<Vec<_>>();
        assert_eq!(scopes, ["repository:fixture/input:pull"]);
        Reply::ok(br#"{"token":"private-fixture-token"}"#)
    })
    .await;
    let realm = format!(
        "{}/token?scope=repository:foreign:push&service=wrong",
        token.origin
    );
    let registry = server(move |request| {
        if request.headers.get("authorization").map(String::as_str)
            == Some("Bearer private-fixture-token")
        {
            Reply::ok(b"manifest")
        } else {
            Reply::challenge(format!(
                "Bearer realm=\"{realm}\",service=\"fixture\",scope=\"repository:foreign:push\""
            ))
        }
    })
    .await;
    let roots = [registry.pem.as_slice(), token.pem.as_slice()].concat();
    let forbidden = RegistryCredentials::basic(&registry.origin, "user", "password", &[]).unwrap();
    assert_eq!(
        client(&registry, Some(forbidden), &roots)
            .manifest(
                "fixture/input",
                &sha256(b"manifest"),
                100,
                "application/json"
            )
            .await
            .err(),
        Some(RegistryError::CredentialOrigin)
    );
    assert_eq!(token.seen.load(Ordering::SeqCst), 0);
    let admitted =
        RegistryCredentials::basic(&registry.origin, "user", "password", &[&token.origin]).unwrap();
    let client = client(&registry, Some(admitted), &roots);
    assert_eq!(
        client
            .manifest(
                "fixture/input",
                &sha256(b"manifest"),
                100,
                "application/json"
            )
            .await
            .unwrap(),
        b"manifest"
    );
    assert_eq!(token.seen.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn blob_cdn_redirect_does_not_forward_registry_credentials() {
    let cdn = server(|request| {
        assert!(!request.headers.contains_key("authorization"));
        Reply::ok(b"blob")
    })
    .await;
    let destination = format!("{}/signed?private-fixture-query", cdn.origin);
    let registry = server(move |request| {
        if request.headers.contains_key("authorization") {
            Reply::redirect(destination.clone())
        } else {
            Reply::challenge("Basic realm=\"fixture\"".into())
        }
    })
    .await;
    let roots = [registry.pem.as_slice(), cdn.pem.as_slice()].concat();
    let credentials =
        RegistryCredentials::basic(&registry.origin, "user", "password", &[]).unwrap();
    let client = client(&registry, Some(credentials), &roots);
    let mut bytes = Vec::new();
    client
        .blob_to(
            "fixture/input",
            BlobRequest {
                digest: &sha256(b"blob"),
                size: 4,
                maximum: 4,
            },
            &mut bytes,
        )
        .await
        .unwrap();
    assert_eq!(bytes, b"blob");
    assert_eq!(cdn.seen.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn manifest_and_token_redirects_and_blob_downgrades_are_refused() {
    let destination = server(|_| Reply::ok(b"never contacted")).await;
    let location = format!("{}/secret", destination.origin);
    let registry = server(move |_| Reply::redirect(location.clone())).await;
    assert_eq!(
        client(&registry, None, &registry.pem)
            .manifest("fixture/input", &sha256(b"x"), 100, "application/json")
            .await
            .err(),
        Some(RegistryError::Http(302))
    );
    assert_eq!(destination.seen.load(Ordering::SeqCst), 0);
    let downgrade = server(|_| Reply::redirect("http://127.0.0.1:1/never".into())).await;
    assert_eq!(
        client(&downgrade, None, &downgrade.pem)
            .blob_to(
                "fixture/input",
                BlobRequest {
                    digest: &sha256(b"x"),
                    size: 1,
                    maximum: 1
                },
                &mut Vec::new()
            )
            .await
            .err(),
        Some(RegistryError::Transport)
    );
    let tokens = server(move |request| {
        if request.target.starts_with("/token") {
            Reply::redirect("https://not-contacted.invalid/token".into())
        } else {
            Reply::challenge(format!(
                "Bearer realm=\"https://{}/token\"",
                request.headers["host"]
            ))
        }
    })
    .await;
    assert_eq!(
        client(&tokens, None, &tokens.pem)
            .manifest("fixture/input", &sha256(b"x"), 100, "application/json")
            .await
            .err(),
        Some(RegistryError::Http(302))
    );
}

#[tokio::test]
async fn publication_roundtrip_adoption_and_operation_scoped_bearer_authentication() {
    use std::sync::Mutex;
    #[derive(Default)]
    struct State {
        origin: String,
        blobs: BTreeMap<String, Vec<u8>>,
        upload: Vec<u8>,
        manifest: Option<Vec<u8>>,
        writes: usize,
        scopes: Vec<String>,
    }
    let state = Arc::new(Mutex::new(State::default()));
    let shared = state.clone();
    let fixture = server(move |request| {
        let mut state = shared.lock().unwrap();
        if request.target.starts_with("/token?") {
            assert!(request.headers.get("authorization").is_some_and(|value| value.starts_with("Basic ")));
            let url = Url::parse(&format!("{}{}", state.origin, request.target)).unwrap();
            let scopes = url.query_pairs().filter(|(key, _)| key == "scope").map(|(_, value)| value.into_owned()).collect::<Vec<_>>();
            assert_eq!(scopes.len(), 1);
            let token = match scopes[0].as_str() {
                "repository:fixture/input:pull" => b"{\"token\":\"pull\"}".as_slice(),
                "repository:fixture/input:pull,push" => b"{\"token\":\"push\"}".as_slice(),
                _ => panic!("unexpected scope"),
            };
            state.scopes.extend(scopes);
            return Reply::ok(token);
        }
        let expected = if request.method == "GET" { "Bearer pull" } else { "Bearer push" };
        if request.headers.get("authorization").map(String::as_str) != Some(expected) {
            return Reply::challenge(format!("Bearer realm=\"{}/token?scope=repository:foreign:delete\",service=\"fixture\",scope=\"repository:*:*\"", state.origin));
        }
        if request.method != "GET" { state.writes += 1; }
        let not_found = || Reply { status: 404, headers: vec![], body: vec![] };
        if request.method == "GET" && request.target.contains("/blobs/sha256:") {
            let digest = request.target.rsplit('/').next().unwrap();
            return state.blobs.get(digest).map(|body| Reply::ok(body)).unwrap_or_else(not_found);
        }
        if request.method == "GET" && request.target.contains("/manifests/") {
            return state.manifest.as_ref().map(|body| Reply::ok(body)).unwrap_or_else(not_found);
        }
        let location = "/v2/fixture/input/blobs/uploads/session?state=retained";
        match request.method.as_str() {
            "POST" => { state.upload.clear(); Reply { status: 202, headers: vec![("Location".into(), location.into())], body: vec![] } }
            "PATCH" => { assert_eq!(request.target, location); state.upload.extend(request.body); Reply { status: 202, headers: vec![("Location".into(), location.into())], body: vec![] } }
            "PUT" if request.target.contains("/uploads/") => {
                let url = Url::parse(&format!("{}{}", state.origin, request.target)).unwrap();
                assert!(url.query_pairs().any(|(key, value)| key == "state" && value == "retained"));
                let digests = url.query_pairs().filter(|(key, _)| key == "digest").map(|(_, value)| value.into_owned()).collect::<Vec<_>>();
                assert_eq!(digests, [sha256(&state.upload)]);
                let body = std::mem::take(&mut state.upload);
                state.blobs.insert(digests[0].clone(), body);
                Reply { status: 201, headers: vec![("Docker-Content-Digest".into(), digests[0].clone())], body: vec![] }
            }
            "PUT" => {
                let digest = sha256(&request.body);
                assert!(request.target.ends_with(&digest));
                state.manifest = Some(request.body);
                Reply { status: 201, headers: vec![("Docker-Content-Digest".into(), digest)], body: vec![] }
            }
            _ => panic!("unexpected request"),
        }
    }).await;
    state.lock().unwrap().origin = fixture.origin.clone();
    let credentials =
        RegistryCredentials::basic(&fixture.origin, "fixture-user", "fixture-password", &[])
            .unwrap();
    let client = client(&fixture, Some(credentials), &fixture.pem);
    let bytes = vec![b'x'; 1024 * 1024 + 7];
    let digest = sha256(&bytes);
    let manifest = br#"{"artifactType":"fixture"}"#;
    for _ in 0..2 {
        client
            .publish_blob(
                "fixture/input",
                BlobRequest {
                    digest: &digest,
                    size: bytes.len() as u64,
                    maximum: bytes.len() as u64,
                },
                &mut std::io::Cursor::new(&bytes),
            )
            .await
            .unwrap();
        client
            .publish_manifest(
                "fixture/input",
                &sha256(manifest),
                manifest,
                1024,
                "application/vnd.oci.image.manifest.v1+json",
            )
            .await
            .unwrap();
    }
    let state = state.lock().unwrap();
    assert_eq!(state.writes, 5); // start, two chunks, completion, manifest; adoption writes nothing.
    assert!(
        state
            .scopes
            .contains(&"repository:fixture/input:pull".into())
    );
    assert!(
        state
            .scopes
            .contains(&"repository:fixture/input:pull,push".into())
    );
}

#[tokio::test]
async fn publication_refuses_foreign_upload_locations_and_unverified_adoption() {
    for location in [
        "https://elsewhere.invalid/private-upload",
        "/v2/foreign/blobs/uploads/session",
        "/v2/fixture/input/manifests/session",
        "http://127.0.0.1/private-upload",
    ] {
        let location = location.to_owned();
        let fixture = server(move |request| {
            if request.method == "GET" {
                Reply {
                    status: 404,
                    headers: vec![],
                    body: vec![],
                }
            } else {
                assert_eq!(request.method, "POST");
                Reply {
                    status: 202,
                    headers: vec![("Location".into(), location.clone())],
                    body: vec![],
                }
            }
        })
        .await;
        let client = client(&fixture, None, &fixture.pem);
        let error = client
            .publish_blob(
                "fixture/input",
                BlobRequest {
                    digest: &sha256(b"payload"),
                    size: 7,
                    maximum: 7,
                },
                &mut std::io::Cursor::new(b"payload"),
            )
            .await
            .unwrap_err();
        assert_eq!(error, RegistryError::CredentialOrigin);
        assert!(!error.to_string().contains("private-"));
        assert_eq!(fixture.seen.load(Ordering::SeqCst), 2);
    }
    let fixture = server(|_| Reply::ok(b"corrupt")).await;
    let client = client(&fixture, None, &fixture.pem);
    let result = client
        .publish_blob(
            "fixture/input",
            BlobRequest {
                digest: &sha256(b"payload"),
                size: 7,
                maximum: 7,
            },
            &mut std::io::Cursor::new(b"payload"),
        )
        .await;
    assert_eq!(result, Err(RegistryError::Integrity));
    let requests = fixture.seen.load(Ordering::SeqCst);
    assert_eq!(
        client
            .publish_blob(
                "fixture/input",
                BlobRequest {
                    digest: &sha256(b"payload"),
                    size: 7,
                    maximum: 7
                },
                &mut std::io::Cursor::new(b"changed")
            )
            .await,
        Err(RegistryError::Integrity)
    );
    assert_eq!(fixture.seen.load(Ordering::SeqCst), requests);
}

#[tokio::test]
async fn upload_failures_and_digest_claims_never_substitute_readback_proof() {
    for failure in 0..3 {
        let complete = Arc::new(AtomicUsize::new(0));
        let server_complete = complete.clone();
        let fixture = server(move |request| {
            let empty = |status, headers| Reply {
                status,
                headers,
                body: vec![],
            };
            match request.method.as_str() {
                "GET" if server_complete.load(Ordering::SeqCst) == 0 => empty(404, vec![]),
                "GET" => Reply::ok(b"corrupt"),
                "POST" => empty(
                    202,
                    vec![(
                        "Location".into(),
                        "/v2/fixture/input/blobs/uploads/session".into(),
                    )],
                ),
                "PATCH" if failure == 2 => empty(500, vec![]),
                "PATCH" => empty(
                    202,
                    vec![(
                        "Location".into(),
                        "/v2/fixture/input/blobs/uploads/session".into(),
                    )],
                ),
                "PUT" => {
                    server_complete.store(1, Ordering::SeqCst);
                    let digest = if failure == 0 {
                        sha256(b"wrong-ack")
                    } else {
                        sha256(b"payload")
                    };
                    empty(201, vec![("Docker-Content-Digest".into(), digest)])
                }
                "DELETE" => empty(204, vec![]),
                _ => panic!("unexpected fixture request"),
            }
        })
        .await;
        let client = client(&fixture, None, &fixture.pem);
        let error = client
            .publish_blob(
                "fixture/input",
                BlobRequest {
                    digest: &sha256(b"payload"),
                    size: 7,
                    maximum: 7,
                },
                &mut std::io::Cursor::new(b"payload"),
            )
            .await
            .unwrap_err();
        assert_eq!(
            error,
            if failure == 2 {
                RegistryError::Http(500)
            } else {
                RegistryError::Integrity
            }
        );
    }
    for bad_ack in [false, true] {
        let writes = Arc::new(AtomicUsize::new(0));
        let server_writes = writes.clone();
        let fixture = server(move |request| {
            if request.method == "GET" {
                return if server_writes.load(Ordering::SeqCst) == 0 {
                    Reply {
                        status: 404,
                        headers: vec![],
                        body: vec![],
                    }
                } else {
                    Reply::ok(b"corrupt manifest")
                };
            }
            assert_eq!(request.method, "PUT");
            server_writes.fetch_add(1, Ordering::SeqCst);
            Reply {
                status: 201,
                headers: vec![(
                    "Docker-Content-Digest".into(),
                    if bad_ack {
                        sha256(b"wrong")
                    } else {
                        sha256(b"manifest")
                    },
                )],
                body: vec![],
            }
        })
        .await;
        let client = client(&fixture, None, &fixture.pem);
        assert_eq!(
            client
                .publish_manifest(
                    "fixture/input",
                    &sha256(b"manifest"),
                    b"manifest",
                    1024,
                    "application/json"
                )
                .await,
            Err(RegistryError::Integrity)
        );
        assert_eq!(writes.load(Ordering::SeqCst), 1);
    }
}
