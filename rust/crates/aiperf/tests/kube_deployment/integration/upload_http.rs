// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP upload and filesystem custody integration proofs.

use aiperf::kube::deployment::results::{
    key::EvalKey,
    store::digest,
    upload::{EvalResultsUploader, UploadError, UploadTarget},
};
use aiperf_eval::model::report::generation::{
    GENERATION_SCHEMA, JournalPrefix, ProjectionIdentity, PublicBlob,
};
use aiperf_eval::model::report::generation::{
    POINTER_SCHEMA, PublicMember, ReportGeneration, ReportPointer,
};
use sha2::Digest as _;
use std::io::{Read as _, Seek as _, Write as _};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn manifest_bytes(generation: u64, json: &[u8], markdown: &[u8]) -> Vec<u8> {
    let manifest = ReportGeneration {
        schema: GENERATION_SCHEMA.to_owned(),
        generation,
        projection: ProjectionIdentity {
            projector: aiperf_eval::model::report::generation::PROJECTOR.to_owned(),
            rendering_version: "0.1.0".to_owned(),
            auxiliary_sha256: digest(b"auxiliary"),
            plan_sha256: digest(b"plan"),
            journal_prefixes: vec![JournalPrefix {
                generation: 0,
                content: PublicBlob {
                    bytes: 8,
                    sha256: digest(b"journal!"),
                },
            }],
            members: [
                (
                    PublicMember::ReportJson,
                    PublicBlob {
                        bytes: json.len() as u64,
                        sha256: digest(json),
                    },
                ),
                (
                    PublicMember::ReportMarkdown,
                    PublicBlob {
                        bytes: markdown.len() as u64,
                        sha256: digest(markdown),
                    },
                ),
            ]
            .into_iter()
            .collect(),
        },
    };
    serde_json::to_vec(&manifest).unwrap()
}

fn public_dir(
    generation: u64,
    json: &[u8],
    markdown: &[u8],
) -> (tempfile::TempDir, std::path::PathBuf, ReportPointer) {
    let root = tempfile::tempdir().unwrap();
    // Canonical like the publisher-validated production path: no symlinked
    // ancestors (macOS /var would otherwise trip the upload preflight).
    let public = root.path().canonicalize().unwrap().join("public");
    std::fs::create_dir_all(public.join("generations")).unwrap();
    std::fs::create_dir_all(public.join("blobs")).unwrap();
    let manifest = manifest_bytes(generation, json, markdown);
    std::fs::write(
        public
            .join("generations")
            .join(format!("{generation}.json")),
        &manifest,
    )
    .unwrap();
    std::fs::write(public.join("blobs").join(digest(json)), json).unwrap();
    std::fs::write(public.join("blobs").join(digest(markdown)), markdown).unwrap();
    let pointer = ReportPointer {
        schema: POINTER_SCHEMA.to_owned(),
        generation,
        manifest_sha256: digest(&manifest),
    };
    (root, public, pointer)
}

fn token_file() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("token"), "header.payload.signature").unwrap();
    dir
}

fn target() -> UploadTarget {
    UploadTarget {
        eval: EvalKey::new("evals-a", "run-1", &"a".repeat(36)).unwrap(),
        writer_epoch: 7,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Recorded {
    method: String,
    path: String,
    authorization: Option<String>,
    epoch: Option<String>,
    body: Vec<u8>,
    body_bytes: u64,
    body_sha256: String,
}

struct Fixture {
    origin: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Fixture {
    fn serve(handler: impl Fn(&Recorded) -> (u16, Vec<u8>) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread = {
            let requests = Arc::clone(&requests);
            let shutdown = Arc::clone(&shutdown);
            std::thread::spawn(move || {
                let handler = handler;
                while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    stream.set_nonblocking(false).unwrap();
                    let Some(recorded) = read_request(&mut stream) else {
                        continue;
                    };
                    let (status, body) = handler(&recorded);
                    requests.lock().unwrap().push(recorded);
                    let reason = if status == 200 { "OK" } else { "Error" };
                    let response = format!(
                        "HTTP/1.1 {status} {reason}\r\ncontent-length: {}\r\nconnection: close\r\ncontent-type: application/json\r\n\r\n",
                        body.len()
                    );
                    if stream.write_all(response.as_bytes()).is_ok() {
                        let _ = stream.write_all(&body);
                    }
                }
            })
        };
        Self {
            origin,
            requests,
            shutdown,
            handle: Some(thread),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn read_request(stream: &mut std::net::TcpStream) -> Option<Recorded> {
    let mut head = Vec::new();
    let mut byte = [0_u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if head.len() > 64 * 1024 || stream.read(&mut byte).ok()? != 1 {
            return None;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).ok()?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let method = parts.next()?.to_owned();
    let path = parts.next()?.to_owned();
    let mut authorization = None;
    let mut epoch = None;
    let mut length = 0_usize;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':')?;
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "authorization" => authorization = Some(value.to_owned()),
            "x-aiperf-eval-writer-epoch" => epoch = Some(value.to_owned()),
            "content-length" => length = value.parse().ok()?,
            _ => {}
        }
    }
    let mut body = Vec::new();
    let mut hash = sha2::Sha256::new();
    let mut remaining = length;
    let mut buffer = [0; 64 * 1024];
    while remaining != 0 {
        let limit = remaining.min(buffer.len());
        stream.read_exact(&mut buffer[..limit]).ok()?;
        hash.update(&buffer[..limit]);
        // Small control fixtures retain exact bytes; large member fixtures
        // retain only length/hash, just like the real streaming consumer.
        if length <= 1 << 20 {
            body.extend_from_slice(&buffer[..limit]);
        }
        remaining -= limit;
    }
    Some(Recorded {
        method,
        path,
        authorization,
        epoch,
        body,
        body_bytes: length as u64,
        body_sha256: format!("{:x}", hash.finalize()),
    })
}

fn uploader(fixture: &Fixture, tokens: &tempfile::TempDir) -> EvalResultsUploader {
    EvalResultsUploader::new(&fixture.origin, tokens.path().join("token")).unwrap()
}

#[tokio::test]
async fn upload_pushes_manifest_then_members_with_writer_claims() {
    let (_public, public_path, pointer) = public_dir(0, b"{}", b"report");
    let tokens = token_file();
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let report = uploader(&fixture, &tokens)
        .upload(&target(), &pointer, &public_path)
        .await
        .unwrap();
    assert!(!report.manifest_held);
    assert_eq!(
        report.uploaded,
        vec![PublicMember::ReportJson, PublicMember::ReportMarkdown]
    );
    assert!(report.held.is_empty());
    let requests = fixture.requests.lock().unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].method, "GET");
    assert_eq!(
        requests[0].path,
        format!(
            "/api/v1/evals/evals-a/run-1/{}/generations/0",
            "a".repeat(36)
        )
    );
    assert_eq!(requests[1].method, "PUT");
    assert!(requests[1].path.ends_with("/generations/0/manifest"));
    assert!(requests[2].path.ends_with("/members/report.json"));
    assert!(requests[3].path.ends_with("/members/report.md"));
    for request in &requests[1..] {
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer header.payload.signature")
        );
        assert_eq!(request.epoch.as_deref(), Some("7"));
    }
    assert_eq!(requests[1].body, manifest_bytes(0, b"{}", b"report"));
    assert_eq!(requests[2].body, b"{}");
    assert_eq!(requests[3].body, b"report");
}

#[tokio::test]
async fn upload_streams_a_private_verified_snapshot_of_any_size() {
    let (_root, public, mut pointer) = public_dir(0, b"{}", b"report");
    let length = (32 << 20) + 1;
    let mut input = tempfile::tempfile().unwrap();
    std::io::copy(&mut std::io::repeat(b'x').take(length), &mut input).unwrap();
    input.rewind().unwrap();
    let mut hash = sha2::Sha256::new();
    let mut buffer = [0; 64 * 1024];
    loop {
        let count = input.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    let identity = PublicBlob {
        bytes: length,
        sha256: format!("{:x}", hash.finalize()),
    };
    let blob = public.join("blobs").join(&identity.sha256);
    input.rewind().unwrap();
    std::io::copy(&mut input, &mut std::fs::File::create(&blob).unwrap()).unwrap();
    let mut manifest: ReportGeneration =
        serde_json::from_slice(&manifest_bytes(0, b"{}", b"report")).unwrap();
    manifest
        .projection
        .members
        .insert(PublicMember::ReportJson, identity.clone());
    let manifest = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(public.join("generations/0.json"), &manifest).unwrap();
    pointer.manifest_sha256 = digest(&manifest);
    let fixture = Fixture::serve(move |request| {
        if request.method == "GET" {
            // The preflight has already captured both private snapshots.
            // Mutating the original inode must not alter the request body.
            std::fs::write(&blob, b"corrupt after verification").unwrap();
        }
        (200, b"{}".to_vec())
    });
    let tokens = token_file();
    let report = uploader(&fixture, &tokens)
        .upload(&target(), &pointer, &public)
        .await
        .unwrap();
    assert_eq!(report.uploaded.len(), 2);
    let requests = fixture.requests.lock().unwrap();
    let member = requests
        .iter()
        .find(|request| request.path.ends_with("/members/report.json"))
        .unwrap();
    assert_eq!(member.body_bytes, length);
    assert_eq!(member.body_sha256, identity.sha256);
    assert!(
        member.body.is_empty(),
        "fixture must not collect the large member"
    );
}

#[tokio::test]
async fn invalid_members_never_reach_the_wire() {
    for bytes in [b"{".as_slice(), b"{}extra".as_slice(), b"[]".as_slice()] {
        let (_root, public, pointer) = public_dir(0, b"{}", b"report");
        std::fs::write(public.join("blobs").join(digest(b"{}")), bytes).unwrap();
        let tokens = token_file();
        let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
        assert!(matches!(
            uploader(&fixture, &tokens)
                .upload(&target(), &pointer, &public)
                .await,
            Err(UploadError::Identity)
        ));
        assert!(fixture.requests.lock().unwrap().is_empty());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn linked_member_and_ancestor_never_reach_the_wire() {
    for link_ancestor in [false, true] {
        let (_root, public, pointer) = public_dir(0, b"{}", b"report");
        let outside = tempfile::tempdir().unwrap();
        if link_ancestor {
            std::fs::rename(public.join("blobs"), outside.path().join("blobs")).unwrap();
            std::os::unix::fs::symlink(outside.path().join("blobs"), public.join("blobs")).unwrap();
        } else {
            let blob = public.join("blobs").join(digest(b"{}"));
            std::fs::remove_file(&blob).unwrap();
            std::fs::write(outside.path().join("member"), b"{}").unwrap();
            std::os::unix::fs::symlink(outside.path().join("member"), blob).unwrap();
        }
        let tokens = token_file();
        let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
        assert!(
            uploader(&fixture, &tokens)
                .upload(&target(), &pointer, &public)
                .await
                .is_err()
        );
        assert!(fixture.requests.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn held_members_are_not_resent() {
    let (_public, public_path, pointer) = public_dir(0, b"{}", b"report");
    let tokens = token_file();
    let status = serde_json::json!({
        "manifestSha256": pointer.manifest_sha256,
        "members": {
            "report.json": {"held": true, "sha256": digest(b"{}"), "bytes": 2},
            "report.md": {"held": true, "sha256": digest(b"report"), "bytes": 6},
        },
        "state": "provisional",
    });
    let body = status.to_string().into_bytes();
    let fixture = Fixture::serve(move |recorded| {
        if recorded.method == "GET" {
            (200, body.clone())
        } else {
            (500, Vec::new())
        }
    });
    let report = uploader(&fixture, &tokens)
        .upload(&target(), &pointer, &public_path)
        .await
        .unwrap();
    assert!(report.manifest_held);
    assert!(report.uploaded.is_empty());
    assert_eq!(report.held.len(), 2);
    assert_eq!(fixture.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn refused_conflict_and_unavailable_are_classified() {
    for (status, retryable) in [
        (401_u16, false),
        (403, false),
        (409, false),
        (422, false),
        (500, true),
    ] {
        let (_public, public_path, pointer) = public_dir(0, b"{}", b"report");
        let tokens = token_file();
        let fixture = Fixture::serve(move |_| (status, Vec::new()));
        let error = uploader(&fixture, &tokens)
            .upload(&target(), &pointer, &public_path)
            .await
            .unwrap_err();
        assert_eq!(error.is_retryable(), retryable, "status {status}");
    }
}

#[tokio::test]
async fn bytes_failing_the_pointer_identity_never_reach_the_wire() {
    let (_public, public_path, mut pointer) = public_dir(0, b"{}", b"report");
    pointer.manifest_sha256 = digest(b"different");
    let tokens = token_file();
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    let error = uploader(&fixture, &tokens)
        .upload(&target(), &pointer, &public_path)
        .await
        .unwrap_err();
    assert!(matches!(error, UploadError::Identity));
    assert!(fixture.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn malformed_or_missing_tokens_refuse_before_any_request() {
    let (_public, public_path, pointer) = public_dir(0, b"{}", b"report");
    let tokens = tempfile::tempdir().unwrap();
    std::fs::write(tokens.path().join("token"), "trailing\n").unwrap();
    let fixture = Fixture::serve(|_| (200, b"{}".to_vec()));
    assert!(matches!(
        uploader(&fixture, &tokens)
            .upload(&target(), &pointer, &public_path)
            .await,
        Err(UploadError::Refused)
    ));
    assert_eq!(fixture.requests.lock().unwrap().len(), 1);
}

/// Upload to the private-CA HTTPS peer from inside the isolated child, whose
/// trust environment the calling test selected. Returns the upload outcome
/// and the peer, which records every request received after a completed
/// handshake.
async fn upload_over_private_tls(
    pki: &aiperf_test_support::private_tls::PrivatePki,
) -> (
    Result<aiperf::kube::deployment::results::upload::UploadReport, UploadError>,
    aiperf_test_support::private_tls::TlsPeer,
) {
    let (_public, public_path, pointer) = public_dir(0, b"{}", b"report");
    let tokens = token_file();
    let peer =
        aiperf_test_support::private_tls::TlsPeer::serve(pki.server_config(false), |_, _| {
            (200, b"{}".to_vec())
        });
    let outcome = EvalResultsUploader::new(&peer.origin(), tokens.path().join("token"))
        .unwrap()
        .upload(&target(), &pointer, &public_path)
        .await;
    (outcome, peer)
}

/// The uploader trusts a results service that only a private CA anchors when
/// `SSL_CERT_FILE` names that CA. The default WebPKI roots never contained it,
/// so this upload completing proves the shared transport-SDK store is in use.
#[tokio::test]
async fn upload_trusts_the_private_ca_named_by_ssl_cert_file() {
    use aiperf_test_support::private_tls::{TrustSelection, isolated};
    let Some(pki) = isolated(
        concat!(
            module_path!(),
            "::upload_trusts_the_private_ca_named_by_ssl_cert_file"
        ),
        TrustSelection::PrivateCa,
        &[],
    ) else {
        return;
    };
    let (outcome, peer) = upload_over_private_tls(&pki).await;
    let report = outcome.unwrap();
    assert_eq!(
        report.uploaded,
        vec![PublicMember::ReportJson, PublicMember::ReportMarkdown]
    );
    let requests = peer.requests();
    assert_eq!(
        requests
            .iter()
            .map(|request| (
                request.method.as_str(),
                request.path.rsplit('/').next().unwrap()
            ))
            .collect::<Vec<_>>(),
        vec![
            ("GET", "0"),
            ("PUT", "manifest"),
            ("PUT", "report.json"),
            ("PUT", "report.md"),
        ]
    );
    for request in &requests[1..] {
        assert_eq!(
            request.authorization.as_deref(),
            Some("Bearer header.payload.signature")
        );
    }
}

/// An emptied `SSL_CERT_FILE` replaces the whole store with no fallback: the
/// handshake to the private-CA results service fails, so the uploader sends
/// no request at all and the bearer token never reaches the peer.
#[tokio::test]
async fn upload_with_an_empty_ssl_cert_file_sends_no_request_and_no_bearer() {
    use aiperf_test_support::private_tls::{TrustSelection, isolated};
    let Some(pki) = isolated(
        concat!(
            module_path!(),
            "::upload_with_an_empty_ssl_cert_file_sends_no_request_and_no_bearer"
        ),
        TrustSelection::Empty,
        &[],
    ) else {
        return;
    };
    let (outcome, peer) = upload_over_private_tls(&pki).await;
    assert!(matches!(outcome, Err(UploadError::Unavailable)));
    assert!(
        peer.connections() > 0,
        "the uploader must have dialed the peer"
    );
    assert_eq!(peer.requests(), Vec::new());
}

/// A valid but unrelated CA in `SSL_CERT_FILE` does not anchor the peer: the
/// override narrows trust to exactly what it names.
#[tokio::test]
async fn upload_with_an_unrelated_ssl_cert_file_sends_no_request_and_no_bearer() {
    use aiperf_test_support::private_tls::{TrustSelection, isolated};
    let Some(pki) = isolated(
        concat!(
            module_path!(),
            "::upload_with_an_unrelated_ssl_cert_file_sends_no_request_and_no_bearer"
        ),
        TrustSelection::UnrelatedCa,
        &[],
    ) else {
        return;
    };
    let (outcome, peer) = upload_over_private_tls(&pki).await;
    assert!(matches!(outcome, Err(UploadError::Unavailable)));
    assert!(peer.connections() > 0);
    assert_eq!(peer.requests(), Vec::new());
}

/// A trust refusal is diagnosable from the uploader's own warnings, through a
/// real handshake: against a peer only an unrelated CA would anchor, the
/// held-state GET and the manifest PUT each fail the handshake and each emit
/// exactly one warning naming rustls' `UnknownIssuer`. No request reaches the
/// peer, so the upload is `Unavailable` and the bearer token is never sent;
/// the warnings render neither the token nor the origin URL.
#[test]
fn upload_to_an_unrelated_ca_warns_unknown_issuer_once_per_refused_request() {
    use aiperf_test_support::private_tls::{TrustSelection, isolated};
    let Some(pki) = isolated(
        concat!(
            module_path!(),
            "::upload_to_an_unrelated_ca_warns_unknown_issuer_once_per_refused_request"
        ),
        TrustSelection::UnrelatedCa,
        &[],
    ) else {
        return;
    };
    let ((outcome, peer), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(upload_over_private_tls(&pki))
    });
    assert!(
        matches!(outcome, Err(UploadError::Unavailable)),
        "{outcome:?}"
    );
    assert!(
        peer.connections() > 0,
        "the uploader must have dialed the peer"
    );
    assert_eq!(peer.requests(), Vec::new());
    let warnings = logs
        .lines()
        .filter(|line| line.contains("eval results upload request failed"))
        .collect::<Vec<_>>();
    assert_eq!(warnings.len(), 2, "{logs}");
    for warning in &warnings {
        assert!(warning.contains("WARN"), "{warning}");
        assert!(
            warning.contains("error=\"TLS certificate failure (UnknownIssuer)\""),
            "{warning}"
        );
    }
    assert!(!logs.contains("header.payload.signature"), "{logs}");
    assert!(!logs.contains(&peer.origin()), "{logs}");
}

/// A hash-indexed `SSL_CERT_DIR` holding only the private CA, with
/// `SSL_CERT_FILE` removed, is the whole store: the upload completes.
#[tokio::test]
async fn upload_trusts_the_private_ca_indexed_in_ssl_cert_dir() {
    let Some(pki) = aiperf_test_support::private_tls::isolated_with(
        concat!(
            module_path!(),
            "::upload_trusts_the_private_ca_indexed_in_ssl_cert_dir"
        ),
        |pki| {
            let directory = pki.directory().join("hashed");
            std::fs::create_dir(&directory).unwrap();
            let hash = aiperf_core::transport_sdk::tls::openssl_hash::openssl_subject_hash(
                &pki.private_ca_der(),
            )
            .unwrap();
            std::fs::copy(pki.private_ca(), directory.join(format!("{hash:08x}.0"))).unwrap();
            vec![
                ("SSL_CERT_FILE".to_owned(), None),
                (
                    "SSL_CERT_DIR".to_owned(),
                    Some(directory.to_str().unwrap().to_owned()),
                ),
            ]
        },
    ) else {
        return;
    };
    let (outcome, peer) = upload_over_private_tls(&pki).await;
    outcome.unwrap();
    assert_eq!(peer.requests().len(), 4);
}

/// An empty `SSL_CERT_DIR` with `SSL_CERT_FILE` removed selects no roots and
/// no platform fallback: no request and no bearer token reach the peer.
#[tokio::test]
async fn upload_with_an_empty_ssl_cert_dir_sends_no_request_and_no_bearer() {
    let Some(pki) = aiperf_test_support::private_tls::isolated_with(
        concat!(
            module_path!(),
            "::upload_with_an_empty_ssl_cert_dir_sends_no_request_and_no_bearer"
        ),
        |pki| {
            let directory = pki.directory().join("empty-dir");
            std::fs::create_dir(&directory).unwrap();
            vec![
                ("SSL_CERT_FILE".to_owned(), None),
                (
                    "SSL_CERT_DIR".to_owned(),
                    Some(directory.to_str().unwrap().to_owned()),
                ),
            ]
        },
    ) else {
        return;
    };
    let (outcome, peer) = upload_over_private_tls(&pki).await;
    assert!(matches!(outcome, Err(UploadError::Unavailable)));
    assert!(peer.connections() > 0);
    assert_eq!(peer.requests(), Vec::new());
}
