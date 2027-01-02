// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Product-level proof for explicit AWS SigV4 endpoint auth.
//!
//! `aiperf-mock-server` answers requests without surfacing the headers it
//! received, so these tests point `aiperf profile --endpoint-type chat
//! --auth-type sigv4` at an in-test raw TCP capture server and assert on the
//! exact bytes that left the process:
//!
//!   * every endpoint trial — both readiness probes (`GET /v1/models` and
//!     the inference probe under `--wait-for-model-mode both`) and every
//!     inference `POST /v1/chat/completions` — carries a freshly computed
//!     SigV4
//!     `Authorization` header scoped to the authored region/service, plus
//!     `x-amz-date`, plus `x-amz-security-token` when the resolved credentials
//!     carry a session token;
//!   * a changed body changes the signature — the signer re-signs each trial
//!     instead of caching one signature for the whole run;
//!   * an authored `--api-key` never reaches the wire: explicit SigV4 owns the
//!     `Authorization` header on every request path, including readiness;
//!   * with no resolvable credentials the run fails closed — non-zero exit, a
//!     redacted credential-resolution diagnostic, and zero requests captured
//!     (nothing leaves the process unsigned).
//!
//! Credentials are injected through the spawned process's environment (or a
//! temp credentials file) only; they never cross the protocol-v2 boundary.
//! Normal logging keeps them out of artifacts; explicit diagnostic controls
//! deliberately capture fake identifiers while still rejecting secrets.
//! The static keys below are the AWS
//! documentation's published example pair, matching the core transport-wire
//! SigV4 test (`sigv4.rs`).

use crate::common;
use common::*;

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MODEL: &str = "sigv4-capture-model";
const REGION: &str = "us-west-2";
const SERVICE: &str = "sagemaker";
/// The AWS documentation's published example credentials (not real secrets).
const ACCESS_KEY: &str = "AKIDEXAMPLE";
const SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";
const SESSION_TOKEN: &str = "AQoDYXdzEPTEXAMPLESESSIONTOKEN";
/// Distinct example key resolved through `--aws-profile`, so the profile test
/// proves the profile chain — not ambient environment credentials — signed.
const PROFILE_ACCESS_KEY: &str = "AKIDPROFILEE2EEXAMPLE";
const PROFILE_SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYPROFILEE2EKEY";
/// Bearer material that explicit SigV4 must keep off the wire entirely.
const LEAKED_API_KEY: &str = "sk-never-on-the-wire";

const REQUEST_COUNT: u32 = 6;
const CONCURRENCY: u32 = 2;

/// One raw HTTP request exactly as received on the socket. Cloned out of the
/// shared store so assertion panics cannot poison the mutex.
#[derive(Clone)]
struct CapturedRequest {
    method: String,
    path: String,
    /// Request line plus headers (everything up to the blank line).
    head: String,
    body: Vec<u8>,
}

impl CapturedRequest {
    /// First header value with this name, case-insensitively.
    fn header(&self, name: &str) -> Option<String> {
        self.head.lines().skip(1).find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(name)
                .then(|| value.trim().to_string())
        })
    }

    /// How many header lines carry this name (duplicate-credential guard).
    fn header_count(&self, name: &str) -> usize {
        self.head
            .lines()
            .skip(1)
            .filter(|line| {
                line.split_once(':')
                    .is_some_and(|(key, _)| key.trim().eq_ignore_ascii_case(name))
            })
            .count()
    }
}

/// A loopback HTTP/1.1 server that records the raw bytes of every request and
/// answers with the minimal bodies the chat endpoint and the readiness probe
/// need. SigV4 over cleartext HTTP is permitted only for exact loopback hosts,
/// which is precisely what this exercises.
struct CaptureServer {
    url: String,
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl CaptureServer {
    fn start(model: &'static str) -> Self {
        Self::start_with(model, None)
    }

    /// The same server answering every readiness request with `status` and
    /// `body`, so a signed probe rejection can be exercised end to end.
    fn start_rejecting(model: &'static str, status: u16, body: &'static str) -> Self {
        Self::start_with(model, Some((status, body)))
    }

    fn start_with(model: &'static str, rejection: Option<(u16, &'static str)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind capture server");
        let port = listener
            .local_addr()
            .expect("capture server address")
            .port();
        listener
            .set_nonblocking(true)
            .expect("capture listener nonblocking");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let accept_thread = {
            let requests = requests.clone();
            let shutdown = shutdown.clone();
            std::thread::spawn(move || {
                while !shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let requests = requests.clone();
                            // One thread per connection: a stalled read must
                            // never wedge the accept loop.
                            std::thread::spawn(move || {
                                handle_connection(stream, &requests, model, rejection);
                            });
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => break,
                    }
                }
            })
        };
        Self {
            url: format!("http://127.0.0.1:{port}"),
            requests,
            shutdown,
            accept_thread: Some(accept_thread),
        }
    }

    /// Snapshot of every request received so far, in arrival order.
    fn captured(&self) -> Vec<(String, String, String, Vec<u8>)> {
        self.requests
            .lock()
            .expect("capture store")
            .iter()
            .map(|request| {
                (
                    request.method.clone(),
                    request.path.clone(),
                    request.head.clone(),
                    request.body.clone(),
                )
            })
            .collect()
    }

    /// Cloned requests for assertion helpers.
    fn requests(&self) -> Vec<CapturedRequest> {
        self.requests.lock().expect("capture store").clone()
    }
}

impl Drop for CaptureServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(thread) = self.accept_thread.take() {
            let _ = thread.join();
        }
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn header_value(head: &str, name: &str) -> Option<usize> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        if key.trim().eq_ignore_ascii_case(name) {
            value.trim().parse().ok()
        } else {
            None
        }
    })
}

/// Read one request, record it, and answer with the minimal body the client
/// needs. `connection: close` keeps one request per connection so the test
/// never has to frame keep-alive streams.
fn handle_connection(
    mut stream: TcpStream,
    requests: &Arc<Mutex<Vec<CapturedRequest>>>,
    model: &str,
    rejection: Option<(u16, &'static str)>,
) {
    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > 256 * 1024 {
                    return;
                }
            }
            Err(_) => return,
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let content_length = header_value(&head, "content-length").unwrap_or(0);
    while buf.len() < head_end + content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => return,
        }
    }
    let body = buf[head_end..buf.len().min(head_end + content_length)].to_vec();
    let mut parts = head.lines().next().unwrap_or("").split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    requests
        .lock()
        .expect("capture store")
        .push(CapturedRequest {
            method: method.clone(),
            path: path.clone(),
            head,
            body,
        });

    let response_body = if let Some((status, body)) = rejection
        && (method == "POST" || (method == "GET" && path.starts_with("/v1/models")))
    {
        // A rejecting endpoint: answer the readiness request with the authored
        // status and body so the probe's classification runs on real wire
        // bytes, including the retained error body the 400 case depends on.
        let reason = match status {
            401 => "Unauthorized",
            403 => "Forbidden",
            _ => "Bad Request",
        };
        let response = format!(
            "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
        return;
    } else if method == "GET" && path.starts_with("/v1/models") {
        format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{model}\",\"object\":\"model\",\"created\":0,\"owned_by\":\"aiperf-sigv4-e2e\"}}]}}"
        )
    } else if method == "POST" {
        format!(
            "{{\"id\":\"chatcmpl-sigv4-e2e\",\"object\":\"chat.completion\",\"created\":1700000000,\
             \"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\
             \"content\":\"sigv4 capture reply\"}},\"finish_reason\":\"stop\"}}],\
             \"usage\":{{\"prompt_tokens\":8,\"completion_tokens\":3,\"total_tokens\":11}}}}"
        )
    } else {
        "{}".to_string()
    };
    let response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        response_body.len(),
        response_body
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

/// Assert one captured request carries a complete, correctly scoped SigV4
/// signature; return the signature for cross-request comparison.
fn assert_signed(request: &CapturedRequest, access_key: &str) -> String {
    let where_ = format!("{} {}", request.method, request.path);
    let authorization = request.header("authorization").unwrap_or_else(|| {
        panic!(
            "{where_} reached the wire without an Authorization header:\n{}",
            request.head
        )
    });
    assert_eq!(
        request.header_count("authorization"),
        1,
        "{where_} must carry exactly one Authorization header:\n{}",
        request.head
    );
    let amz_date = request
        .header("x-amz-date")
        .unwrap_or_else(|| panic!("{where_} is missing x-amz-date:\n{}", request.head));
    assert!(
        amz_date.len() == 16 && amz_date.ends_with('Z') && amz_date.as_bytes()[8] == b'T',
        "{where_}: x-amz-date must be basic ISO8601 (yyyyMMddTHHmmssZ), got {amz_date:?}"
    );
    let credential = format!(
        "AWS4-HMAC-SHA256 Credential={access_key}/{}/{REGION}/{SERVICE}/aws4_request",
        &amz_date[..8]
    );
    assert!(
        authorization.starts_with(&credential),
        "{where_}: Authorization must open with {credential:?}, got {authorization:?}"
    );
    let signed_headers = authorization
        .split(", ")
        .find_map(|part| part.strip_prefix("SignedHeaders="))
        .unwrap_or_else(|| panic!("{where_}: no SignedHeaders component in {authorization:?}"));
    for required in ["host", "x-amz-date"] {
        assert!(
            signed_headers.split(';').any(|name| name == required),
            "{where_}: SignedHeaders {signed_headers:?} must cover {required}"
        );
    }
    let signature = authorization
        .rsplit(", ")
        .next()
        .and_then(|part| part.strip_prefix("Signature="))
        .unwrap_or_else(|| panic!("{where_}: no Signature component in {authorization:?}"));
    assert!(
        signature.len() == 64 && signature.bytes().all(|b| b.is_ascii_hexdigit()),
        "{where_}: Signature must be 64 lowercase hex chars, got {signature:?}"
    );
    signature.to_string()
}

/// Endpoint traffic carries signing intent: inference and inference-mode
/// readiness POSTs plus the models readiness probe. The run also scrapes
/// `GET /metrics` and `GET /prometheus/metrics` on the same base URL; those
/// are telemetry side-channel requests, not inference/readiness/control
/// trials, and are deliberately unsigned.
fn is_endpoint_traffic(request: &CapturedRequest) -> bool {
    request.method == "POST" || request.path.starts_with("/v1/models")
}

fn profile_args(server: &CaptureServer, wait_for_model_timeout: u32) -> String {
    profile_args_with_service(server, wait_for_model_timeout, SERVICE)
}

fn profile_args_with_service(
    server: &CaptureServer,
    wait_for_model_timeout: u32,
    service: &str,
) -> String {
    format!(
        "--model {MODEL} --url {} --endpoint-type chat \
         --auth-type sigv4 --aws-region {REGION} --aws-service {service} \
         --wait-for-model-timeout {wait_for_model_timeout} --wait-for-model-mode both \
         --isl 32 --osl 16 --osl-stddev 0 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max 1 --ui none",
        server.url
    )
}

/// Every endpoint trial of a SigV4 run — both readiness modes (`GET
/// /v1/models` and the inference probe) and every inference POST — is signed
/// with the environment-resolved credentials and session token, a changed
/// body changes the signature, and the authored `--api-key` stays off the
/// wire everywhere, including the unsigned metrics scrapes.
#[tokio::test]
async fn sigv4_signed_requests_reach_the_wire_with_session_token() {
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await; // mock unused; assertions need raw wire bytes
    let result = harness.run_env(
        &format!("{} --api-key {LEAKED_API_KEY}", profile_args(&server, 30)),
        &[
            ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
            ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
            ("AWS_SESSION_TOKEN", SESSION_TOKEN),
        ],
    );
    assert!(
        result.success(),
        "sigv4 profile run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    // The oracle emits the pairing warning exactly once per invocation even
    // though the native parent validates the run several times (per-trial
    // prepare, parent static validation, then the engine child).
    assert_eq!(
        result.stdout.matches("--api-key is ignored").count(),
        1,
        "the api-key pairing warning must print exactly once per run:\n{}",
        result.stderr
    );
    // The warning text never carries the key itself.
    assert!(
        !result.stderr.contains(LEAKED_API_KEY) && !result.stdout.contains(LEAKED_API_KEY),
        "the pairing warning must not leak the api key into either output sink"
    );

    let requests = server.requests();
    let readiness = requests
        .iter()
        .filter(|request| request.method == "GET" && request.path.starts_with("/v1/models"))
        .count();
    assert!(
        readiness >= 1,
        "the readiness models probe must reach the capture server; captured: {:?}",
        server.captured()
    );
    let posts: Vec<&CapturedRequest> = requests
        .iter()
        .filter(|request| request.method == "POST")
        .collect();
    assert!(
        posts.len() >= REQUEST_COUNT as usize,
        "expected at least {REQUEST_COUNT} inference posts, got {}: {:?}",
        posts.len(),
        server.captured()
    );

    let mut signature_by_body: BTreeMap<Vec<u8>, String> = BTreeMap::new();
    for request in &requests {
        // The leak guard covers every captured request, signed or not:
        // api_key material must never appear anywhere on the wire.
        let raw = format!("{}{}", request.head, String::from_utf8_lossy(&request.body));
        assert!(
            !raw.contains(LEAKED_API_KEY),
            "api_key material reached the wire under explicit SigV4:\n{raw}"
        );
        assert!(
            !request.head.to_ascii_lowercase().contains("bearer"),
            "bearer auth reached the wire under explicit SigV4:\n{}",
            request.head
        );
        if !is_endpoint_traffic(request) {
            continue;
        }
        let signature = assert_signed(request, ACCESS_KEY);
        assert_eq!(
            request.header("x-amz-security-token").as_deref(),
            Some(SESSION_TOKEN),
            "{} {} must carry the session token",
            request.method,
            request.path
        );
        if request.method == "POST" {
            assert!(
                !request.body.is_empty(),
                "inference posts must carry a signed body"
            );
            signature_by_body
                .entry(request.body.clone())
                .or_insert(signature);
        }
    }

    assert!(
        signature_by_body.len() >= 2,
        "synthetic prompts must vary across posts to prove per-attempt signing"
    );
    let distinct_signatures: BTreeSet<&String> = signature_by_body.values().collect();
    assert_eq!(
        distinct_signatures.len(),
        signature_by_body.len(),
        "a changed body must change the signature (per-attempt re-signing)"
    );
}

/// A signing name other than `sagemaker` is accepted and used verbatim as the
/// credential scope on the wire. The oracle's `_validate_sigv4_auth`
/// (ai-dynamo/aiperf @ 0787354a) rejects only a missing name, so a Bedrock or
/// API Gateway endpoint — the two documented `aws_service` examples besides
/// `sagemaker` — must validate and sign end to end.
#[tokio::test]
async fn sigv4_non_sagemaker_service_scope_reaches_the_wire() {
    const SERVICE: &str = "bedrock";
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await; // mock unused; assertions need raw wire bytes
    let result = harness.run_env(
        &profile_args_with_service(&server, 30, SERVICE),
        &[
            ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
            ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
        ],
    );
    assert!(
        result.success(),
        "sigv4 profile run with --aws-service {SERVICE} failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );

    let requests = server.requests();
    let signed: Vec<&CapturedRequest> = requests
        .iter()
        .filter(|request| is_endpoint_traffic(request))
        .collect();
    assert!(
        !signed.is_empty(),
        "no endpoint traffic reached the capture server; captured: {:?}",
        server.captured()
    );
    for request in signed {
        let authorization = request.header("authorization").unwrap_or_else(|| {
            panic!(
                "{} {} reached the wire unsigned:\n{}",
                request.method, request.path, request.head
            )
        });
        let scope = format!("/{REGION}/{SERVICE}/aws4_request");
        assert!(
            authorization.starts_with(&format!("AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/"))
                && authorization.contains(&scope),
            "{} {} must be signed with the authored {SERVICE} scope {scope:?}, got {authorization:?}",
            request.method,
            request.path
        );
    }
}

/// `--aws-profile` resolves credentials through the named profile in the
/// shared credentials file, not through ambient environment variables. SDK
/// credential diagnostics must not expose those credentials in default logs.
#[tokio::test]
async fn sigv4_profile_credentials_reach_the_wire() {
    assert_profile_credentials_reach_the_wire("", None, None).await;
}

/// DEBUG must keep profile credentials out of every output sink.
#[tokio::test]
async fn sigv4_profile_credentials_stay_out_of_verbose_logs() {
    assert_profile_credentials_reach_the_wire("-v", None, None).await;
}

/// The most verbose CLI flag must also keep profile credentials out of logs.
#[tokio::test]
async fn sigv4_profile_credentials_stay_out_of_extra_verbose_logs() {
    assert_profile_credentials_reach_the_wire("--extra-verbose", None, None).await;
}

/// Bare DEBUG must retain the AWS SDK safety floor at a global threshold.
#[tokio::test]
async fn sigv4_profile_credentials_stay_out_of_scalar_debug_logs() {
    assert_profile_credentials_reach_the_wire("", Some("debug"), None).await;
}

/// Bare TRACE must also suppress the signer's request/identity diagnostics.
#[tokio::test]
async fn sigv4_profile_credentials_stay_out_of_scalar_trace_logs() {
    assert_profile_credentials_reach_the_wire("", Some("trace"), None).await;
}

/// Deliberately restore the pinned SDK's credential diagnostic using fake keys
/// only. This positive control proves the absence checks exercise a provider
/// that emits the identifier when the documented scoped override admits it.
#[tokio::test]
async fn sigv4_profile_credential_diagnostic_override_is_a_positive_control() {
    assert_profile_credentials_reach_the_wire(
        "--extra-verbose",
        Some("info,aws_config=info,aws_credential_types=info"),
        Some("loaded base credentials"),
    )
    .await;
}

/// Restore the previous narrow TRACE filter with fake keys to demonstrate
/// why signer diagnostics need the AWS-wide safety floor as well.
#[tokio::test]
async fn sigv4_signer_diagnostic_override_is_a_positive_control() {
    assert_profile_credentials_reach_the_wire(
        "",
        Some("trace,aws_config=warn,aws_credential_types=warn"),
        Some("signing request"),
    )
    .await;
}

async fn assert_profile_credentials_reach_the_wire(
    verbosity: &str,
    log_override: Option<&str>,
    expected_credential_diagnostic: Option<&str>,
) {
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().expect("aws config tempdir");
    let credentials_path = directory.path().join("credentials");
    let config_path = directory.path().join("config");
    std::fs::write(
        &credentials_path,
        format!(
            "[sigv4-e2e]\naws_access_key_id = {PROFILE_ACCESS_KEY}\naws_secret_access_key = {PROFILE_SECRET_KEY}\n"
        ),
    )
    .expect("write credentials file");
    std::fs::write(&config_path, "[profile sigv4-e2e]\n").expect("write config file");

    let mut environment = vec![
        (
            "AWS_SHARED_CREDENTIALS_FILE",
            credentials_path.to_str().expect("credentials path"),
        ),
        (
            "AWS_CONFIG_FILE",
            config_path.to_str().expect("config path"),
        ),
        ("AWS_EC2_METADATA_DISABLED", "true"),
    ];
    if let Some(directive) = log_override {
        environment.push(("AIPERF_LOG", directive));
    }
    // A global TRACE directive also admits the Hugging Face `tokenizers`
    // crate's per-character normalizer events. Tokenizing the 5 MB synthetic
    // corpus with the model's HF tokenizer then emits tens of millions of
    // lines before the first request, so the run cannot finish within the
    // harness timeout (CI: 12.9M lines in 20 min, still in dataset build).
    // The builtin tiktoken tokenizer emits no tracing events, keeping these
    // AWS diagnostic checks at their authored global levels.
    let result = harness.run_env_without(
        &format!(
            "{} --tokenizer builtin --aws-profile sigv4-e2e {verbosity}",
            profile_args(&server, 30)
        ),
        &environment,
        &[
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
            "AIPERF_LOG",
        ],
    );
    assert!(
        result.success(),
        "sigv4 profile-credential run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );

    let log = std::fs::read_to_string(harness.artifact_path().join("logs/aiperf.log"))
        .expect("profile credential run log");
    for (sink, text) in [
        ("stdout", result.stdout.as_str()),
        ("stderr", result.stderr.as_str()),
        ("aiperf.log", log.as_str()),
    ] {
        assert!(
            !text.contains(PROFILE_SECRET_KEY),
            "profile secret appeared in {sink}: {text}"
        );
        if expected_credential_diagnostic.is_none() {
            assert!(
                !text.contains(PROFILE_ACCESS_KEY),
                "profile credential appeared in {sink}: {text}"
            );
        }
    }
    if let Some(diagnostic) = expected_credential_diagnostic {
        for (sink, text) in [
            ("stdout", result.stdout.as_str()),
            ("aiperf.log", log.as_str()),
        ] {
            assert!(
                text.lines()
                    .any(|line| { line.contains(PROFILE_ACCESS_KEY) && line.contains(diagnostic) }),
                "scoped override must expose the pinned SDK's fake-profile {diagnostic:?} diagnostic in {sink}"
            );
        }
    }

    let requests = server.requests();
    assert!(
        requests.iter().any(|request| request.method == "POST"),
        "profile-credential run made no inference posts: {:?}",
        server.captured()
    );
    assert!(
        requests
            .iter()
            .any(|request| request.path.starts_with("/v1/models")),
        "profile-credential run made no models readiness probe: {:?}",
        server.captured()
    );
    for request in &requests {
        if !is_endpoint_traffic(request) {
            continue;
        }
        assert_signed(request, PROFILE_ACCESS_KEY);
        assert!(
            request.header("x-amz-security-token").is_none(),
            "static profile credentials carry no session token: {}",
            request.head
        );
    }
}

/// Without resolvable credentials the run fails closed: non-zero exit, a
/// redacted credential diagnostic, and not a single unsigned request on the
/// wire.
#[tokio::test]
async fn sigv4_without_credentials_fails_closed_without_sending() {
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().expect("aws config tempdir");
    let missing_config = directory.path().join("no-config.ini");
    let missing_credentials = directory.path().join("no-credentials.ini");

    let result = harness.run_env_without(
        &profile_args(&server, 5),
        &[
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("AWS_CONFIG_FILE", missing_config.to_str().expect("path")),
            (
                "AWS_SHARED_CREDENTIALS_FILE",
                missing_credentials.to_str().expect("path"),
            ),
        ],
        &[
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
            "AWS_DEFAULT_PROFILE",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
        ],
    );
    assert!(
        !result.success(),
        "sigv4 without credentials must fail, but the run succeeded:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let combined = format!("{}\n{}", result.stdout, result.stderr).to_lowercase();
    assert!(
        combined.contains("credential"),
        "the failure must name credential resolution (redacted), got:\n{combined}"
    );
    assert!(
        !combined.contains(SECRET_KEY)
            && !combined.contains(PROFILE_SECRET_KEY)
            && !combined.contains(SESSION_TOKEN),
        "credential material must never appear in diagnostics:\n{combined}"
    );
    assert!(
        server.requests().is_empty(),
        "no request may leave the process unsigned; captured: {:?}",
        server.captured()
    );
}

/// With readiness disabled (`--wait-for-model-timeout 0`) missing credentials
/// still fail the run at startup — the oracle resolves the credential chain at
/// signer initialization, before any dispatch — with the oracle's redacted
/// diagnostic and zero requests on the wire, rather than "completing" with
/// every request failed at signing.
#[tokio::test]
async fn sigv4_without_credentials_fails_at_startup_without_readiness() {
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().expect("aws config tempdir");
    let missing_config = directory.path().join("no-config.ini");
    let missing_credentials = directory.path().join("no-credentials.ini");

    // --wait-for-model-mode is rejected without a positive timeout, so the
    // readiness-disabled form spells the bare flag set.
    let args = format!(
        "--model {MODEL} --url {} --endpoint-type chat \
         --auth-type sigv4 --aws-region {REGION} --aws-service {SERVICE} \
         --wait-for-model-timeout 0 \
         --isl 32 --osl 16 --osl-stddev 0 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max 1 --ui none",
        server.url
    );
    let result = harness.run_env_without(
        &args,
        &[
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("AWS_CONFIG_FILE", missing_config.to_str().expect("path")),
            (
                "AWS_SHARED_CREDENTIALS_FILE",
                missing_credentials.to_str().expect("path"),
            ),
        ],
        &[
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_SESSION_TOKEN",
            "AWS_PROFILE",
            "AWS_DEFAULT_PROFILE",
            "AWS_REGION",
            "AWS_DEFAULT_REGION",
        ],
    );
    assert!(
        !result.success(),
        "sigv4 without credentials must fail even with readiness disabled:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let combined = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        combined.contains(
            "No AWS credentials found. Configure via environment variables, ~/.aws/credentials, or IAM role."
        ),
        "the startup failure carries the oracle diagnostic, got:\n{combined}"
    );
    assert!(
        combined.contains("resolving AWS credentials for request signing"),
        "the failure must come from the startup credential preflight, got:\n{combined}"
    );
    assert!(
        !combined.contains(SECRET_KEY)
            && !combined.contains(PROFILE_SECRET_KEY)
            && !combined.contains(SESSION_TOKEN),
        "credential material must never appear in diagnostics:\n{combined}"
    );
    assert!(
        server.requests().is_empty(),
        "no request may leave the process unsigned; captured: {:?}",
        server.captured()
    );
}

/// A signed readiness probe answered with a credential rejection stops the run
/// before any benchmark request, with an actionable diagnosis. This is the
/// wire-level proof for the fail-closed classification: the 400 case depends
/// on the transport retaining the error body, which a fabricated
/// `ReadinessAttemptResponse` cannot show.
#[tokio::test]
async fn sigv4_signed_readiness_rejection_fails_the_run_before_any_benchmark_request() {
    // (status, body, a phrase the diagnosis must carry)
    let cases: [(u16, &'static str, &'static str); 3] = [
        (401, r#"{"message":"unauthorized"}"#, "HTTP 401"),
        (
            403,
            r#"{"message":"Missing Authentication Token"}"#,
            "does not route",
        ),
        (
            400,
            r#"{"__type":"com.amazon.coral.service#ExpiredTokenException","message":"The security token included in the request is expired"}"#,
            "ExpiredTokenException",
        ),
    ];

    for (status, body, expected) in cases {
        let server = CaptureServer::start_rejecting(MODEL, status, body);
        let harness = AIPerfHarness::new().await; // mock unused; assertions need raw wire bytes
        let result = harness.run_env(
            &profile_args(&server, 30),
            &[
                ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
                ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
                ("AWS_SESSION_TOKEN", SESSION_TOKEN),
            ],
        );

        assert!(
            !result.success(),
            "a signed {status} readiness rejection must fail the run, but it succeeded:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        let combined = format!("{}\n{}", result.stdout, result.stderr);
        // The run reporter emits the fatal diagnosis on stdout (the "AIPerf
        // System Exit Errors" panel), so the stream is pinned there rather
        // than on combined output: a regression that moved it to stderr only
        // must fail this assertion.
        assert!(
            result
                .stdout
                .contains("rejected the SigV4-signed readiness probe"),
            "the diagnosis must name the signed probe rejection on stdout for {status}, got:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        assert!(
            result.stdout.contains(expected),
            "the {status} diagnosis must carry {expected:?} on stdout, got:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        assert!(
            !combined.contains(SECRET_KEY) && !combined.contains(SESSION_TOKEN),
            "credential material must never appear in diagnostics:\n{combined}"
        );

        // The rejection is fatal, not retried to the readiness deadline: the
        // models probe is the only request, and no benchmark POST is dispatched.
        let posts = server
            .requests()
            .iter()
            .filter(|request| request.method == "POST")
            .count();
        assert_eq!(
            posts,
            0,
            "readiness must stop the run before benchmark dispatch; captured: {:?}",
            server.captured()
        );
    }
}

#[tokio::test]
async fn profiler_start_signs_the_exact_compact_json_bytes() {
    let server = CaptureServer::start(MODEL);
    let harness = AIPerfHarness::new().await; // mock unused; assertions need raw wire bytes
    let start_body = br#"{"num_steps":20,"output_dir":"/tmp/capture"}"#;
    let result = harness.run_env(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat \
             --auth-type sigv4 --aws-region {REGION} --aws-service {SERVICE} \
             --request-count 1 --concurrency 1 --workers-max 1 \
             --server-profiler --server-profiler-start-body '{}' --ui none",
            server.url,
            String::from_utf8_lossy(start_body)
        ),
        &[
            ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
            ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
            ("AWS_SESSION_TOKEN", SESSION_TOKEN),
        ],
    );
    assert!(
        result.success(),
        "signed profiler run failed: {}",
        result.stderr
    );

    let requests = server.requests();
    let start = requests
        .iter()
        .find(|request| request.path == "/start_profile")
        .expect("profiler start reached the capture server");
    assert_eq!(start.body, start_body);
    assert_eq!(start.header_count("content-type"), 1);
    assert_eq!(
        start.header("content-type").as_deref(),
        Some("application/json")
    );
    assert_signed(start, ACCESS_KEY);
    let stop = requests
        .iter()
        .find(|request| request.path == "/stop_profile")
        .expect("profiler stop reached the capture server");
    assert!(stop.body.is_empty(), "profiler stop keeps an empty body");
    assert_signed(stop, ACCESS_KEY);
}
