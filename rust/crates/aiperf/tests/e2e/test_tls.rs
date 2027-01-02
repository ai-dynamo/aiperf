// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;

use std::net::{TcpListener as StdTcpListener, TcpStream};
use std::time::Duration;

use aiperf_mock_server::{AppState, MockServerConfig, build_router, tls};

const TTFT_MS: f64 = 100.0;
const ITL_MS: f64 = 10.0;
const OSL: usize = 8;
const REQUESTS: u32 = 6;
const CONCURRENCY: u32 = 2;

struct TlsMockServer {
    url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl TlsMockServer {
    fn start(cfg: MockServerConfig) -> Self {
        Self::start_with_acceptor(
            cfg,
            tls::self_signed_acceptor().expect("build self-signed acceptor"),
        )
    }

    fn start_with_acceptor(cfg: MockServerConfig, acceptor: tokio_rustls::TlsAcceptor) -> Self {
        let cfg = cfg.apply_flags();

        let std_listener = StdTcpListener::bind("127.0.0.1:0").expect("bind https mock listener");
        let port = std_listener.local_addr().expect("listener addr").port();
        std_listener
            .set_nonblocking(true)
            .expect("set listener nonblocking");

        let state: std::sync::Arc<AppState> =
            AppState::build(cfg).expect("mock-server state builds");
        let router = build_router(state);

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("build https mock runtime");
        // A separate runtime keeps the listener live while profile execution blocks.
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener)
                .expect("adopt std listener into tokio");
            let _ = tls::serve_http(listener, router, Some(acceptor), 0).await;
        });

        wait_for_tcp(port);
        Self {
            url: format!("https://127.0.0.1:{port}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for TlsMockServer {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_background();
        }
    }
}

fn wait_for_tcp(port: u16) {
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            std::thread::sleep(Duration::from_millis(100));
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("https mock server on port {port} never became reachable");
}

/// Python `SystemController` wording, emitted once per run when endpoint TLS
/// certificate verification is disabled.
const SSL_VERIFY_DISABLED_WARNING: &str = "SSL certificate verification is DISABLED - this is insecure. This should only be used for testing in a trusted environment.";

/// HTTPS profile config; `ssl_verify_yaml` is the authored endpoint
/// `sslVerify` line (or empty to leave the leaf unauthored).
fn https_config(url: &str, ssl_verify_yaml: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        {ssl_verify_yaml}\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: {{mean: 64, stddev: 0}}\n\
        \x20     osl: {{mean: {OSL}, stddev: 0}}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS}\n\
        \x20     concurrency: {CONCURRENCY}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

#[tokio::test]
async fn tuned_https_single_turn_raw_timing() {
    if cfg!(target_os = "macos") {
        return;
    }

    // The harness supplies the subprocess machinery; its own cleartext mock is
    // unused — the config points the run at the separate HTTPS listener below.
    let h = AIPerfHarness::new().await;
    let tls_mock = TlsMockServer::start(tuned_mock_config(TTFT_MS, ITL_MS));

    let cfg_file = h.artifact_path().join("https_tuned.yaml");
    std::fs::write(
        &cfg_file,
        https_config(&tls_mock.url, "    sslVerify: false\n"),
    )
    .expect("write https config");

    let r = h.run(&format!("--config {}", cfg_file.display()));
    assert!(
        r.success(),
        "https tuned run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.stderr.matches(SSL_VERIFY_DISABLED_WARNING).count(),
        1,
        "disabled verification must warn exactly once on stderr:\n{}",
        r.stderr
    );
    assert_eq!(
        r.artifacts.json()["input_config"]["endpoint"]["ssl_verify"],
        serde_json::Value::Bool(false),
        "the exported input_config must record the disabled verification"
    );

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUESTS as usize,
        "expected {REQUESTS} raw records over HTTPS"
    );

    for (index, record) in records.iter().enumerate() {
        let timing = extract_timing(record);
        assert_eq!(
            timing.status,
            Some(200),
            "record {index}: HTTPS status {:?} != 200",
            timing.status
        );
        assert_eq!(
            timing.osl, OSL,
            "record {index}: OSL {} != {OSL} over TLS",
            timing.osl
        );
        assert_eq!(
            timing.model.as_deref(),
            Some("gpt-4"),
            "record {index}: model {:?} != gpt-4",
            timing.model
        );
    }

    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }
    // TTFT error here is one-sided and larger than on the cleartext paths: the
    // measured window spans the TLS handshake plus the mock's 100ms first-token
    // sleep, and a sleep only resolves to host scheduler wakeup granularity, so
    // it always overshoots (observed at +41ms under load) and has no
    // load-independent bound: solo it lands near +41ms, under the full e2e suite
    // at +51ms. Chasing observed samples would mean re-widening after every
    // load change, so the band is fixed by what it must DETECT instead. The
    // regressions this guards are a dropped first-token delay (TTFT -> ~0ms) and a
    // doubled one (-> ~200ms), each 100ms away from tuned; 75ms separates both
    // cleanly while absorbing handshake and scheduler noise. Steady-state token
    // pacing is unaffected by handshake cost, so ITL keeps its tight band.
    assert_raw_records_timing_and_data(
        &records,
        &TunedExpectations::new(TTFT_MS, ITL_MS, OSL)
            .model("gpt-4")
            .tol_ms(75.0, 2.0),
    );
}

/// Python's only authoring surface for disabling endpoint certificate
/// verification is `AIPERF_HTTP_SSL_VERIFY`. With no YAML `sslVerify` leaf,
/// the env var alone must let the run complete against a self-signed HTTPS
/// endpoint and must emit Python's insecure-mode warning.
#[tokio::test]
async fn aiperf_http_ssl_verify_env_disables_verification_with_warning() {
    if cfg!(target_os = "macos") {
        return;
    }

    let h = AIPerfHarness::new().await;
    let tls_mock = TlsMockServer::start(tuned_mock_config(TTFT_MS, ITL_MS));

    let cfg_file = h.artifact_path().join("https_env_ssl_verify.yaml");
    std::fs::write(&cfg_file, https_config(&tls_mock.url, "")).expect("write https config");

    let r = h.run_env(
        &format!("--config {}", cfg_file.display()),
        &[("AIPERF_HTTP_SSL_VERIFY", "false")],
    );
    assert!(
        r.success(),
        "AIPERF_HTTP_SSL_VERIFY=false run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.stderr.matches(SSL_VERIFY_DISABLED_WARNING).count(),
        1,
        "disabled verification must warn exactly once on stderr:\n{}",
        r.stderr
    );
    assert_eq!(
        r.artifacts.json()["input_config"]["endpoint"]["ssl_verify"],
        serde_json::Value::Bool(false),
        "the exported input_config must record the disabled verification"
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            extract_timing(record).status,
            Some(200),
            "record {index} must complete over self-signed HTTPS"
        );
    }
}

/// Write a freshly generated private CA and a loopback leaf it issues under
/// `directory`, returning the CA certificate path (the only trust anchor a
/// client may select) and an acceptor serving the CA-issued leaf.
///
/// The anchor is the issuing CA, never the served leaf, so a verified run
/// proves chain building from a private root rather than a pinned self-signed
/// leaf. The two certificates carry distinct subjects, so an `SSL_CERT_DIR`
/// entry named for the CA's subject hash cannot be satisfied by the leaf.
fn private_loopback_trust(
    directory: &std::path::Path,
) -> (std::path::PathBuf, tokio_rustls::TlsAcceptor) {
    use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, KeyPair, KeyUsagePurpose};
    let ca_key = KeyPair::generate().expect("generate private CA key");
    let mut ca_params = CertificateParams::new(Vec::<String>::new()).expect("private CA params");
    ca_params
        .distinguished_name
        .push(DnType::CommonName, "aiperf e2e private CA");
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![
        KeyUsagePurpose::KeyCertSign,
        KeyUsagePurpose::CrlSign,
        KeyUsagePurpose::DigitalSignature,
    ];
    let ca = ca_params
        .self_signed(&ca_key)
        .expect("self-sign private CA");

    let leaf_key = KeyPair::generate().expect("generate loopback leaf key");
    let mut leaf_params =
        CertificateParams::new(vec!["127.0.0.1".to_owned(), "localhost".to_owned()])
            .expect("loopback leaf params");
    leaf_params
        .distinguished_name
        .push(DnType::CommonName, "aiperf e2e loopback leaf");
    let leaf = leaf_params
        .signed_by(&leaf_key, &ca, &ca_key)
        .expect("issue loopback leaf from the private CA");

    let certificate = directory.join("private-ca.pem");
    let served = directory.join("loopback-leaf.pem");
    let key = directory.join("loopback-leaf-key.pem");
    std::fs::write(&certificate, ca.pem()).expect("write private CA");
    std::fs::write(&served, leaf.pem()).expect("write loopback leaf");
    std::fs::write(&key, leaf_key.serialize_pem()).expect("write loopback leaf key");
    let acceptor = tls::acceptor_from_files(served.to_str().unwrap(), key.to_str().unwrap())
        .expect("build CA-issued leaf acceptor");
    (certificate, acceptor)
}

/// The OpenSSL trust override is process-global host configuration, so it must
/// reach the `--execute-v2` child that dials the endpoint. With no `sslVerify`
/// leaf, `SSL_CERT_FILE` naming the private CA that issued the server's leaf
/// completes the run on that file alone (`SSL_CERT_DIR` removed). The
/// empty-override arm is a control: every request must fail certificate
/// verification, proving the first arm's success came from the override. The
/// no-backfill guarantee for an unusable override is proven by the
/// `aiperf_core::transport_sdk::tls` unit tests.
#[tokio::test]
async fn ssl_cert_file_reaches_the_execution_child_and_fails_closed() {
    let trust = tempfile::tempdir().expect("private trust directory");
    let (certificate, acceptor) = private_loopback_trust(trust.path());
    let empty = trust.path().join("empty-ca.pem");
    std::fs::write(&empty, "").expect("write empty override");
    let tls_mock = TlsMockServer::start_with_acceptor(tuned_mock_config(TTFT_MS, ITL_MS), acceptor);

    let trusted = AIPerfHarness::new().await;
    let cfg_file = trusted.artifact_path().join("https_ssl_cert_file.yaml");
    std::fs::write(&cfg_file, https_config(&tls_mock.url, "")).expect("write https config");
    let r = trusted.run_env_without(
        &format!("--config {}", cfg_file.display()),
        &[("SSL_CERT_FILE", certificate.to_str().unwrap())],
        &["SSL_CERT_DIR", "AIPERF_HTTP_SSL_VERIFY"],
    );
    assert!(
        r.success(),
        "SSL_CERT_FILE run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(
        r.stderr.matches(SSL_VERIFY_DISABLED_WARNING).count(),
        0,
        "verification stays enabled:\n{}",
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            extract_timing(record).status,
            Some(200),
            "record {index} must verify against the SSL_CERT_FILE anchor"
        );
    }

    let refused = AIPerfHarness::new().await;
    let cfg_file = refused
        .artifact_path()
        .join("https_empty_ssl_cert_file.yaml");
    std::fs::write(&cfg_file, https_config(&tls_mock.url, "")).expect("write https config");
    let r = refused.run_env_without(
        &format!("--config {}", cfg_file.display()),
        &[("SSL_CERT_FILE", empty.to_str().unwrap())],
        &["SSL_CERT_DIR", "AIPERF_HTTP_SSL_VERIFY"],
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUESTS as usize,
        "the control run must record every refused request (exit {}):\nstderr:\n{}",
        r.exit_code,
        r.stderr
    );
    for (index, record) in records.iter().enumerate() {
        assert_ne!(extract_timing(record).status, Some(200), "{record:#?}");
        assert_eq!(
            record["error"]["type"], "ClientConnectorCertificateError",
            "record {index} must fail certificate verification under an empty SSL_CERT_FILE: {record:#?}"
        );
    }
    // The warning crosses the `--execute-v2` child's stderr transport, but
    // profile renders forwarded console logs on stdout. Inspect both user-visible
    // streams, including the path-redaction control.
    let output = r.output();
    assert!(
        output.contains("SSL_CERT_FILE contains no usable CA certificates"),
        "an unusable override must be explained to the user:\n{output}"
    );
    assert!(
        !output.contains(empty.to_str().unwrap()),
        "the warning must not disclose the override path:\n{output}"
    );
}

/// `SSL_CERT_DIR` alone, a hash-indexed directory holding only a
/// `<subject-hash>.0` link to the private CA that issued the server leaf (the
/// layout `c_rehash` writes), must also reach the `--execute-v2` child and
/// verify the run. The unindexed-directory arm is a control proving the hash
/// entry, not the directory's mere contents, is what the child trusts.
#[cfg(unix)]
#[tokio::test]
async fn ssl_cert_dir_reaches_the_execution_child() {
    use rustls::pki_types::{CertificateDer, pem::PemObject};
    let trust = tempfile::tempdir().expect("private trust directory");
    let (certificate, acceptor) = private_loopback_trust(trust.path());
    let hashed = tempfile::tempdir().expect("hash-indexed trust directory");
    let der = CertificateDer::from_pem_file(&certificate).expect("read private CA");
    let hash = aiperf_core::transport_sdk::tls::openssl_hash::openssl_subject_hash(der.as_ref())
        .expect("subject hash of the private CA");
    std::os::unix::fs::symlink(&certificate, hashed.path().join(format!("{hash:08x}.0")))
        .expect("link hash entry");
    let tls_mock = TlsMockServer::start_with_acceptor(tuned_mock_config(TTFT_MS, ITL_MS), acceptor);

    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("https_ssl_cert_dir.yaml");
    std::fs::write(&cfg_file, https_config(&tls_mock.url, "")).expect("write https config");
    let r = h.run_env_without(
        &format!("--config {}", cfg_file.display()),
        &[("SSL_CERT_DIR", hashed.path().to_str().unwrap())],
        &["SSL_CERT_FILE", "AIPERF_HTTP_SSL_VERIFY"],
    );
    assert!(
        r.success(),
        "SSL_CERT_DIR run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            extract_timing(record).status,
            Some(200),
            "record {index} must verify against the SSL_CERT_DIR anchor"
        );
    }

    // Control: the same certificate in a directory without its hash entry is
    // not an OpenSSL CA directory entry, so every request must fail
    // certificate verification in the child.
    let unindexed = tempfile::tempdir().expect("unindexed trust directory");
    std::fs::copy(&certificate, unindexed.path().join("private-ca.pem"))
        .expect("copy unindexed certificate");
    let refused = AIPerfHarness::new().await;
    let cfg_file = refused
        .artifact_path()
        .join("https_unindexed_ssl_cert_dir.yaml");
    std::fs::write(&cfg_file, https_config(&tls_mock.url, "")).expect("write https config");
    let r = refused.run_env_without(
        &format!("--config {}", cfg_file.display()),
        &[("SSL_CERT_DIR", unindexed.path().to_str().unwrap())],
        &["SSL_CERT_FILE", "AIPERF_HTTP_SSL_VERIFY"],
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUESTS as usize,
        "the control run must record every refused request (exit {}):\nstderr:\n{}",
        r.exit_code,
        r.stderr
    );
    for (index, record) in records.iter().enumerate() {
        assert_ne!(extract_timing(record).status, Some(200), "{record:#?}");
        assert_eq!(
            record["error"]["type"], "ClientConnectorCertificateError",
            "record {index} must fail certificate verification under an unindexed \
             SSL_CERT_DIR: {record:#?}"
        );
    }
}

#[tokio::test]
async fn endpoint_metrics_inherit_tls_opt_in_but_not_foreign_origin() {
    let h = AIPerfHarness::new().await;
    let endpoint = TlsMockServer::start(tuned_mock_config(1.0, 1.0));
    let foreign = TlsMockServer::start(tuned_mock_config(1.0, 1.0));
    let cfg_file = h.artifact_path().join("https-metrics-policy.yaml");
    let config = https_config(&endpoint.url, "    sslVerify: false\n").replace(
        "serverMetrics: {enabled: false}",
        &format!(
            "serverMetrics: {{enabled: true, urls: [\"{}/metrics\"], formats: [json, jsonl]}}",
            foreign.url
        ),
    );
    std::fs::write(&cfg_file, config).unwrap();
    let r = h.run(&format!("--config {} --workers-max 1", cfg_file.display()));
    assert!(r.success(), "TLS endpoint inference failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), REQUESTS as usize);
    let metrics = r.artifacts.server_metrics_json();
    let successful = metrics["summary"]["endpoints_successful"]
        .as_array()
        .unwrap();
    assert!(
        successful.contains(&serde_json::json!(format!("{}/metrics", endpoint.url))),
        "endpoint metrics must inherit explicit TLS opt-in: {metrics}"
    );
    assert!(
        !successful.contains(&serde_json::json!(format!("{}/metrics", foreign.url))),
        "foreign self-signed endpoint must retain ambient native-root verification: {metrics}"
    );
    let rows = r.artifacts.server_metrics_jsonl();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|row| row["endpoint_url"] == format!("{}/metrics", endpoint.url))
    );
}

#[tokio::test]
async fn endpoint_metrics_keep_tls_verification_by_default() {
    let h = AIPerfHarness::new().await;
    let endpoint = TlsMockServer::start(tuned_mock_config(1.0, 1.0));
    let cfg_file = h.artifact_path().join("https-metrics-default.yaml");
    let config = https_config(&endpoint.url, "").replace(
        "serverMetrics: {enabled: false}",
        "serverMetrics: {enabled: true, formats: [json, jsonl]}",
    );
    std::fs::write(&cfg_file, config).unwrap();
    let r = h.run(&format!(
        "--config {} --request-count 1 --workers-max 1",
        cfg_file.display()
    ));
    assert!(
        !r.success(),
        "default verification must reject self-signed inference"
    );
    assert!(!r.stderr.contains(SSL_VERIFY_DISABLED_WARNING));
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        1,
        "must actually attempt self-signed inference"
    );
    for row in records {
        assert!(
            !row["error"].is_null(),
            "self-signed inference unexpectedly succeeded: {row}"
        );
        // The pinned oracle's aiohttp client reports a rejected peer
        // certificate as this exception class.
        assert_eq!(
            row["error"]["type"], "ClientConnectorCertificateError",
            "{row}"
        );
    }
    // Failed activation must not manufacture a successful scrape artifact.
    if let Some(path) = r.artifacts.find_file("**/*server_metrics_export.json") {
        let metrics: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert!(
            metrics["summary"]["endpoints_successful"]
                .as_array()
                .is_none_or(Vec::is_empty)
        );
    }
}

const GRPCS_REQUESTS: u32 = 6;

fn start_grpcs_mock() -> String {
    start_grpcs_mock_with(tls::self_signed_acceptor().expect("self-signed acceptor"))
}

fn start_grpcs_mock_with(acceptor: tokio_rustls::TlsAcceptor) -> String {
    // The bound listener is handed to the server rather than released and
    // rebound, so a concurrently starting test cannot take its port. It is
    // already listening, so a client that connects before the server thread
    // starts accepting waits in the backlog: no startup sleep is needed.
    let reserved = StdTcpListener::bind("127.0.0.1:0").expect("reserve grpcs port");
    let addr = reserved.local_addr().unwrap();
    reserved
        .set_nonblocking(true)
        .expect("set grpcs listener nonblocking");

    let cfg = MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    }
    .apply_flags();
    aiperf_mock_server::tokens::load_corpus();

    // The listener must outlive blocking profile execution on the test runtime.
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("grpcs mock runtime");
        rt.block_on(async move {
            let state = AppState::build(cfg).expect("mock-server state builds");
            let listener =
                tokio::net::TcpListener::from_std(reserved).expect("convert grpcs listener");
            let _ = aiperf_mock_server::grpc::serve_grpc_on(listener, state, Some(acceptor)).await;
        });
    });
    format!("grpcs://127.0.0.1:{}", addr.port())
}

fn grpcs_config(url: &str, ssl_verify_yaml: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{DEFAULT_MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   type: kserve_v2_infer\n\
        \x20   streaming: false\n\
        {ssl_verify_yaml}\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {GRPCS_REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: 16\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {GRPCS_REQUESTS}\n\
        \x20     concurrency: 2\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: grpc\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

#[tokio::test]
async fn grpcs_kserve_infer_via_aiperf_profile_raw_records() {
    if cfg!(target_os = "macos") {
        return;
    }
    let url = start_grpcs_mock();

    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("grpcs.yaml");
    std::fs::write(&cfg_file, grpcs_config(&url, "    sslVerify: false\n"))
        .expect("write grpcs config");

    let r = h.run(&format!(
        "--config {} --export-level raw",
        cfg_file.display()
    ));
    assert!(
        r.success(),
        "grpcs run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        GRPCS_REQUESTS as usize,
        "one raw record per grpcs request"
    );
    for (i, rec) in records.iter().enumerate() {
        let errored = rec.get("error").map(|e| !e.is_null()).unwrap_or(false);
        assert!(
            !errored,
            "record {i} errored over grpcs: {:?}",
            rec.get("error")
        );
        let has_response = rec
            .get("responses")
            .and_then(|v| v.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        assert!(has_response, "record {i} has no gRPC response: {rec}");
    }
}

/// Verified `grpcs://` dials through the shared transport-SDK client
/// configuration, so it must honor the same OpenSSL override as HTTP: with
/// verification left on, `SSL_CERT_FILE` naming only the private CA that issued
/// the server leaf (`SSL_CERT_DIR` removed) completes every KServe request.
#[tokio::test]
async fn grpcs_verifies_against_ssl_cert_file() {
    let trust = tempfile::tempdir().expect("private trust directory");
    let (certificate, acceptor) = private_loopback_trust(trust.path());
    let url = start_grpcs_mock_with(acceptor);

    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("grpcs-ssl-cert-file.yaml");
    std::fs::write(&cfg_file, grpcs_config(&url, "")).expect("write grpcs config");
    let r = h.run_env_without(
        &format!("--config {} --export-level raw", cfg_file.display()),
        &[("SSL_CERT_FILE", certificate.to_str().unwrap())],
        &["SSL_CERT_DIR", "AIPERF_HTTP_SSL_VERIFY"],
    );
    assert!(
        r.success(),
        "verified grpcs run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), GRPCS_REQUESTS as usize);
    for (i, rec) in records.iter().enumerate() {
        assert!(
            rec["error"].is_null(),
            "record {i} errored over verified grpcs: {:?}",
            rec["error"]
        );
    }
}
