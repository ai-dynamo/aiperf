// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-binary contract for the native controller-pod results sidecar
//! (`aiperf --kube-results-sidecar`), run with no Python and no Kubernetes
//! configuration reachable: the three-route surface, readiness gating,
//! path/symlink refusal, content negotiation and startup settings.

use std::{
    collections::BTreeSet,
    io::{Read, Write},
    net::{Ipv4Addr, TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use serde_json::{Value, json};

const READY_MARKER: &str = ".aiperf_results_ready.json";
const PROCESSING_MARKER: &str = ".aiperf_results_processing.json";
const STARTUP_BOUND: Duration = Duration::from_secs(30);

struct Sidecar {
    child: Child,
    port: u16,
    stderr: Arc<Mutex<String>>,
    reader: Option<JoinHandle<()>>,
}

struct Response {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("JSON response body")
    }
}

/// Ports already handed to a sidecar by this test process.
///
/// The probe listener is dropped before the child binds, so two parallel tests
/// could otherwise be given the same port: one test would then talk to (and
/// later kill) another test's sidecar, surfacing as a reset connection or an
/// empty log. Handing out each port once per process closes that window.
static ISSUED_PORTS: Mutex<BTreeSet<u16>> = Mutex::new(BTreeSet::new());

fn free_port() -> u16 {
    loop {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("reserve a free port");
        let port = listener.local_addr().expect("local address").port();
        if ISSUED_PORTS.lock().unwrap().insert(port) {
            return port;
        }
    }
}

impl Sidecar {
    /// Start the role with no Python on `PATH` and no Kubernetes configuration.
    fn spawn(results: &Path, port: Option<&str>, level: Option<&str>) -> Self {
        Self::spawn_with(results, port, level, &[])
    }

    /// [`Self::spawn`] with extra environment, for the compression knobs.
    fn spawn_with(
        results: &Path,
        port: Option<&str>,
        level: Option<&str>,
        extra: &[(&str, &str)],
    ) -> Self {
        let empty_path = tempfile::tempdir().expect("create empty PATH directory");
        let home = tempfile::tempdir().expect("create empty HOME");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--kube-results-sidecar")
            .env_clear()
            .env("PATH", empty_path.path())
            .env("HOME", home.path())
            .env("AIPERF_RESULTS_DIR", results)
            // The ordinary CLI level must not govern this role.
            .env("AIPERF_LOG", "error")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        command.envs(extra.iter().copied());
        if let Some(port) = port {
            command.env("AIPERF_RESULTS_SIDECAR_PORT", port);
        }
        if let Some(level) = level {
            command.env("AIPERF_RESULTS_SIDECAR_LOG_LEVEL", level);
        }
        let mut child = command.spawn().expect("spawn native results sidecar");
        let mut pipe = child.stderr.take().expect("piped stderr");
        let stderr = Arc::new(Mutex::new(String::new()));
        let sink = stderr.clone();
        let reader = std::thread::spawn(move || {
            let mut buffer = [0_u8; 4096];
            while let Ok(read) = pipe.read(&mut buffer) {
                if read == 0 {
                    break;
                }
                sink.lock()
                    .unwrap()
                    .push_str(&String::from_utf8_lossy(&buffer[..read]));
            }
        });
        Self {
            child,
            port: port.and_then(|raw| raw.trim().parse().ok()).unwrap_or(0),
            stderr,
            reader: Some(reader),
        }
    }

    /// Serve on a reserved free port and wait until it accepts connections.
    fn serve(results: &Path, level: Option<&str>) -> Self {
        Self::serve_with(results, level, &[])
    }

    fn serve_with(results: &Path, level: Option<&str>, extra: &[(&str, &str)]) -> Self {
        let port = free_port();
        let mut sidecar = Self::spawn_with(results, Some(&port.to_string()), level, extra);
        sidecar.wait_until_listening();
        sidecar
    }

    fn log(&self) -> String {
        self.stderr.lock().unwrap().clone()
    }

    fn wait_until_listening(&mut self) {
        let start = Instant::now();
        loop {
            assert!(
                self.child.try_wait().unwrap().is_none(),
                "sidecar exited during startup; stderr: {}",
                self.log()
            );
            if TcpStream::connect((Ipv4Addr::LOCALHOST, self.port)).is_ok() {
                return;
            }
            assert!(
                start.elapsed() < STARTUP_BOUND,
                "sidecar never listened; stderr: {}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn request(&self, method: &str, path: &str, headers: &[(&str, &str)]) -> Response {
        let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, self.port)).expect("connect");
        stream
            .set_read_timeout(Some(STARTUP_BOUND))
            .expect("read timeout");
        let mut head = format!("{method} {path} HTTP/1.1\r\nConnection: close\r\n");
        if !headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("host"))
        {
            head.push_str("Host: sidecar\r\n");
        }
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        stream.write_all(head.as_bytes()).expect("send request");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read response");
        parse_response(&raw)
    }

    fn get(&self, path: &str) -> Response {
        self.request("GET", path, &[])
    }

    /// Deliver `signal` to the sidecar process, as the kubelet delivers SIGTERM.
    fn signal(&self, signal: i32) {
        let pid = libc::pid_t::try_from(self.child.id()).expect("child pid");
        // SAFETY: `pid` is this test's live, unreaped child; `kill` reads no memory.
        assert_eq!(unsafe { libc::kill(pid, signal) }, 0, "deliver signal");
    }

    /// Wait for the process to exit on its own and return its status.
    fn wait_exit(&mut self) -> ExitStatus {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return status;
            }
            assert!(
                start.elapsed() < STARTUP_BOUND,
                "sidecar did not exit; stderr: {}",
                self.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Stop the process and return everything it wrote to stderr.
    fn finish(mut self) -> String {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
        self.log()
    }
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn parse_response(raw: &[u8]) -> Response {
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("response header terminator");
    let head = std::str::from_utf8(&raw[..split]).expect("ASCII response head");
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .expect("status line");
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_owned(), value.trim().to_owned()))
        .collect();
    let body = &raw[split + 4..];
    let chunked = headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("transfer-encoding") && value.eq_ignore_ascii_case("chunked")
    });
    Response {
        status,
        headers,
        body: if chunked {
            decode_chunked(body)
        } else {
            body.to_vec()
        },
    }
}

fn decode_chunked(mut body: &[u8]) -> Vec<u8> {
    let mut decoded = Vec::new();
    loop {
        let line_end = body
            .windows(2)
            .position(|window| window == b"\r\n")
            .expect("chunk size line");
        let size = usize::from_str_radix(
            std::str::from_utf8(&body[..line_end])
                .expect("chunk size text")
                .split(';')
                .next()
                .expect("chunk size field")
                .trim(),
            16,
        )
        .expect("chunk size");
        body = &body[line_end + 2..];
        if size == 0 {
            return decoded;
        }
        decoded.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
}

fn write(results: &Path, name: &str, contents: &[u8]) {
    let path = results.join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, contents).unwrap();
}

fn names(listing: &Value) -> Vec<&str> {
    listing["files"]
        .as_array()
        .expect("files array")
        .iter()
        .map(|entry| entry["name"].as_str().expect("file name"))
        .collect()
}

#[test]
fn lists_checkpoints_before_ready_then_the_recursive_set_with_five_fields() {
    let results = tempfile::tempdir().unwrap();
    write(results.path(), "checkpoints/c1.json", b"{\"c\":1}");
    write(results.path(), "metrics.json", b"{\"m\":1}");
    write(results.path(), ".aiperf_results_processing.json", b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    let health = sidecar.get("/healthz");
    assert_eq!(health.status, 200);
    assert_eq!(health.json(), json!({"status": "ok"}));

    let before = sidecar.get("/api/results/list");
    assert_eq!(before.status, 200);
    let listing = before.json();
    assert_eq!(names(&listing), ["checkpoints/c1.json"]);
    assert_eq!(listing["files"][0]["size"], 7);
    assert_eq!(listing["ready"], false);
    assert_eq!(listing["processing"], true);
    assert_eq!(listing["partial"], false);
    assert_eq!(listing["failed_exporters"], json!([]));

    let checkpoint = sidecar.request(
        "GET",
        "/api/results/files/checkpoints/c1.json",
        &[("Accept-Encoding", "identity")],
    );
    assert_eq!(checkpoint.status, 200);
    assert_eq!(checkpoint.body, b"{\"c\":1}");
    // A checkpoint may still grow: its identity stream never advertises the
    // open-time length.
    assert!(checkpoint.header("content-length").is_none());
    assert_eq!(sidecar.get("/api/results/files/metrics.json").status, 404);
    assert_eq!(sidecar.get("/api/results/files/missing.json").status, 404);

    std::fs::remove_file(results.path().join(".aiperf_results_processing.json")).unwrap();
    write(results.path(), "nested/deep/leaf.csv", b"a,b\n");
    write(results.path(), "profile_export_aiperf.json", b"{}");
    write(results.path(), ".custom.json", b"{\"h\":1}");
    write(results.path(), ".nested/n.json", b"{\"n\":1}");
    write(
        results.path(),
        READY_MARKER,
        br#"{"partial": true, "failed_exporters": ["csv"]}"#,
    );

    let after = sidecar.get("/api/results/list").json();
    assert_eq!(
        names(&after),
        [
            ".custom.json",
            ".nested/n.json",
            "checkpoints/c1.json",
            "metrics.json",
            "nested/deep/leaf.csv",
            "profile_export_aiperf.json",
        ]
    );
    assert_eq!(after["ready"], true);
    assert_eq!(after["processing"], false);
    assert_eq!(after["partial"], true);
    assert_eq!(after["failed_exporters"], json!(["csv"]));
    let mut keys: Vec<&str> = after
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "failed_exporters",
            "files",
            "partial",
            "processing",
            "ready"
        ],
        "the operator sidecar contract has exactly five fields"
    );

    let metrics = sidecar.get("/api/results/files/metrics.json");
    assert_eq!(metrics.status, 200);
    assert_eq!(metrics.body, b"{\"m\":1}");
    assert_eq!(metrics.header("content-length"), Some("7"));
    assert_eq!(metrics.header("x-filename"), Some("metrics.json"));
    assert_eq!(
        metrics.header("content-disposition"),
        Some("attachment; filename=\"metrics.json\"")
    );
    assert!(
        metrics
            .header("content-type")
            .is_some_and(|value| value.starts_with("application/json"))
    );
    assert!(metrics.header("content-encoding").is_none());
    let nested = sidecar.get("/api/results/files/nested/deep/leaf.csv");
    assert_eq!(nested.status, 200);
    assert_eq!(nested.body, b"a,b\n");
    // Ordinary hidden names are listed, so they must be downloadable too.
    for (path, body) in [
        ("/api/results/files/.custom.json", &b"{\"h\":1}"[..]),
        ("/api/results/files/.nested/n.json", &b"{\"n\":1}"[..]),
    ] {
        let hidden = sidecar.get(path);
        assert_eq!(hidden.status, 200, "{path}");
        assert_eq!(hidden.body, body, "{path}");
    }
    // Readiness does not change the checkpoint's unknown-length framing.
    let ready_checkpoint = sidecar.get("/api/results/files/checkpoints/c1.json");
    assert_eq!(ready_checkpoint.status, 200);
    assert!(ready_checkpoint.header("content-length").is_none());
}

/// The serialized size of a ready marker carrying one empty exporter entry:
/// the payload's fixed overhead, measured through the real writer in a scratch
/// directory.
fn ready_marker_overhead() -> usize {
    let scratch = tempfile::tempdir().unwrap();
    let measure = aiperf_results::results_layout::ReadyMarkerOptions {
        partial: true,
        failed_exporters: vec![String::new()],
        ..aiperf_results::results_layout::ReadyMarkerOptions::default()
    };
    aiperf_results::results_layout::write_ready_marker(scratch.path(), &measure)
        .expect("measure marker");
    std::fs::metadata(scratch.path().join(READY_MARKER))
        .unwrap()
        .len() as usize
}

/// Writer options whose serialized marker is exactly `bytes` long.
fn ready_marker_options_of_size(
    bytes: usize,
) -> aiperf_results::results_layout::ReadyMarkerOptions {
    let pad = bytes
        .checked_sub(ready_marker_overhead())
        .expect("requested size is above the payload's fixed overhead");
    aiperf_results::results_layout::ReadyMarkerOptions {
        partial: true,
        failed_exporters: vec!["x".repeat(pad)],
        ..aiperf_results::results_layout::ReadyMarkerOptions::default()
    }
}

/// Write a ready marker whose serialized size is exactly `bytes`, through the
/// real writer, using `failed_exporters` (the only unbounded field) as padding.
fn write_ready_marker_of_size(results: &Path, bytes: usize) -> Vec<u8> {
    let options = ready_marker_options_of_size(bytes);
    aiperf_results::results_layout::write_ready_marker(results, &options).expect("write marker");
    let written = std::fs::read(results.join(READY_MARKER)).unwrap();
    assert_eq!(
        written.len(),
        bytes,
        "the writer must commit the requested size"
    );
    written
}

/// Stage a valid ready marker of exactly `bytes` bytes directly, as a foreign
/// writer would: the real writer refuses anything over its bound, so the
/// over-limit boundary can only be staged. The JSON is derived from the
/// writer's own measured overhead, so it stays valid and exactly `bytes` long.
fn stage_foreign_ready_marker_of_size(results: &Path, bytes: usize) {
    let scratch = tempfile::tempdir().unwrap();
    let measure = aiperf_results::results_layout::ReadyMarkerOptions {
        partial: true,
        failed_exporters: vec![String::new()],
        ..aiperf_results::results_layout::ReadyMarkerOptions::default()
    };
    aiperf_results::results_layout::write_ready_marker(scratch.path(), &measure)
        .expect("measure marker");
    let measured = std::fs::read(scratch.path().join(READY_MARKER)).unwrap();
    let pad = bytes
        .checked_sub(measured.len())
        .expect("requested size is above the payload's fixed overhead");
    let needle = br#"[""]"#;
    let position = measured
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("the measured marker carries one empty exporter entry");
    let mut marker = Vec::with_capacity(bytes);
    marker.extend_from_slice(&measured[..position + 2]);
    marker.extend(std::iter::repeat_n(b'x', pad));
    marker.extend_from_slice(&measured[position + 2..]);
    assert_eq!(marker.len(), bytes, "the staged marker is exactly {bytes}");
    serde_json::from_slice::<serde_json::Value>(&marker)
        .expect("the staged marker is valid serialized JSON");
    write(results, READY_MARKER, &marker);
}

#[test]
fn serves_a_writer_produced_marker_at_the_exact_bound_and_refuses_oversize() {
    let results = tempfile::tempdir().unwrap();
    write(results.path(), "profile_export_aiperf.json", b"{}");
    write_ready_marker_of_size(
        results.path(),
        aiperf_results::results_layout::MAX_READY_MARKER_BYTES,
    );
    let sidecar = Sidecar::serve(results.path(), None);

    let at_limit = sidecar.get("/api/results/list");
    assert_eq!(at_limit.status, 200);
    let listing = at_limit.json();
    assert_eq!(listing["ready"], true);
    assert_eq!(listing["partial"], true);
    assert_eq!(listing["failed_exporters"].as_array().unwrap().len(), 1);
    assert_eq!(names(&listing), ["profile_export_aiperf.json"]);

    // The writer refuses a marker one byte past its own bound...
    let oversized =
        ready_marker_options_of_size(aiperf_results::results_layout::MAX_READY_MARKER_BYTES + 1);
    assert!(matches!(
        aiperf_results::results_layout::write_ready_marker(results.path(), &oversized),
        Err(aiperf_results::results_layout::LayoutError::ReadyMarkerTooLarge)
    ));
    // ...so stage exactly `MAX + 1` bytes directly, as a foreign writer would.
    stage_foreign_ready_marker_of_size(
        results.path(),
        aiperf_results::results_layout::MAX_READY_MARKER_BYTES + 1,
    );
    assert_eq!(
        std::fs::metadata(results.path().join(READY_MARKER))
            .unwrap()
            .len() as usize,
        aiperf_results::results_layout::MAX_READY_MARKER_BYTES + 1,
        "the staged marker is exactly one byte over the limit"
    );

    let over_limit = sidecar.get("/api/results/list");
    assert_eq!(
        over_limit.status, 503,
        "an uninspectable ready marker must not be served as a clean listing"
    );
    assert_eq!(
        over_limit.json(),
        json!({"detail": "results listing is unavailable"})
    );
}

#[test]
fn refuses_markers_traversal_absolute_paths_and_symlinks() {
    let results = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    write(outside.path(), "secret.txt", b"top secret");
    write(results.path(), "metrics.json", b"{}");
    write(results.path(), READY_MARKER, b"{}");
    // Both lifecycle markers at once (a crash state) and nested copies: none
    // is a downloadable artifact, at any depth.
    write(results.path(), PROCESSING_MARKER, b"{}");
    write(results.path(), &format!("a/{READY_MARKER}"), b"{}");
    write(results.path(), &format!("a/{PROCESSING_MARKER}"), b"{}");
    std::os::unix::fs::symlink(
        outside.path().join("secret.txt"),
        results.path().join("escape.json"),
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.path(), results.path().join("linkdir")).unwrap();
    let sidecar = Sidecar::serve(results.path(), None);

    let listing = sidecar.get("/api/results/list").json();
    assert_eq!(names(&listing), ["metrics.json"], "symlinks are not listed");

    for path in [
        format!("/api/results/files/{READY_MARKER}"),
        format!("/api/results/files/{PROCESSING_MARKER}"),
        format!("/api/results/files/a/{READY_MARKER}"),
        format!("/api/results/files/a/{PROCESSING_MARKER}"),
        "/api/results/files/..%2f..%2fetc%2fpasswd".to_owned(),
        "/api/results/files/%2e%2e/%2e%2e/etc/passwd".to_owned(),
        "/api/results/files//etc/passwd".to_owned(),
        "/api/results/files/a%00b".to_owned(),
        "/api/results/files/%zz".to_owned(),
    ] {
        let response = sidecar.get(&path);
        assert_eq!(response.status, 400, "{path}");
        assert!(!String::from_utf8_lossy(&response.body).contains("top secret"));
    }
    for path in [
        "/api/results/files/escape.json",
        "/api/results/files/linkdir/secret.txt",
    ] {
        let response = sidecar.get(path);
        assert_eq!(response.status, 404, "{path}");
        assert!(!String::from_utf8_lossy(&response.body).contains("top secret"));
    }
}

#[test]
fn negotiates_identity_gzip_zstd_and_refuses_unacceptable_encodings() {
    let results = tempfile::tempdir().unwrap();
    let payload = "{\"value\": \"compressible\"}\n".repeat(512);
    write(results.path(), "metrics.json", payload.as_bytes());
    write(results.path(), READY_MARKER, b"{}");
    let sidecar = Sidecar::serve(results.path(), None);
    let url = "/api/results/files/metrics.json";

    let identity = sidecar.get(url);
    assert_eq!(identity.status, 200);
    assert_eq!(identity.body, payload.as_bytes());
    assert!(identity.header("content-encoding").is_none());

    let gzip = sidecar.request("GET", url, &[("Accept-Encoding", "gzip")]);
    assert_eq!(gzip.status, 200);
    assert_eq!(gzip.header("content-encoding"), Some("gzip"));
    let mut decoded = String::new();
    flate2::read::GzDecoder::new(gzip.body.as_slice())
        .read_to_string(&mut decoded)
        .unwrap();
    assert_eq!(decoded, payload);

    let zstd = sidecar.request("GET", url, &[("Accept-Encoding", "zstd, gzip;q=0.5")]);
    assert_eq!(zstd.status, 200);
    assert_eq!(zstd.header("content-encoding"), Some("zstd"));
    assert_eq!(
        zstd::stream::decode_all(zstd.body.as_slice()).unwrap(),
        payload.as_bytes()
    );

    let refused = sidecar.request("GET", url, &[("Accept-Encoding", "*;q=0")]);
    assert_eq!(refused.status, 406);
    assert!(refused.header("content-encoding").is_none());
    let identity_wins = sidecar.request("GET", url, &[("Accept-Encoding", "*;q=0, identity;q=1")]);
    assert_eq!(identity_wins.status, 200);
    assert_eq!(identity_wins.body, payload.as_bytes());
    // A missing artifact keeps its 404 ahead of a refused encoding.
    let missing = sidecar.request(
        "GET",
        "/api/results/files/absent.json",
        &[("Accept-Encoding", "*;q=0")],
    );
    assert_eq!(missing.status, 404);
}

#[test]
fn router_has_no_management_admin_eval_or_archive_surface() {
    let results = tempfile::tempdir().unwrap();
    write(results.path(), "metrics.json", b"{}");
    write(results.path(), READY_MARKER, b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    for path in [
        "/",
        "/health",
        "/api/v1/jobs",
        "/api/v1/results",
        "/api/v1/index",
        "/api/v1/sweeps",
        "/api/v1/cluster",
        "/api/v1/config/features",
        "/api/v1/analytics/summary",
        "/api/v1/evals/example",
        "/api/v1/eval-observe/example",
        "/eval/example",
        "/admin/index/stats",
        "/admin/refresh",
        "/nope/",
        "/api/v1/jobs/",
    ] {
        let response = sidecar.get(path);
        assert_eq!(response.status, 404, "GET {path}");
        assert_eq!(
            response.json(),
            json!({"detail": "Not Found"}),
            "GET {path}"
        );
    }
    assert_eq!(
        sidecar.request("POST", "/admin/index/rebuild", &[]).status,
        404
    );
    assert_eq!(sidecar.request("DELETE", "/api/v1/jobs/x", &[]).status, 404);

    // Only `GET` is registered on the three routes, so HEAD is not served:
    // FastAPI's `APIRoute` never gains Starlette's automatic `HEAD`.
    for (method, path) in [
        ("POST", "/healthz"),
        ("HEAD", "/healthz"),
        ("POST", "/api/results/list"),
        ("PUT", "/api/results/files/metrics.json"),
        ("HEAD", "/api/results/files/metrics.json"),
    ] {
        let response = sidecar.request(method, path, &[]);
        assert_eq!(response.status, 405, "{method} {path}");
        assert_eq!(response.header("allow"), Some("GET"), "{method} {path}");
    }
}

#[test]
fn invalid_log_level_falls_back_to_info_and_still_serves() {
    let results = tempfile::tempdir().unwrap();
    let sidecar = Sidecar::serve(results.path(), Some("verbose"));
    assert_eq!(sidecar.get("/healthz").status, 200);
    let log = sidecar.finish();
    assert!(
        log.contains("AIPERF_RESULTS_SIDECAR_LOG_LEVEL") && log.contains("falling back"),
        "stderr: {log}"
    );
    assert!(log.contains("results sidecar listening"), "stderr: {log}");
}

#[test]
fn log_level_environment_replaces_the_ordinary_cli_level() {
    let results = tempfile::tempdir().unwrap();
    // `AIPERF_LOG=error` is set by the harness; `debug` must still apply.
    let debug = Sidecar::serve(results.path(), Some(" DEBUG "));
    assert_eq!(debug.get("/healthz").status, 200);
    let debug_log = debug.finish();
    assert!(
        debug_log.contains("results sidecar listening"),
        "{debug_log}"
    );
    assert!(debug_log.contains("results sidecar request"), "{debug_log}");
    assert!(!debug_log.contains("falling back"), "{debug_log}");

    for level in ["error", "critical"] {
        let quiet = Sidecar::serve(results.path(), Some(level));
        assert_eq!(quiet.get("/healthz").status, 200);
        let quiet_log = quiet.finish();
        assert!(
            !quiet_log.contains("results sidecar listening"),
            "{level} must suppress info: {quiet_log}"
        );
        assert!(!quiet_log.contains("falling back"), "{quiet_log}");
    }
}

#[test]
fn invalid_port_falls_back_to_the_default_instead_of_crash_looping() {
    let results = tempfile::tempdir().unwrap();
    for raw in ["not-a-port", "0", "70000"] {
        let mut sidecar = Sidecar::spawn(results.path(), Some(raw), None);
        let start = Instant::now();
        // Either the fallback listener comes up, or (when another process owns
        // 9091 on this host) the bind fails after the fallback was chosen.
        let listening = loop {
            if sidecar.log().contains("results sidecar listening") {
                break true;
            }
            if sidecar.child.try_wait().unwrap().is_some() {
                break false;
            }
            assert!(
                start.elapsed() < STARTUP_BOUND,
                "no startup outcome; stderr: {}",
                sidecar.log()
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let log = sidecar.finish();
        if !listening {
            assert!(
                log.contains("bind native results sidecar on port 9091"),
                "unexpected startup failure for {raw:?}: {log}"
            );
        }
        assert!(
            log.contains("AIPERF_RESULTS_SIDECAR_PORT") && log.contains("falling back to 9091"),
            "{raw:?}: {log}"
        );
    }
}

#[test]
fn sigterm_and_sigint_drain_and_exit_successfully() {
    use std::os::unix::process::ExitStatusExt;

    let results = tempfile::tempdir().unwrap();
    write(results.path(), "metrics.json", b"{}");
    write(results.path(), READY_MARKER, b"{}");
    for (signal, name) in [(libc::SIGTERM, "SIGTERM"), (libc::SIGINT, "SIGINT")] {
        let mut sidecar = Sidecar::serve(results.path(), None);
        assert_eq!(sidecar.get("/healthz").status, 200);
        let port = sidecar.port;
        sidecar.signal(signal);
        let status = sidecar.wait_exit();
        // Default signal disposition would end the process by the signal
        // (`code() == None`, `signal() == Some(..)`); only the registered
        // handler lets it drain and exit 0.
        assert_eq!(status.signal(), None, "{name}: died from the signal");
        assert!(status.success(), "{name}: {status:?}");
        let log = sidecar.finish();
        assert!(
            log.contains("results sidecar shutting down") && log.contains(name),
            "{name}: {log}"
        );
        assert!(
            TcpStream::connect((Ipv4Addr::LOCALHOST, port)).is_err(),
            "{name}: the listener must be closed after shutdown"
        );
    }
}

/// The operator's real consumer (`ProgressClient`) against the real producer:
/// listing, then zstd-negotiated downloads of checkpoint and nested artifacts,
/// with the readiness gate observed before and after publication.
#[tokio::test]
async fn operator_progress_client_lists_and_downloads_across_the_readiness_gate() {
    use aiperf_core::clock::RealClock;
    use aiperf_kube::operator::config::OperatorConfig;
    use aiperf_kube::operator::http::progress_client::ProgressClient;
    use aiperf_kube::operator::objects::environment::ManifestEnvironment;

    let results = tempfile::tempdir().unwrap();
    write(results.path(), "checkpoints/c1.json", b"{\"c\":1}");
    write(results.path(), "metrics.json", b"{\"m\":1}");
    let sidecar = Sidecar::serve(results.path(), None);

    let env = std::collections::BTreeMap::new();
    let config = OperatorConfig::from_map(&env).expect("default operator config");
    let manifest = ManifestEnvironment::default();
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(sidecar.port)))
        .with_max_retries(Some(0))
        .with_compress_on_disk(false)
        .with_controller_http_url_override(None);
    let downloads = tempfile::tempdir().unwrap();
    let listed = |files: Vec<Value>| -> Vec<String> {
        files
            .iter()
            .map(|entry| entry["name"].as_str().expect("file name").to_owned())
            .collect()
    };

    // Before readiness only the checkpoint is listed and downloadable.
    let before = client
        .get_results_list("127.0.0.1")
        .await
        .expect("list before ready")
        .expect("sidecar reachable");
    assert_eq!(listed(before), ["checkpoints/c1.json"]);
    let checkpoint = downloads.path().join("c1.json");
    assert!(
        client
            .download_result_file("127.0.0.1", "checkpoints/c1.json", &checkpoint)
            .await
            .unwrap()
    );
    assert_eq!(std::fs::read(&checkpoint).unwrap(), b"{\"c\":1}");
    let hidden = downloads.path().join("metrics-before.json");
    assert!(
        !client
            .download_result_file("127.0.0.1", "metrics.json", &hidden)
            .await
            .unwrap(),
        "an unpublished artifact must be refused"
    );
    assert!(!hidden.exists());

    // After readiness the recursive artifact set is listed and downloadable.
    write(results.path(), "nested/deep/leaf.csv", b"a,b\n1,2\n");
    write(results.path(), READY_MARKER, b"{}");
    let after = client
        .get_results_list("127.0.0.1")
        .await
        .expect("list after ready")
        .expect("sidecar reachable");
    assert_eq!(
        listed(after),
        [
            "checkpoints/c1.json",
            "metrics.json",
            "nested/deep/leaf.csv"
        ]
    );
    let nested = downloads.path().join("leaf.csv");
    assert!(
        client
            .download_result_file("127.0.0.1", "nested/deep/leaf.csv", &nested)
            .await
            .unwrap()
    );
    assert_eq!(std::fs::read(&nested).unwrap(), b"a,b\n1,2\n");
    // The consumer honors X-Filename and writes the server's leaf name.
    let published = downloads.path().join("metrics.json");
    assert!(
        client
            .download_result_file("127.0.0.1", "metrics.json", &published)
            .await
            .unwrap()
    );
    assert_eq!(std::fs::read(&published).unwrap(), b"{\"m\":1}");
}

#[test]
fn invalid_compression_knobs_refuse_startup_like_the_removed_environment() {
    let results = tempfile::tempdir().unwrap();
    for (name, value) in [
        ("AIPERF_COMPRESSION_ZSTD_LEVEL", "0"),
        ("AIPERF_COMPRESSION_ZSTD_LEVEL", "23"),
        ("AIPERF_COMPRESSION_ZSTD_LEVEL", "fast"),
        ("AIPERF_COMPRESSION_CHUNK_SIZE", "1023"),
        ("AIPERF_COMPRESSION_CHUNK_SIZE", "1048577"),
        ("AIPERF_COMPRESSION_CHUNK_SIZE", "big"),
        ("AIPERF_COMPRESSION_GZIP_LEVEL", "0"),
        ("AIPERF_COMPRESSION_GZIP_LEVEL", "10"),
    ] {
        let port = free_port().to_string();
        let mut sidecar = Sidecar::spawn_with(results.path(), Some(&port), None, &[(name, value)]);
        let status = sidecar.wait_exit();
        let log = sidecar.finish();
        assert_eq!(status.code(), Some(1), "{name}={value}: {log}");
        assert!(log.contains(name), "{name}={value} must be named: {log}");
        assert!(
            !log.contains("results sidecar listening"),
            "{name}={value} must refuse before binding: {log}"
        );
    }
}

#[test]
fn compression_knobs_are_honored_and_downloads_round_trip() {
    let results = tempfile::tempdir().unwrap();
    let payload = "{\"value\": \"compressible\"}\n".repeat(20_000);
    write(results.path(), "metrics.json", payload.as_bytes());
    write(results.path(), READY_MARKER, b"{}");
    let url = "/api/results/files/metrics.json";
    for (zstd_level, gzip_level) in [("1", "1"), ("19", "9")] {
        let sidecar = Sidecar::serve_with(
            results.path(),
            None,
            &[
                ("AIPERF_COMPRESSION_ZSTD_LEVEL", zstd_level),
                ("AIPERF_COMPRESSION_GZIP_LEVEL", gzip_level),
                ("AIPERF_COMPRESSION_CHUNK_SIZE", "1024"),
            ],
        );
        let zstd = sidecar.request("GET", url, &[("Accept-Encoding", "zstd")]);
        assert_eq!(zstd.status, 200);
        assert_eq!(zstd.header("content-encoding"), Some("zstd"));
        assert_eq!(
            zstd::stream::decode_all(zstd.body.as_slice()).unwrap(),
            payload.as_bytes()
        );
        let gzip = sidecar.request("GET", url, &[("Accept-Encoding", "gzip")]);
        assert_eq!(gzip.header("content-encoding"), Some("gzip"));
        let mut decoded = String::new();
        flate2::read::GzDecoder::new(gzip.body.as_slice())
            .read_to_string(&mut decoded)
            .unwrap();
        assert_eq!(decoded, payload);
    }
}

#[test]
fn trailing_slash_mismatches_redirect_relatively_and_keep_the_query() {
    let results = tempfile::tempdir().unwrap();
    write(results.path(), "metrics.json", b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    // `Host` is attacker-controlled; the removed app echoed it into an
    // absolute `Location`, the native role never does.
    let hostile = [("Host", "evil.example:9091")];
    for (method, path, location) in [
        ("GET", "/healthz/", "/healthz"),
        (
            "GET",
            "/api/results/list/?x=1&y=%2f",
            "/api/results/list?x=1&y=%2f",
        ),
        ("GET", "/api/results/files", "/api/results/files/"),
        ("POST", "/healthz/", "/healthz"),
        ("HEAD", "/api/results/list/", "/api/results/list"),
    ] {
        let response = sidecar.request(method, path, &hostile);
        assert_eq!(response.status, 307, "{method} {path}");
        assert_eq!(
            response.header("location"),
            Some(location),
            "{method} {path}"
        );
        assert!(response.body.is_empty(), "{method} {path}");
    }
    // The empty filename route exists and is never a file; no redirect loop.
    let root_listing = sidecar.get("/api/results/files/");
    assert_eq!(root_listing.status, 404);
    for path in ["/nope/", "/nope"] {
        assert_eq!(sidecar.get(path).status, 404, "{path}");
    }
}

const QUOTED_NAME: &str = "we\"ird.json";
const UNICODE_NAME: &str = "unicode-\u{e9}.json";
const SWEEP_AGGREGATE: &str = "ns/sweeps/s1/1700000000/aggregate.json";

#[test]
fn download_headers_encode_quoted_and_unicode_names_safely() {
    let results = tempfile::tempdir().unwrap();
    write(results.path(), QUOTED_NAME, b"{\"q\":1}");
    write(results.path(), UNICODE_NAME, b"{\"u\":1}");
    write(results.path(), READY_MARKER, b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    let listing = sidecar.get("/api/results/list").json();
    let listed = names(&listing);
    assert!(listed.contains(&QUOTED_NAME) && listed.contains(&UNICODE_NAME));

    let quoted = sidecar.get("/api/results/files/we%22ird.json");
    assert_eq!(quoted.status, 200);
    assert_eq!(quoted.body, b"{\"q\":1}");
    assert_eq!(quoted.header("x-filename"), Some(QUOTED_NAME));
    assert_eq!(
        quoted.header("content-disposition"),
        Some("attachment; filename=\"we\\\"ird.json\"")
    );
    assert!(quoted.header("x-filename-encoding").is_none());

    let unicode = sidecar.get("/api/results/files/unicode-%C3%A9.json");
    assert_eq!(unicode.status, 200);
    assert_eq!(unicode.body, b"{\"u\":1}");
    assert_eq!(
        unicode.header("content-disposition"),
        Some("attachment; filename*=UTF-8''unicode-%C3%A9.json")
    );
    assert_eq!(unicode.header("x-filename"), Some("unicode-%C3%A9.json"));
    assert_eq!(unicode.header("x-filename-encoding"), Some("percent"));
}

/// The operator consumer against names that need percent-encoding in the
/// request path, plus a nested sweep-aggregate artifact.
#[tokio::test]
async fn operator_progress_client_downloads_special_and_sweep_aggregate_names() {
    use aiperf_core::clock::RealClock;
    use aiperf_kube::operator::config::OperatorConfig;
    use aiperf_kube::operator::http::progress_client::ProgressClient;
    use aiperf_kube::operator::objects::environment::ManifestEnvironment;

    let results = tempfile::tempdir().unwrap();
    write(results.path(), QUOTED_NAME, b"{\"q\":1}");
    write(results.path(), UNICODE_NAME, b"{\"u\":1}");
    write(results.path(), SWEEP_AGGREGATE, b"{\"aggregate\":true}");
    write(results.path(), READY_MARKER, b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    let env = std::collections::BTreeMap::new();
    let config = OperatorConfig::from_map(&env).expect("default operator config");
    let manifest = ManifestEnvironment::default();
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(sidecar.port)))
        .with_max_retries(Some(0))
        .with_compress_on_disk(false)
        .with_controller_http_url_override(None);
    let listed: Vec<String> = client
        .get_results_list("127.0.0.1")
        .await
        .expect("list")
        .expect("sidecar reachable")
        .iter()
        .map(|entry| entry["name"].as_str().expect("file name").to_owned())
        .collect();
    let downloads = tempfile::tempdir().unwrap();
    for (name, expected) in [
        (QUOTED_NAME, &b"{\"q\":1}"[..]),
        (UNICODE_NAME, &b"{\"u\":1}"[..]),
        (SWEEP_AGGREGATE, &b"{\"aggregate\":true}"[..]),
    ] {
        assert!(listed.iter().any(|entry| entry == name), "{name} listed");
        // X-Filename supplies the artifact leaf, including decoded Unicode.
        let destination = downloads.path().join(Path::new(name).file_name().unwrap());
        assert!(
            client
                .download_result_file("127.0.0.1", name, &destination)
                .await
                .unwrap(),
            "{name}"
        );
        assert_eq!(std::fs::read(&destination).unwrap(), expected, "{name}");
    }
}

/// A literal backslash is an ordinary filename byte on Unix: the consumer
/// must keep `a\b.json` distinct from the nested `a/b.json` end to end, while
/// still refusing a real `..` segment.
#[tokio::test]
async fn operator_progress_client_keeps_a_literal_backslash_distinct_from_a_nested_path() {
    use aiperf_core::clock::RealClock;
    use aiperf_kube::operator::config::OperatorConfig;
    use aiperf_kube::operator::http::progress_client::ProgressClient;
    use aiperf_kube::operator::objects::environment::ManifestEnvironment;

    const LITERAL: &str = "a\\b.json";
    const NESTED: &str = "a/b.json";

    let results = tempfile::tempdir().unwrap();
    write(results.path(), LITERAL, b"literal-backslash");
    write(results.path(), NESTED, b"nested-slash");
    write(results.path(), READY_MARKER, b"{}");
    let sidecar = Sidecar::serve(results.path(), None);

    let env = std::collections::BTreeMap::new();
    let config = OperatorConfig::from_map(&env).expect("default operator config");
    let manifest = ManifestEnvironment::default();
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(sidecar.port)))
        .with_max_retries(Some(0))
        .with_compress_on_disk(false)
        .with_controller_http_url_override(None);

    let downloads = tempfile::tempdir().unwrap();
    let mut downloaded = client
        .download_all_results("127.0.0.1", downloads.path(), None)
        .await
        .expect("download every listed artifact");
    downloaded.sort();
    assert_eq!(downloaded, [NESTED, LITERAL]);

    // The destination tree keeps the literal name as one file and the nested
    // name as a directory entry, each with its own bytes.
    let literal = downloads.path().join(LITERAL);
    let nested = downloads.path().join("a").join("b.json");
    assert_eq!(std::fs::read(&literal).unwrap(), b"literal-backslash");
    assert_eq!(std::fs::read(&nested).unwrap(), b"nested-slash");
    let mut entries: Vec<std::ffi::OsString> = std::fs::read_dir(downloads.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    assert_eq!(
        entries,
        [
            std::ffi::OsString::from("a"),
            std::ffi::OsString::from(LITERAL)
        ]
    );

    // A real dot-dot segment is still refused client-side and writes nothing.
    let escape = downloads.path().join("escape.json");
    for unsafe_name in ["../escape.json", "a/../escape.json"] {
        assert!(
            !client
                .download_result_file("127.0.0.1", unsafe_name, &escape)
                .await
                .unwrap(),
            "{unsafe_name} must be refused"
        );
    }
    assert!(!escape.exists());
}

#[test]
fn listing_distinguishes_a_missing_root_from_an_unreadable_one() {
    let scratch = tempfile::tempdir().unwrap();

    // A volume that does not exist yet is an empty, unready listing.
    let missing = Sidecar::serve(&scratch.path().join("absent"), None);
    let listing = missing.get("/api/results/list");
    assert_eq!(listing.status, 200);
    let listing = listing.json();
    assert_eq!(listing["files"], json!([]));
    assert_eq!(listing["ready"], false);
    assert_eq!(listing["processing"], false);

    // A root that is a regular file fails read_dir with ENOTDIR: a real error
    // must surface as 503, not as a false empty-and-unready 200.
    let file_root = scratch.path().join("not-a-directory");
    std::fs::write(&file_root, b"x").unwrap();
    let broken = Sidecar::serve(&file_root, None);
    let response = broken.get("/api/results/list");
    assert_eq!(response.status, 503);
    assert_eq!(
        response.json(),
        json!({"detail": "results listing is unavailable"})
    );
    assert!(!String::from_utf8_lossy(&response.body).contains("not-a-directory"));
    // Health stays independent of the volume.
    assert_eq!(broken.get("/healthz").status, 200);
}
