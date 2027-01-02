// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ambient proxy containment through public profile and protocol-v2 subprocesses.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Value, json};

use crate::common;

const MIXED_POLICY_ERROR: &str = "proxy_from_env requires identical proxy decisions; \
    use an explicit proxy or split URLs into homogeneous endpoint profiles";
const FOREIGN_ORIGIN_ERROR: &str = "HTTP dispatch refused: ambient proxy target origin was not prepared; \
    target differs from prepared endpoint origins; use an authored origin or an explicit proxy";
const PROXY_ENV: &[&str] = &[
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
];

#[derive(Default)]
struct Hits {
    accepted: usize,
    connects: Vec<String>,
    requests: Vec<String>,
}

struct Fixture {
    port: u16,
    hits: Arc<Mutex<Hits>>,
    stop: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}

impl Fixture {
    fn start(is_proxy: bool, content_url: Option<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let hits = Arc::new(Mutex::new(Hits::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let server_hits = hits.clone();
        let server_stop = stop.clone();
        let task = thread::spawn(move || {
            let mut connections = Vec::new();
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        server_hits.lock().unwrap().accepted += 1;
                        let hits = server_hits.clone();
                        let content_url = content_url.clone();
                        connections.push(thread::spawn(move || {
                            serve(stream, is_proxy, &hits, content_url.as_deref());
                        }));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        // Drain the accept queue before stopping; zero requests
                        // alone does not establish a pre-acquisition refusal.
                        if server_stop.load(Ordering::SeqCst) {
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("fixture accept: {error}"),
                }
            }
            for connection in connections {
                connection.join().unwrap();
            }
        });
        Self {
            port,
            hits,
            stop,
            task: Some(task),
        }
    }

    fn url(&self, host: &str) -> String {
        format!("http://{host}:{}", self.port)
    }

    fn finish(&mut self) {
        if let Some(task) = self.task.take() {
            self.stop.store(true, Ordering::SeqCst);
            task.join().unwrap();
        }
    }

    fn snapshot(&self) -> Value {
        let hits = self.hits.lock().unwrap();
        json!({"accepted": hits.accepted, "connects": hits.connects, "requests": hits.requests})
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.finish();
    }
}

fn read_head(stream: &mut TcpStream) -> std::io::Result<String> {
    let mut head = Vec::new();
    let mut byte = [0_u8; 1];
    while head.len() < 16 * 1024 {
        stream.read_exact(&mut byte)?;
        head.push(byte[0]);
        if head.ends_with(b"\r\n\r\n") {
            return Ok(String::from_utf8(head).unwrap());
        }
    }
    Err(std::io::Error::other("fixture request headers too large"))
}

fn serve(mut stream: TcpStream, is_proxy: bool, hits: &Mutex<Hits>, content_url: Option<&str>) {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let Ok(mut head) = read_head(&mut stream) else {
        return;
    };
    if is_proxy {
        let first = head.lines().next().unwrap();
        assert!(
            first.starts_with("CONNECT "),
            "not a CONNECT request: {first}"
        );
        // The proxy itself is the tunneled responder. It never resolves or dials
        // the synthetic target host, so every fixture byte remains on loopback.
        hits.lock().unwrap().connects.push(first.to_owned());
        if stream
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .is_err()
        {
            return;
        }
        let Ok(request) = read_head(&mut stream) else {
            return;
        };
        head = request;
    }
    let first = head.lines().next().unwrap().to_owned();
    let length = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    assert!(length <= 1024 * 1024, "fixture request body too large");
    let mut body = vec![0; length];
    if stream.read_exact(&mut body).is_err() {
        return;
    }
    hits.lock().unwrap().requests.push(first.clone());
    let path = first.split_whitespace().nth(1).unwrap();
    let is_streaming = serde_json::from_slice::<Value>(&body)
        .ok()
        .is_some_and(|payload| payload["stream"] == true);
    if is_streaming {
        let response = concat!(
            "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
            response.len()
        );
        let _ = stream.write_all(wire.as_bytes());
        return;
    }
    let response = if path == "/v1/videos" {
        json!({"id": "fixture-job", "status": "queued"})
    } else if path == "/v1/videos/fixture-job" {
        json!({"id": "fixture-job", "status": "completed", "url": content_url.unwrap_or("/content"), "seconds": 1, "size": "1024x1024"})
    } else {
        json!({"id": "fixture-response", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "fixture answer"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    }.to_string();
    let wire = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
        response.len()
    );
    let _ = stream.write_all(wire.as_bytes());
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Profile,
    ExecuteV2,
}

fn command(entry: Entry, directory: &Path, mut endpoint: Value) -> Command {
    endpoint["type"] = endpoint.get("type").cloned().unwrap_or(json!("chat"));
    endpoint["streaming"] = json!(false);
    endpoint["use_server_token_count"] = json!(true);
    endpoint["wait_for_model_timeout"] = json!(0.0);
    endpoint["timeout"] = json!(2.0);
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    match entry {
        Entry::Profile => {
            let config = json!({"schemaVersion": "2.0", "benchmark": {
                "model": "fixture-model", "endpoint": endpoint,
                "dataset": {"type": "synthetic", "prompts": {"isl": 4, "osl": 1}},
                "profiling": {"type": "concurrency", "requests": 2, "concurrency": 1},
                "gpu_telemetry": {"enabled": false}, "server_metrics": {"enabled": false},
                "runtime": {"workers": 1}
            }});
            let config_path = directory.join("config.yaml");
            std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
            command
                .args(["profile", "--config"])
                .arg(config_path)
                .args([
                    "--tokenizer",
                    "builtin",
                    "--ui",
                    "none",
                    "--export-level",
                    "raw",
                    "--artifact-dir",
                ])
                .arg(directory.join("artifacts"));
        }
        Entry::ExecuteV2 => {
            endpoint.as_object_mut().unwrap().remove("timeout");
            endpoint["timeout_seconds"] = json!(2.0);
            let mut request = common::direct_request(json!({"protocol_version": 2, "run": {
                "benchmark_id": "ambient-proxy-policy", "artifact_dir": directory.join("artifacts"),
                "cfg": {
                    "models": {"items": [{"name": "fixture-model"}]}, "endpoint": endpoint,
                    "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                    "datasets": [{"type": "synthetic", "entries": 2, "sampling": "sequential", "turn_delay_ratio": 1.0,
                        "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"value": 4.0}, "osl": {"value": 1.0}}}],
                    "phases": [{"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 2, "concurrency": 1}],
                    "transport": {"type": "http"}, "runtime": {"workers": 1}
                }
            }}));
            request["run"]["cfg"]["artifacts"]["raw_path"] = json!("raw.jsonl");
            request["run"]["cfg"]["artifacts"]["records_path"] = json!("records.jsonl");
            command.arg("--execute-v2").stdin(Stdio::piped());
            let request_path = directory.join("request.json");
            std::fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
        }
    }
    for variable in PROXY_ENV {
        command.env_remove(variable);
    }
    // The ambient-HTTP opt-in must never leak in from the harness; a case
    // that exercises it sets it explicitly.
    command.env_remove("AIPERF_HTTP_TRUST_ENV");
    command
        .env("HF_HUB_OFFLINE", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

struct RunOutput {
    output: Output,
    artifacts: Value,
}

impl std::ops::Deref for RunOutput {
    type Target = Output;

    fn deref(&self) -> &Output {
        &self.output
    }
}

fn capture_records(root: &Path, directory: &Path, artifacts: &mut serde_json::Map<String, Value>) {
    if !directory.exists() {
        return;
    }
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            capture_records(root, &path, artifacts);
        } else if path
            .extension()
            .is_some_and(|extension| extension == "jsonl")
        {
            assert!(std::fs::metadata(&path).unwrap().len() <= 1024 * 1024);
            artifacts.insert(
                path.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
                json!(std::fs::read_to_string(path).unwrap()),
            );
        }
    }
}

fn run(
    entry: Entry,
    endpoint: Value,
    http_proxy: &str,
    https_proxy: &str,
    no_proxy: &str,
) -> RunOutput {
    run_with_env(entry, endpoint, http_proxy, https_proxy, no_proxy, &[])
}

fn run_with_env(
    entry: Entry,
    endpoint: Value,
    http_proxy: &str,
    https_proxy: &str,
    no_proxy: &str,
    extra_env: &[(&str, &str)],
) -> RunOutput {
    let directory = tempfile::tempdir().unwrap();
    let mut command = command(entry, directory.path(), endpoint);
    command
        .env("HTTP_PROXY", http_proxy)
        .env("HTTPS_PROXY", https_proxy)
        .env("NO_PROXY", no_proxy);
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().unwrap();
    // EOF is a cancellation signal, so keep the protocol writer alive until
    // the child terminates, as in http_policy_v2_stdio.
    let mut stdin = child.stdin.take();
    if let Some(stdin) = stdin.as_mut() {
        stdin
            .write_all(&std::fs::read(directory.path().join("request.json")).unwrap())
            .unwrap();
        stdin.write_all(b"\n").unwrap();
    }
    let output = child.wait_with_output().unwrap();
    drop(stdin);
    let mut artifacts = serde_json::Map::new();
    capture_records(
        directory.path(),
        &directory.path().join("artifacts"),
        &mut artifacts,
    );
    RunOutput {
        output,
        artifacts: Value::Object(artifacts),
    }
}

fn diagnostics(output: &RunOutput) -> String {
    format!(
        "{}\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        output.artifacts,
    )
}

/// Whether a run's diagnostics show a direct dial that failed at host
/// resolution. It matches the resolver's own `dns: ` prefix and the exported
/// `ClientConnectorDNSError` class, which are the same on every platform,
/// rather than the OS resolver's wording after the prefix: glibc's "failed to
/// lookup address information" never appears on Windows.
fn failed_at_dns(text: &str) -> bool {
    text.contains("dns: ") && text.contains("ClientConnectorDNSError")
}

/// Whether a run's diagnostics show a video content-download hop that dialled
/// direct and failed at host resolution. That hop exports `VideoDownloadError`,
/// not the DNS class, so the proof is the downloader's own
/// `Failed to download video` wrapper around the transport's connect-error
/// rendering of the resolver's `dns: ` prefix. All three pieces are this
/// codebase's text; none is the OS resolver's wording.
fn content_hop_failed_at_dns(text: &str) -> bool {
    text.contains("Failed to download video") && text.contains("ConnectError('dns: ")
}

fn report(entry: Entry, name: &str, output: &RunOutput, proxy: &mut Fixture, direct: &mut Fixture) {
    proxy.finish();
    direct.finish();
    println!(
        "PROXY_WITNESS {}",
        json!({"case": name, "entry": format!("{entry:?}"), "exit": output.status.code(),
        "proxy": proxy.snapshot(), "destination": direct.snapshot(), "stdout": String::from_utf8_lossy(&output.stdout), "stderr": String::from_utf8_lossy(&output.stderr), "artifacts": output.artifacts})
    );
}

#[test]
fn mixed_ambient_decisions_fail_before_any_connection_in_both_url_orders() {
    let mut failures = Vec::new();
    for entry in [Entry::Profile, Entry::ExecuteV2] {
        for excluded_host in ["localhost", "excluded.invalid"] {
            for reverse in [false, true] {
                let mut proxy = Fixture::start(true, None);
                let mut direct = Fixture::start(false, None);
                let proxied = direct.url("proxy-fixture.invalid");
                let excluded = direct.url(excluded_host);
                let mut urls = vec![proxied, excluded];
                if reverse {
                    urls.reverse();
                }
                let output = run(
                    entry,
                    json!({"urls": urls, "proxy_from_env": true}),
                    &proxy.url("127.0.0.1"),
                    "",
                    "excluded.invalid",
                );
                let name = format!("{excluded_host}-reverse-{reverse}");
                report(entry, &name, &output, &mut proxy, &mut direct);
                let text = diagnostics(&output);
                let no_connections = proxy.hits.lock().unwrap().accepted == 0
                    && direct.hits.lock().unwrap().accepted == 0;
                if output.status.success() || !text.contains(MIXED_POLICY_ERROR) || !no_connections
                {
                    failures.push(format!(
                        "{entry:?}/{name}: expected preparation refusal with zero fixture traffic"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn differing_scheme_proxy_decisions_are_refused_without_echoing_credentials() {
    let mut failures = Vec::new();
    for entry in [Entry::Profile, Entry::ExecuteV2] {
        let mut proxy = Fixture::start(true, None);
        let mut other_proxy = Fixture::start(true, None);
        let mut direct = Fixture::start(false, None);
        let http = format!(
            "http://synthetic-user:synthetic-secret@127.0.0.1:{}",
            proxy.port
        );
        let output = run(
            entry,
            json!({"urls": [direct.url("proxy-fixture.invalid"), format!("https://proxy-fixture.invalid:{}", direct.port)], "proxy_from_env": true}),
            &http,
            &other_proxy.url("127.0.0.1"),
            "",
        );
        report(
            entry,
            "different-http-https-proxy",
            &output,
            &mut proxy,
            &mut direct,
        );
        other_proxy.finish();
        println!("PROXY_ALTERNATE_WITNESS {}", other_proxy.snapshot());
        let text = diagnostics(&output);
        if output.status.success()
            || !text.contains(MIXED_POLICY_ERROR)
            || text.contains("synthetic-secret")
            || text.contains("synthetic-user")
            || proxy.hits.lock().unwrap().accepted != 0
            || other_proxy.hits.lock().unwrap().accepted != 0
            || direct.hits.lock().unwrap().accepted != 0
        {
            failures.push(format!(
                "{entry:?}: expected secret-free preparation refusal"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn homogeneous_ambient_default_direct_and_explicit_proxy_controls_run() {
    for entry in [Entry::Profile, Entry::ExecuteV2] {
        for mode in ["ambient", "direct", "explicit", "loopback-ambient"] {
            let mut proxy = Fixture::start(true, None);
            let mut direct = Fixture::start(false, None);
            let mut endpoint = match mode {
                "ambient" => {
                    json!({"urls": [direct.url("proxy-fixture.invalid"), direct.url("other-fixture.invalid")], "proxy_from_env": true})
                }
                "explicit" => {
                    json!({"urls": [direct.url("proxy-fixture.invalid"), direct.url("localhost")], "proxy_from_env": true, "proxy": proxy.url("127.0.0.1")})
                }
                "loopback-ambient" => {
                    json!({"urls": [direct.url("localhost")], "proxy_from_env": true})
                }
                _ => {
                    json!({"urls": [direct.url("localhost"), direct.url("127.0.0.1")], "proxy_from_env": false})
                }
            };
            endpoint["ssl_verify"] = json!(true);
            let output = run(
                entry,
                endpoint,
                &proxy.url("127.0.0.1"),
                "",
                "localhost,127.0.0.1",
            );
            report(entry, mode, &output, &mut proxy, &mut direct);
            assert!(
                output.status.success(),
                "{entry:?}/{mode}: {}",
                diagnostics(&output)
            );
            if matches!(mode, "ambient" | "explicit") {
                assert_eq!(proxy.hits.lock().unwrap().requests.len(), 2);
                assert!(direct.hits.lock().unwrap().requests.is_empty());
            } else {
                assert!(proxy.hits.lock().unwrap().connects.is_empty());
                assert_eq!(direct.hits.lock().unwrap().requests.len(), 2);
            }
        }
    }
}

#[test]
fn absolute_configured_paths_are_already_refused_before_acquisition() {
    let mut failures = Vec::new();
    for entry in [Entry::Profile, Entry::ExecuteV2] {
        for foreign in [false, true] {
            let mut proxy = Fixture::start(true, None);
            let mut direct = Fixture::start(false, None);
            let base = direct.url("proxy-fixture.invalid");
            let target = if foreign {
                direct.url("foreign-fixture.invalid")
            } else {
                base.clone()
            };
            let output = run(
                entry,
                json!({"urls": [base], "proxy_from_env": true, "path": format!("{target}/custom")}),
                &proxy.url("127.0.0.1"),
                "",
                "",
            );
            report(
                entry,
                if foreign {
                    "foreign-absolute-path"
                } else {
                    "same-origin-absolute-path"
                },
                &output,
                &mut proxy,
                &mut direct,
            );
            if output.status.success()
                || !diagnostics(&output).contains("endpoint.path must start with a leading slash")
                || proxy.hits.lock().unwrap().accepted != 0
                || direct.hits.lock().unwrap().accepted != 0
            {
                failures.push(format!("{entry:?}/foreign-{foreign}: expected existing path validation with zero accepts"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn polled_content_foreign_origin_dials_direct_while_same_origin_reaches_the_content_get() {
    let mut failures = Vec::new();
    for entry in [Entry::Profile, Entry::ExecuteV2] {
        for foreign in [false, true] {
            let mut direct = Fixture::start(false, None);
            // Superseding the earlier fail-closed arm: path-relative
            // references resolve against the poll URL, so the same-origin
            // arm could present one; it presents an absolute URL sharing
            // the poll endpoint's authority (proxy-fixture.invalid over
            // the direct fixture's port) to keep this test focused on the
            // proxy classifier rather than the join.
            let content_url = if foreign {
                "http://foreign-fixture.invalid:18080/content".to_owned()
            } else {
                format!("http://proxy-fixture.invalid:{}/content", direct.port)
            };
            let mut proxy = Fixture::start(true, Some(content_url));
            let output = run(
                entry,
                json!({"urls": [direct.url("proxy-fixture.invalid")], "type": "video_generation", "proxy_from_env": true,
                "download_video_content": true, "polling_interval_seconds": 0.001}),
                &proxy.url("127.0.0.1"),
                "",
                "",
            );
            report(
                entry,
                if foreign {
                    "foreign-poll-content"
                } else {
                    "same-origin-poll-content"
                },
                &output,
                &mut proxy,
                &mut direct,
            );
            let hits = proxy.hits.lock().unwrap();
            if foreign {
                // A foreign content-download hop is the ONE dynamic
                // HTTP destination that is not refused. It bypasses the
                // ambient decision and dials direct, matching the oracle's
                // `trust_env=False` on that hop. The security property that survives is route
                // isolation: the ambient proxy must never carry the hop (that
                // is what would leak the endpoint's authority and route), and
                // the credential reduction on the hop is pinned by
                // `apply_content_credential_policy`.
                let text = diagnostics(&output);
                if text.contains(FOREIGN_ORIGIN_ERROR)
                    || hits
                        .connects
                        .iter()
                        .any(|line| line.contains("foreign-fixture.invalid"))
                {
                    failures.push(format!(
                        "{entry:?}: foreign poll content must dial direct, not be refused by \
                         the ambient gate or routed through the ambient proxy"
                    ));
                }
                // The hop really was attempted rather than silently skipped:
                // `.invalid` never resolves, so a direct dial can only fail at
                // DNS resolution.
                if !content_hop_failed_at_dns(&text) {
                    failures.push(format!(
                        "{entry:?}: the foreign content hop was never dialled: {text}"
                    ));
                }
            } else {
                // This is JSON-only polling/authority proof, not valid rendered
                // video or ffmpeg parity. Inspect the content GET independently.
                assert!(
                    hits.requests
                        .iter()
                        .any(|line| line.starts_with("GET /content ")),
                    "{entry:?}: {}",
                    diagnostics(&output)
                );
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn prepared_child(
    directory: &Path,
    endpoint: Value,
    target: &str,
    surface: &str,
    expected_refusal: bool,
    fallback: Option<&str>,
    proxies: (&str, &str),
) -> RunOutput {
    // Reuse the same strict request authoring without launching the engine.
    let _ = command(Entry::ExecuteV2, directory, endpoint);
    let request_path = directory.join("request.json");
    if let Some(fallback) = fallback {
        let mut request: Value =
            serde_json::from_slice(&std::fs::read(&request_path).unwrap()).unwrap();
        request["run"]["cfg"]["transport"] = json!({"type": "websocket", "fallback": fallback});
        std::fs::write(&request_path, serde_json::to_vec(&request).unwrap()).unwrap();
    }
    let mut child = Command::new(std::env::current_exe().unwrap());
    let child_test = match module_path!().split_once("::") {
        Some((_, module)) => format!("{module}::prepared_http_proxy_child"),
        None => "prepared_http_proxy_child".to_owned(),
    };
    child.args(["--exact", &child_test, "--nocapture"]);
    for variable in PROXY_ENV {
        child.env_remove(variable);
    }
    let output = child
        .env("HTTP_PROXY", proxies.0)
        .env("HTTPS_PROXY", proxies.1)
        .env("T1A_PREPARED_REQUEST", request_path)
        .env("T1A_TARGET", target)
        .env("T1A_SURFACE", surface)
        .env(
            "T1A_REFUSAL",
            if expected_refusal { "true" } else { "false" },
        )
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("test result: ok. 1 passed;"),
        "prepared child must execute exactly one passing test: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    RunOutput {
        output,
        artifacts: json!({}),
    }
}

#[test]
fn prepared_http_proxy_child() {
    use aiperf_core::clock::RealClock;
    use aiperf_core::config::model::BenchmarkRun;
    use aiperf_core::endpoints::EndpointRegistry;
    use aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2;
    use aiperf_core::transport_http_wire::models::RequestConfig;
    use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
    use bytes::Bytes;

    let Some(path) = std::env::var_os("T1A_PREPARED_REQUEST") else {
        return;
    };
    let request: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let run: BenchmarkRun = serde_json::from_value(request["run"].clone()).unwrap();
    let surface = std::env::var("T1A_SURFACE").unwrap();
    let refusal = std::env::var("T1A_REFUSAL").unwrap() == "true";
    let profiles = validate_endpoint_profiles_v2(&run, &EndpointRegistry::builtin().unwrap());
    if surface == "fallback-preparation" {
        match profiles {
            Err(error) if refusal => {
                assert!(error.to_string().contains(MIXED_POLICY_ERROR), "{error:#}")
            }
            Ok(profiles) if !refusal => {
                let client = &profiles[0].client;
                let url = url::Url::parse(&run.cfg.endpoint.as_ref().unwrap().urls[0]).unwrap();
                let scheme = url.scheme();
                let key = if scheme == "wss" {
                    "HTTPS_PROXY"
                } else {
                    "HTTP_PROXY"
                };
                let expected = std::env::var(key).unwrap();
                let expected = url::Url::parse(&expected).ok();
                assert_eq!(
                    client
                        .proxy
                        .as_ref()
                        .map(|proxy| (proxy.host.as_str(), proxy.port)),
                    expected.as_ref().map(|proxy| (
                        proxy.host_str().unwrap(),
                        proxy.port_or_known_default().unwrap()
                    ))
                );
                assert!(
                    client
                        .proxy
                        .as_ref()
                        .is_none_or(|proxy| proxy.auth_header.is_none())
                );
            }
            other => panic!("unexpected fallback preparation result: {other:?}"),
        }
        return;
    }
    let client = profiles.unwrap().into_iter().next().unwrap().client;
    let target = std::env::var("T1A_TARGET").unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let transport = HttpTransport::new(RealClock::new(), client);
        let cfg = RequestConfig::new(&target);
        let url = url::Url::parse(&target).unwrap();
        let headers = aiperf_core::transport_http_wire::client::wire_headers::HeaderDict::new();
        let body = Bytes::from_static(b"{\"stream\":true}");
        let error = match surface.as_str() {
            "recorded" => {
                transport
                    .send_request(&cfg, json!({"stream":true}), true, |_| {})
                    .await
                    .error
            }
            "prepared-recorded" => {
                transport
                    .send_prepared_request_bytes_with_first_token_filter(
                        &cfg,
                        &url,
                        &headers,
                        body,
                        true,
                        |_, _| true,
                    )
                    .await
                    .error
            }
            "lean" | "prepared-lean" => {
                transport
                    .send_prepared_request_bytes_with_first_token_filter(
                        &cfg,
                        &url,
                        &headers,
                        body,
                        true,
                        |_, _| true,
                    )
                    .await
                    .error
            }
            _ => panic!("unknown fixture surface"),
        };
        println!("PREPARED_PROXY_RESULT {surface} {error:?}");
        if refusal {
            let error = error.expect("foreign origin must fail before acquisition");
            assert_eq!(error.message, FOREIGN_ORIGIN_ERROR);
            assert_eq!(
                error.kind,
                aiperf_core::model::exchange::measure::ErrorKind::Other
            );
            assert!(!error.message.contains("target-secret"));
        } else {
            assert!(error.is_none(), "control must succeed: {error:?}");
        }
    });
}

#[test]
fn prepared_recorded_and_lean_origins_are_guarded_including_ambient_direct_decisions() {
    let mut failures = Vec::new();
    for surface in ["recorded", "prepared-recorded", "lean", "prepared-lean"] {
        for case in [
            "authored",
            "second-authored",
            "foreign-host",
            "foreign-port",
            "foreign-scheme",
            "ambient-direct",
            "ambient-direct-foreign",
        ] {
            let mut proxy = Fixture::start(true, None);
            let mut direct = Fixture::start(false, None);
            let directory = tempfile::tempdir().unwrap();
            let is_direct = case.starts_with("ambient-direct");
            let base = direct.url(if is_direct {
                "localhost"
            } else {
                "proxy-fixture.invalid"
            });
            let second = direct.url("other-fixture.invalid");
            let target = match case {
                "second-authored" => second.clone(),
                "foreign-host" => format!(
                    "http://target-user:target-secret@foreign-fixture.invalid:{}",
                    direct.port
                ),
                "foreign-port" => "http://proxy-fixture.invalid:18080".to_owned(),
                "foreign-scheme" => format!("https://proxy-fixture.invalid:{}", direct.port),
                "ambient-direct-foreign" => direct.url("127.0.0.1"),
                _ => base.clone(),
            };
            let refusal = case.starts_with("foreign") || case == "ambient-direct-foreign";
            let urls = if is_direct {
                vec![base]
            } else {
                vec![base, second]
            };
            let output = prepared_child(
                directory.path(),
                json!({"urls": urls, "proxy_from_env": true}),
                &format!("{target}/custom?value=1"),
                surface,
                refusal,
                None,
                (&proxy.url("127.0.0.1"), ""),
            );
            report(
                Entry::ExecuteV2,
                &format!("{surface}/{case}"),
                &output,
                &mut proxy,
                &mut direct,
            );
            let accepted =
                proxy.hits.lock().unwrap().accepted + direct.hits.lock().unwrap().accepted;
            if !output.status.success() || accepted != usize::from(!refusal) {
                failures.push(format!(
                    "{surface}/{case}: status {:?}, accepts {accepted}",
                    output.status.code()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn enabled_websocket_fallback_requires_the_same_prepared_ambient_decision() {
    let mut failures = Vec::new();
    for (scheme, fallback, source, mixed_direct) in [
        ("wss", "disabled", "distinct", false),
        ("wss", "http_sse", "distinct", false),
        ("wss", "http_sse", "same", false),
        ("wss", "http_sse", "http-only", false),
        ("wss", "http_sse", "https-only", false),
        ("wss", "http_sse", "distinct", true),
        ("ws", "http_sse", "distinct", false),
        ("ws", "http_sse", "https-only", false),
        ("ws", "http_sse", "http-only", false),
        ("ws", "http_sse", "distinct", true),
    ] {
        let mut proxy = Fixture::start(true, None);
        let mut other_proxy = Fixture::start(true, None);
        let mut direct = Fixture::start(false, None);
        let directory = tempfile::tempdir().unwrap();
        let http = if source == "https-only" {
            String::new()
        } else {
            proxy.url("127.0.0.1")
        };
        let https = match source {
            "same" => http.clone(),
            "http-only" => String::new(),
            _ => other_proxy.url("127.0.0.1"),
        };
        let refusal = mixed_direct;
        let mut urls = vec![format!("{scheme}://proxy-fixture.invalid:443")];
        if mixed_direct {
            // The scheme mapping makes a same-host upgrade/fallback pair
            // homogeneous. Distinct authored loopback origins still execute
            // Some/None comparison for both wss/https and ws/http.
            let translated = if scheme == "wss" { "https" } else { "http" };
            urls.push(format!("{translated}://localhost:443"));
        }
        let output = prepared_child(
            directory.path(),
            json!({"urls":urls, "proxy_from_env":true}),
            "",
            "fallback-preparation",
            refusal,
            Some(fallback),
            (&http, &https),
        );
        report(
            Entry::ExecuteV2,
            &format!("{scheme}-fallback-{fallback}-{source}-mixed-{mixed_direct}"),
            &output,
            &mut proxy,
            &mut direct,
        );
        other_proxy.finish();
        if !output.status.success()
            || proxy.hits.lock().unwrap().accepted != 0
            || other_proxy.hits.lock().unwrap().accepted != 0
            || direct.hits.lock().unwrap().accepted != 0
        {
            failures.push(format!(
                "{scheme}-fallback-{fallback}-{source}-mixed-{mixed_direct}: unexpected preparation or acquisition"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The oracle's process-wide `AIPERF_HTTP_TRUST_ENV` is the spelling of the
/// ambient-proxy opt-in for benchmark traffic: its inference session is built
/// with `trust_env=AioHttpDefaults.TRUST_ENV` (`aiohttp_client.py`). A profile
/// that authors no `proxy_from_env` must therefore route through the ambient
/// proxy when the variable is true, and stay direct when it is false.
#[test]
fn trust_env_env_var_routes_benchmark_traffic_through_the_ambient_proxy() {
    let mut failures = Vec::new();
    for (value, expect_proxied) in [("true", true), ("false", false)] {
        let mut proxy = Fixture::start(true, None);
        let mut direct = Fixture::start(false, None);
        // No authored `proxy_from_env`: the environment is the only opt-in.
        let output = run_with_env(
            Entry::Profile,
            json!({"urls": [direct.url("proxy-fixture.invalid")]}),
            &proxy.url("127.0.0.1"),
            "",
            "",
            &[("AIPERF_HTTP_TRUST_ENV", value)],
        );
        report(
            Entry::Profile,
            &format!("trust-env-{value}"),
            &output,
            &mut proxy,
            &mut direct,
        );
        if expect_proxied {
            if !output.status.success() {
                failures.push(format!(
                    "trust-env-{value}: run failed: {}",
                    diagnostics(&output)
                ));
                continue;
            }
            let proxied = !proxy.hits.lock().unwrap().requests.is_empty();
            let direct_hits = !direct.hits.lock().unwrap().requests.is_empty();
            if !proxied || direct_hits {
                failures.push(format!(
                    "trust-env-{value}: expected the proxy to carry the traffic, \
                     observed proxied={proxied} direct={direct_hits}: {}",
                    diagnostics(&output)
                ));
            }
        } else {
            // A direct dial cannot reach the fixture: `.invalid` never
            // resolves (RFC 6761). The proof is that the ambient proxy saw no
            // connection at all and the request was still attempted directly,
            // failing at DNS resolution; the run's exit status is not part of
            // the claim.
            let text = diagnostics(&output);
            if proxy.hits.lock().unwrap().accepted != 0 {
                failures.push(format!(
                    "trust-env-{value}: the ambient proxy must not be used: {text}"
                ));
            }
            if !failed_at_dns(&text) {
                failures.push(format!(
                    "trust-env-{value}: the direct request was never dialled: {text}"
                ));
            }
        }
    }

    // The Config-v2 inference overlay uses strict Python boolean parsing. The
    // tolerant lane-local media/metrics reads must not make this case succeed.
    let output = run_with_env(
        Entry::Profile,
        json!({"urls": ["http://proxy-fixture.invalid"]}),
        "",
        "",
        "",
        &[("AIPERF_HTTP_TRUST_ENV", "maybe")],
    );
    if output.status.success() {
        failures.push("trust-env-maybe: invalid inference boolean was accepted".into());
    } else if !diagnostics(&output).contains("AIPERF_HTTP_TRUST_ENV") {
        failures.push(format!(
            "trust-env-maybe: rejection does not name the variable: {}",
            diagnostics(&output)
        ));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
