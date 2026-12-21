// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Remote `--input-file` product coverage against real loopback transports.

use crate::common;
use common::*;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct Origin {
    base_url: String,
    stop: Arc<AtomicBool>,
    requests: Arc<Mutex<Vec<String>>>,
}

impl Origin {
    fn start(body: &'static str, versioned_s3: bool) -> Self {
        Self::start_with_sidecar_policy(body, versioned_s3, false)
    }

    fn start_with_sidecar_policy(
        body: &'static str,
        versioned_s3: bool,
        sidecar_requires_embeddings: bool,
    ) -> Self {
        Self::start_with_manifest(
            body,
            versioned_s3,
            sidecar_requires_embeddings.then_some("mooncake_trace"),
            sidecar_requires_embeddings,
        )
    }

    fn start_with_manifest(
        body: &'static str,
        versioned_s3: bool,
        manifest_format: Option<&'static str>,
        sidecar_requires_embeddings: bool,
    ) -> Self {
        Self::start_with_manifest_control(
            body,
            versioned_s3,
            manifest_format,
            sidecar_requires_embeddings,
        )
        .0
    }

    fn start_with_manifest_control(
        body: &'static str,
        versioned_s3: bool,
        manifest_format: Option<&'static str>,
        sidecar_requires_embeddings: bool,
    ) -> (Self, Arc<Mutex<Option<&'static str>>>) {
        let manifest_format = Arc::new(Mutex::new(manifest_format));
        let served_format = Arc::clone(&manifest_format);
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind remote origin");
        let address = listener.local_addr().expect("origin address");
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stopping = Arc::clone(&stop);
        let captured = Arc::clone(&requests);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                let format = *served_format.lock().unwrap();
                serve(
                    stream,
                    body,
                    versioned_s3,
                    format,
                    sidecar_requires_embeddings,
                    &captured,
                );
            }
        });
        (
            Self {
                base_url: format!("http://{address}"),
                stop,
                requests,
            },
            manifest_format,
        )
    }

    fn start_http_failure(status: u16) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind HTTP failure origin");
        let address = listener.local_addr().expect("HTTP failure origin address");
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stopping = Arc::clone(&stop);
        let captured = Arc::clone(&requests);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                serve_http_failure(stream, status, &captured);
            }
        });
        Self {
            base_url: format!("http://{address}"),
            stop,
            requests,
        }
    }

    fn start_hf(body: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind HF origin");
        let address = listener.local_addr().expect("HF origin address");
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stopping = Arc::clone(&stop);
        let captured = Arc::clone(&requests);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                serve_hf(stream, body, &captured);
            }
        });
        Self {
            base_url: format!("http://{address}"),
            stop,
            requests,
        }
    }

    fn start_s3_prefix(body: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind S3 prefix origin");
        let address = listener.local_addr().expect("S3 prefix origin address");
        let stop = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let stopping = Arc::clone(&stop);
        let captured = Arc::clone(&requests);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                serve_s3_prefix(stream, body, &captured);
            }
        });
        Self {
            base_url: format!("http://{address}"),
            stop,
            requests,
        }
    }

    fn saw_range(&self) -> bool {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .any(|request| request.to_ascii_lowercase().contains("range: bytes=0-"))
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

impl Drop for Origin {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn serve(
    mut stream: TcpStream,
    body: &str,
    versioned_s3: bool,
    manifest_format: Option<&str>,
    sidecar_requires_embeddings: bool,
    requests: &Mutex<Vec<String>>,
) {
    let mut buffer = [0_u8; 16384];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
    requests.lock().unwrap().push(request.clone());
    let mut lines = request.lines();
    let first = lines.next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or(target);
    let is_data = path == "/trace.jsonl" || path == "/bucket/trace.jsonl";
    let range = request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if !name.eq_ignore_ascii_case("range") {
            return None;
        }
        value.trim().strip_prefix("bytes=0-")?.parse::<usize>().ok()
    });
    let headers = if versioned_s3 {
        "ETag: \"v1\"\r\nx-amz-version-id: v1\r\n"
    } else {
        "ETag: \"v1\"\r\n"
    };
    let response = if path == "/trace.jsonl.aiperf.json" && manifest_format.is_some() {
        let mut manifest = serde_json::json!({
            "aiperf_manifest_version": 1,
            "format": manifest_format,
        });
        if sidecar_requires_embeddings {
            manifest["requires"] = serde_json::json!({"endpoint_types": ["embeddings"]});
        }
        let payload = serde_json::to_string(&manifest).expect("encode origin manifest");
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else if is_data && method == "HEAD" {
        format!("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n{headers}Connection: close\r\n\r\n")
    } else if is_data && method == "GET" {
        let (status, payload, content_range) = match range {
            Some(end) => {
                let count = end.saturating_add(1).min(body.len());
                (
                    "206 Partial Content",
                    &body[..count],
                    format!("Content-Range: bytes 0-{}/{}\r\n", count - 1, body.len()),
                )
            }
            None => ("200 OK", body, String::new()),
        };
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{headers}{content_range}Connection: close\r\n\r\n{payload}",
            payload.len(),
        )
    } else {
        let payload = "<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code><Message>missing</Message></Error>";
        format!(
            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nContent-Type: application/xml\r\nConnection: close\r\n\r\n{payload}",
            payload.len(),
        )
    };
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn last_modified_origin(body: &'static str) -> Origin {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind Last-Modified origin");
    let address = listener.local_addr().expect("Last-Modified origin address");
    let stop = Arc::new(AtomicBool::new(false));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let full_gets = Arc::new(Mutex::new(0_usize));
    let stopping = Arc::clone(&stop);
    let captured = Arc::clone(&requests);
    let served = Arc::clone(&full_gets);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if stopping.load(Ordering::Relaxed) {
                return;
            }
            let Ok(stream) = stream else { continue };
            serve_last_modified(stream, body, &captured, &served);
        }
    });
    Origin {
        base_url: format!("http://{address}"),
        stop,
        requests,
    }
}

fn serve_last_modified(
    mut stream: TcpStream,
    body: &str,
    requests: &Mutex<Vec<String>>,
    full_gets: &Mutex<usize>,
) {
    const LAST_MODIFIED: &str = "Wed, 11 Nov 2026 15:00:00 GMT";

    let mut buffer = [0_u8; 16384];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
    requests.lock().unwrap().push(request.clone());
    let mut lines = request.lines();
    let first = lines.next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or(target);
    let is_data = path == "/trace.jsonl";
    let range = request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if !name.eq_ignore_ascii_case("range") {
            return None;
        }
        value.trim().strip_prefix("bytes=0-")?.parse::<usize>().ok()
    });
    let full_data_get = is_data && method == "GET" && range.is_none();
    let omit_length = {
        let mut full_gets = full_gets.lock().unwrap();
        let omit = *full_gets > 0;
        if full_data_get {
            *full_gets += 1;
        }
        omit
    };
    let length = (!omit_length).then(|| format!("Content-Length: {}\r\n", body.len()));
    let length = length.as_deref().unwrap_or_default();
    let response = if is_data && method == "HEAD" {
        format!(
            "HTTP/1.1 200 OK\r\n{length}Last-Modified: {LAST_MODIFIED}\r\nConnection: close\r\n\r\n"
        )
    } else if is_data && method == "GET" {
        let (status, payload, content_range) = match range {
            Some(end) => {
                let count = end.saturating_add(1).min(body.len());
                (
                    "206 Partial Content",
                    &body[..count],
                    format!("Content-Range: bytes 0-{}/{}\r\n", count - 1, body.len()),
                )
            }
            None => ("200 OK", body, String::new()),
        };
        let length = (!omit_length).then(|| format!("Content-Length: {}\r\n", payload.len()));
        let length = length.as_deref().unwrap_or_default();
        format!(
            "HTTP/1.1 {status}\r\n{length}Last-Modified: {LAST_MODIFIED}\r\n{content_range}Connection: close\r\n\r\n{payload}"
        )
    } else {
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned()
    };
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn serve_s3_prefix(mut stream: TcpStream, body: &str, requests: &Mutex<Vec<String>>) {
    let mut buffer = [0_u8; 16384];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
    requests.lock().unwrap().push(request.clone());
    let first = request.lines().next().unwrap_or_default();
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or(target);
    let (status, payload) = if path == "/bucket/aiperf.json" {
        let manifest =
            "{\"aiperf_manifest_version\":1,\"format\":\"weka_trace\",\"path\":\"data\"}";
        ("200 OK", manifest.to_owned())
    } else if target.contains("list-type=2") {
        let listing = format!(
            "<?xml version=\"1.0\"?><ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>data/a.json</Key><ETag>\"a\"</ETag><Size>{}</Size></Contents><Contents><Key>data/b.json</Key><ETag>\"b\"</ETag><Size>{}</Size></Contents></ListBucketResult>",
            body.len(),
            body.len()
        );
        ("200 OK", listing)
    } else if path == "/bucket/data/a.json" || path == "/bucket/data/b.json" {
        if method == "HEAD" {
            ("404 Not Found", String::new())
        } else {
            ("200 OK", body.to_owned())
        }
    } else {
        ("404 Not Found", String::new())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/xml\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn serve_hf(mut stream: TcpStream, body: &str, requests: &Mutex<Vec<String>>) {
    const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let mut buffer = [0_u8; 16384];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
    requests.lock().unwrap().push(request.clone());
    let target = request
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/");
    let (status, payload) = if target.starts_with("/api/datasets/org/repo/revision/main") {
        let metadata = format!(
            "{{\"sha\":\"{COMMIT}\",\"siblings\":[{{\"rfilename\":\"trace.jsonl\",\"size\":{}}}]}}",
            body.len()
        );
        ("200 OK", metadata)
    } else if target == format!("/datasets/org/repo/resolve/{COMMIT}/trace.jsonl") {
        ("200 OK", body.to_owned())
    } else {
        ("404 Not Found", String::new())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn serve_http_failure(mut stream: TcpStream, status: u16, _requests: &Mutex<Vec<String>>) {
    let mut buffer = [0_u8; 4096];
    let _ = stream.read(&mut buffer);
    let response = if status == 302 {
        "HTTP/1.1 302 Found\r\nLocation: http://user:secret-canary@example.invalid/private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_owned()
    } else {
        format!("HTTP/1.1 {status} Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    };
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn trusted_tempdir() -> tempfile::TempDir {
    #[cfg(unix)]
    {
        let root = std::env::var_os("AIPERF_TEST_TEMP_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
        tempfile::tempdir_in(std::fs::canonicalize(root).unwrap()).unwrap()
    }
    #[cfg(not(unix))]
    {
        tempfile::tempdir().unwrap()
    }
}

fn run_remote_profile(
    harness: &AIPerfHarness,
    args: &str,
    secs: u64,
    artifact_dir: &Path,
    extra_env: &[(&str, &str)],
) -> RunResult {
    harness.run_env_timeout_in_artifact_dir(args, extra_env, secs, artifact_dir)
}

fn profile_args(mock_url: &str, input: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} --url {mock_url} --endpoint-type chat \
         --input-file {input} --custom-dataset-type mooncake_trace \
         --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot"
    )
}

fn assert_changed_version_failure(result: &RunResult) {
    assert!(
        result
            .stdout
            .contains("changed after its version was pinned"),
        "the child failure must name the access-stage version pin on stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
}

fn assert_remote_receipt(result: &RunResult, expected_phase: &str, expected_ref: &str) {
    assert!(
        result.success(),
        "remote profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), 2.0);
    let export = result.artifacts.json();
    let phases = export["input_config"]["phases"].as_array().unwrap();
    let profiling = phases
        .iter()
        .find(|phase| phase["kind"] == "profiling")
        .expect("profiling phase");
    assert_eq!(profiling["type"], expected_phase, "{export:#}");
    let dataset = &export["metadata"]["dataset"];
    assert_eq!(dataset["source_type"], "remote_file");
    assert_eq!(dataset["ref"], expected_ref);
    assert_eq!(dataset["format"], "mooncake_trace");
    assert_eq!(dataset["files"].as_array().unwrap().len(), 1);
    assert_eq!(dataset["files"][0]["sha256"].as_str().unwrap().len(), 64);
}

#[tokio::test]
async fn loopback_http_timestamped_trace_promotes_and_exports_provenance() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &profile_args(&h.mock.url, &input),
        120,
        &h.artifact_path().join("http-timestamped"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&result, "fixed_schedule", &input);
    assert!(origin.saw_range(), "planning did not issue a prefix read");
}

#[tokio::test]
async fn loopback_http_untimestamped_trace_keeps_concurrency_schedule() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"input_length\":64,\"output_length\":1}\n",
        "{\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &profile_args(&h.mock.url, &input),
        120,
        &h.artifact_path().join("http-untimestamped"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&result, "concurrency", &input);
}

#[tokio::test]
async fn loopback_non_trace_remote_input_never_promotes_fixed_schedule() {
    let h = AIPerfHarness::new().await;
    let body = "{\"text\":\"hello\",\"timestamp\":0}\n{\"text\":\"world\",\"timestamp\":1000}\n";
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, &input).replace("mooncake_trace", "single_turn");
    let result = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("http-single-turn"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        result.success(),
        "non-trace remote profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), 2.0);
    let export = result.artifacts.json();
    let profiling = export["input_config"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["kind"] == "profiling")
        .expect("profiling phase");
    assert_eq!(profiling["type"], "concurrency", "{export:#}");
    assert_eq!(export["metadata"]["dataset"]["format"], "single_turn");
}

#[tokio::test]
async fn loopback_remote_weka_promotes_by_type() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"id\":\"remote-weka\",\"models\":[\"gpt-4\"],\"block_size\":64,",
        "\"hash_id_scope\":\"local\",",
        "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"gpt-4\",\"in\":64,",
        "\"out\":4,\"hash_ids\":[1],\"input_types\":[\"text\"],",
        "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.01,",
        "\"think_time\":0.0}]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, &input).replace("mooncake_trace", "weka_trace");
    let result = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-weka-type"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        result.success(),
        "remote WEKA profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    // The fixed schedule executes this document's single nested WEKA request;
    // it does not repeat the record to meet the generic two-request budget.
    assert_eq!(result.artifacts.request_count(), 1.0);
    let export = result.artifacts.json();
    let profiling = export["input_config"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["kind"] == "profiling")
        .expect("profiling phase");
    assert_eq!(profiling["type"], "fixed_schedule", "{export:#}");
    assert_eq!(export["metadata"]["dataset"]["format"], "weka_trace");
}

/// The remote prefix sniff applies the oracle's TraceLab content
/// probe, so a remote record whose first `timing_events` entry is timestamped
/// promotes to `fixed_schedule` exactly as a local file does.
#[tokio::test]
async fn loopback_timestamped_tracelab_promotes_on_its_first_timing_event() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"claude:native-binary\",\"round_index\":0,\"model\":\"gpt-4\",",
        "\"input_tokens_total\":64,\"prefix_tokens\":0,\"newly_append_tokens\":64,",
        "\"output_tokens\":4,\"timing_events\":[",
        "{\"event_type\":\"user_message\",\"timestamp\":\"2026-08-25T00:00:00Z\"},",
        "{\"event_type\":\"text\",\"timestamp\":\"2026-08-25T00:00:00.010Z\"}]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, &input).replace("mooncake_trace", "tracelab");
    let result = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-tracelab-type"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        result.success(),
        "remote TraceLab profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    // The fixed schedule executes this document's single recorded round; it
    // does not repeat the record to meet the generic two-request budget.
    assert_eq!(result.artifacts.request_count(), 1.0);
    let export = result.artifacts.json();
    let profiling = export["input_config"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["kind"] == "profiling")
        .expect("profiling phase");
    assert_eq!(profiling["type"], "fixed_schedule", "{export:#}");
    assert_eq!(export["metadata"]["dataset"]["format"], "tracelab");
}

#[tokio::test]
async fn loopback_http_offline_reuses_the_production_warm_entry() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, &input);
    let warm = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("http-offline-warm"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&warm, "fixed_schedule", &input);
    let requests_after_warm = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("http-offline-read"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&offline, "fixed_schedule", &input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn loopback_last_modified_parent_engine_profile_then_offline_without_origin() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = last_modified_origin(body);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, &input);
    let online = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("last-modified-online"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&online, "fixed_schedule", &input);
    let online_export = online.artifacts.json();
    let online_dataset = &online_export["metadata"]["dataset"];
    assert_eq!(online_dataset["resolved_version"], "unversioned");
    assert!(
        online_dataset["pinned_ref"]
            .as_str()
            .unwrap()
            .contains("#sha256="),
        "raw export must retain the content backstop: {online_dataset:#}"
    );

    let requests_after_online = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("last-modified-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&offline, "fixed_schedule", &input);
    assert_eq!(
        offline.artifacts.json()["metadata"]["dataset"]["resolved_version"],
        "unversioned"
    );
    assert_eq!(
        origin.request_count(),
        requests_after_online,
        "offline parent and engine resolution must not contact the dataset origin"
    );
}

#[tokio::test]
async fn loopback_s3_object_runs_through_the_native_profile() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, true);
    let input = "s3://bucket/trace.jsonl?versionId=v1".to_owned();
    let cache = trusted_tempdir();
    let dataset_cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &profile_args(&h.mock.url, &input),
        120,
        &h.artifact_path().join("s3-object"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("AWS_ACCESS_KEY_ID", "loopback"),
            ("AWS_SECRET_ACCESS_KEY", "loopback"),
            ("AWS_REGION", "us-east-1"),
            ("AWS_ENDPOINT_URL_S3", &origin.base_url),
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&result, "fixed_schedule", &input);
    let dataset = &result.artifacts.json()["metadata"]["dataset"];
    assert_eq!(dataset["resolved_version"], "v:v1");
    assert!(
        dataset["pinned_ref"]
            .as_str()
            .unwrap()
            .contains("versionId=v1")
    );
    assert!(origin.saw_range(), "S3 planning did not issue a ranged GET");
    let requests_after_warm = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &profile_args(&h.mock.url, &input),
        120,
        &h.artifact_path().join("s3-object-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            (
                "AIPERF_DATASET_CACHE_DIR",
                dataset_cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("AWS_ACCESS_KEY_ID", "loopback"),
            ("AWS_SECRET_ACCESS_KEY", "loopback"),
            ("AWS_REGION", "us-east-1"),
            ("AWS_ENDPOINT_URL_S3", &origin.base_url),
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&offline, "fixed_schedule", &input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn loopback_s3_manifest_prefix_runs_online_then_offline() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"id\":\"remote-weka\",\"models\":[\"gpt-4\"],\"block_size\":64,",
        "\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,",
        "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"gpt-4\",\"in\":64,",
        "\"out\":4,\"hash_ids\":[1],\"input_types\":[\"text\"],",
        "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.01,",
        "\"think_time\":0.0}]}\n"
    );
    let origin = Origin::start_s3_prefix(body);
    let input = "s3://bucket/";
    let cache = trusted_tempdir();
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {input} --custom-dataset-type weka_trace --fixed-schedule \
         --ignore-trace-delays --request-count 1 --concurrency 1 --workers-max 1 \
         --tokenizer builtin --export-level raw --ui none --no-gpu-telemetry \
         --no-server-metrics --no-auto-plot",
        h.mock.url
    );
    let online = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("s3-prefix-online"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AWS_ACCESS_KEY_ID", "loopback"),
            ("AWS_SECRET_ACCESS_KEY", "loopback"),
            ("AWS_REGION", "us-east-1"),
            ("AWS_ENDPOINT_URL_S3", &origin.base_url),
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("HF_HUB_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        online.success(),
        "S3 prefix failed:\nstdout:\n{}\nstderr:\n{}",
        online.stdout,
        online.stderr
    );
    let dataset = &online.artifacts.json()["metadata"]["dataset"];
    assert_eq!(dataset["source_type"], "remote_file");
    assert!(
        dataset["resolved_version"]
            .as_str()
            .unwrap()
            .starts_with("list:")
    );
    assert_eq!(dataset["files"].as_array().unwrap().len(), 2);
    let requests = origin.requests.lock().unwrap();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.contains("list-type=2"))
            .count(),
        3,
        "cold planning performs two listings; execution performs one fresh listing before its warm cache hit"
    );
    assert!(
        requests
            .iter()
            .any(|request| request.contains("If-Match: \"a\"")
                || request.contains("if-match: \"a\""))
    );
    drop(requests);
    let requests_after_warm = origin.request_count();

    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("s3-prefix-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("AWS_ACCESS_KEY_ID", "loopback"),
            ("AWS_SECRET_ACCESS_KEY", "loopback"),
            ("AWS_REGION", "us-east-1"),
            ("AWS_ENDPOINT_URL_S3", &origin.base_url),
            ("AWS_EC2_METADATA_DISABLED", "true"),
            ("HF_HUB_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        offline.success(),
        "offline S3 prefix failed:\nstdout:\n{}\nstderr:\n{}",
        offline.stdout,
        offline.stderr
    );
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn loopback_hf_file_runs_online_then_offline() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start_hf(body);
    let input = "hf://org/repo/trace.jsonl";
    let cache = trusted_tempdir();
    let args = profile_args(&h.mock.url, input);
    let online = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("hf-online"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_ENDPOINT", &origin.base_url),
            ("HF_HUB_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&online, "fixed_schedule", input);
    assert_eq!(
        online.artifacts.json()["metadata"]["dataset"]["resolved_version"],
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    );
    let requests_after_warm = origin.request_count();

    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("hf-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_ENDPOINT", &origin.base_url),
            ("HF_HUB_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&offline, "fixed_schedule", input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

fn write_remote_config(h: &AIPerfHarness, name: &str, input: &str) -> std::path::PathBuf {
    let path = h.artifact_path().join(name);
    std::fs::write(
        &path,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint: {{type: chat, url: {:?}}}\n  dataset: {{type: file, format: mooncake_trace, path: {:?}}}\n  phases: [{{type: concurrency, concurrency: 1, requests: 2}}]\n",
            h.mock.url, input
        ),
    )
    .unwrap();
    path
}

fn config_remote_args(config: &Path) -> String {
    format!(
        "--config {} --request-count 2 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        config.display()
    )
}

#[tokio::test]
async fn omitted_endpoint_type_uses_the_default_before_any_data_download() {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start_with_sidecar_policy("{\"input_length\":64}\n", false, true);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --input-file {input} \
             --custom-dataset-type mooncake_trace --request-count 1 --concurrency 1 \
             --workers-max 1 --tokenizer builtin --ui none --no-gpu-telemetry \
             --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("default-endpoint-manifest"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        !result.success(),
        "the default chat endpoint must be checked"
    );
    assert!(result.stderr.contains("incompatible") || result.stderr.contains("embeddings"));
    assert!(
        origin.requests.lock().unwrap().iter().all(|request| {
            !request.starts_with("GET /trace.jsonl ") || request.contains("Range: bytes=")
        }),
        "compatibility must fail before a full data GET"
    );
}

#[tokio::test]
async fn config_authored_dataset_path_preserves_parent_access_without_timestamp_promotion() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-config.yaml", &input);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &config_remote_args(&config),
        120,
        &h.artifact_path().join("config-remote"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&result, "concurrency", &input);
    let dataset = &result.artifacts.json()["metadata"]["dataset"];
    assert_eq!(dataset["resolved_version"], "etag:\"v1\"");
}

#[tokio::test]
async fn config_authored_dataset_path_refuses_a_changed_execution_version() {
    let h = AIPerfHarness::new().await;
    let first = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let second = concat!(
        "{\"timestamp\":100,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":150,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = changing_origin(first, second);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-changed-config.yaml", &input);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &config_remote_args(&config),
        120,
        &h.artifact_path().join("config-changed-remote"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        !result.success(),
        "config execution must refuse the version changed after parent access: {}",
        result.stderr
    );
    assert_changed_version_failure(&result);
}

#[tokio::test]
async fn config_cli_fixed_schedule_accepts_timestamped_remote_dataset() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-fixed-config.yaml", &input);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!("{} --fixed-schedule", config_remote_args(&config)),
        120,
        &h.artifact_path().join("config-fixed-remote"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_remote_receipt(&result, "fixed_schedule", &input);
}

#[tokio::test]
async fn config_cli_fixed_schedule_rejects_untimestamped_remote_dataset() {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start("{\"input_length\":64,\"output_length\":1}\n", false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-untimed-config.yaml", &input);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!("{} --fixed-schedule", config_remote_args(&config)),
        120,
        &h.artifact_path().join("config-untimed-remote"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(!result.success());
    assert!(
        result
            .stderr
            .contains("fixed_schedule which requires timestamp or delay fields"),
        "stderr: {}",
        result.stderr
    );
}

#[tokio::test]
async fn config_authored_fixed_schedule_rejects_untimestamped_remote_dataset() {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start("{\"input_length\":64,\"output_length\":1}\n", false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-authored-fixed-config.yaml", &input);
    let yaml = std::fs::read_to_string(&config).unwrap().replace(
        "phases: [{type: concurrency, concurrency: 1, requests: 2}]",
        "phases: [{type: fixed_schedule}]",
    );
    std::fs::write(&config, yaml).unwrap();
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &config_remote_args(&config),
        120,
        &h.artifact_path().join("config-authored-fixed-remote"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(!result.success());
    assert!(
        result
            .stderr
            .contains("fixed_schedule which requires timestamp or delay fields"),
        "stderr: {}",
        result.stderr
    );
}

#[tokio::test]
async fn loopback_remote_dag_materializes_with_an_explicit_stop_condition() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"chain\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"remote hop\"}],\"max_tokens\":4}",
        "]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {input} --custom-dataset-type dag_jsonl \
             --request-count 1 --concurrency 1 --workers-max 1 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("remote-dag"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        result.success(),
        "remote DAG failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0]["payload"]["messages"][0]["content"],
        "remote hop"
    );
    let dataset = &result.artifacts.json()["metadata"]["dataset"];
    assert_eq!(dataset["source_type"], "remote_file");
    assert_eq!(dataset["ref"], input);
    assert_eq!(dataset["resolved_version"], "etag:\"v1\"");
    assert_eq!(dataset["files"].as_array().unwrap().len(), 1);
    assert_eq!(dataset["files"][0]["sha256"].as_str().unwrap().len(), 64);
}

#[tokio::test]
async fn loopback_remote_dag_trajectory_materializes_and_reuses_offline() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"chain\",\"context_mode\":\"message_array_with_responses\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"remote hop\"}],\"max_tokens\":4,\"timestamp\":0}",
        ",",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"remote hop\"},{\"role\":\"assistant\",\"content\":\"recorded hop\"},{\"role\":\"user\",\"content\":\"remote followup\"}],\"max_tokens\":4,\"timestamp\":1800000}",
        "]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    // The second-lap follow-up retires the slice after its primer and measured turns.
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {input} --custom-dataset-type dag_jsonl --replay-engine trajectory --scenario agentperf-v2 \
         --request-count 4 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        h.mock.url
    );
    let warm = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-dag-trajectory-warm"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&warm, &input);
    assert!(
        warm.artifacts.raw_records()[0]["payload"]["messages"][0]["content"]
            .as_str()
            .is_some_and(|content| content.starts_with("[rid:") && content.ends_with("remote hop"))
    );
    let requests_after_warm = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-dag-trajectory-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&offline, &input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn loopback_remote_dag_trajectory_two_worker_groups() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"chain\",\"context_mode\":\"message_array_with_responses\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"remote hop\"}],\"max_tokens\":4,\"timestamp\":0}",
        ",",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"remote hop\"},{\"role\":\"assistant\",\"content\":\"recorded hop\"},{\"role\":\"user\",\"content\":\"remote followup\"}],\"max_tokens\":4,\"timestamp\":1800000}",
        "]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    // The second-lap follow-up retires the slice after its primer and measured turns.
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {input} --custom-dataset-type dag_jsonl --replay-engine trajectory \
         --scenario agentperf-v2 --worker-groups 2 --request-count 4 --concurrency 1 \
         --tokenizer builtin --export-level raw --ui none --no-gpu-telemetry \
         --no-server-metrics --no-auto-plot",
        h.mock.url
    );
    let warm = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-dag-trajectory-workers-warm"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&warm, &input);
    assert_eq!(warm.artifacts.raw_records().len(), 4);
    assert!(
        warm.artifacts.raw_records()[0]["payload"]["messages"][0]["content"]
            .as_str()
            .is_some_and(|content| content.starts_with("[rid:") && content.ends_with("remote hop"))
    );
    let requests_after_warm = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path()
            .join("remote-dag-trajectory-workers-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&offline, &input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn changed_remote_dag_trajectory_fails_the_parent_pin() {
    let h = AIPerfHarness::new().await;
    let first = concat!(
        "{\"session_id\":\"first\",\"context_mode\":\"message_array_with_responses\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"first\"}],\"max_tokens\":4,\"timestamp\":0}",
        "]}\n"
    );
    let second = concat!(
        "{\"session_id\":\"second\",\"context_mode\":\"message_array_with_responses\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"second\"}],\"max_tokens\":4,\"timestamp\":0}",
        "]}\n"
    );
    let origin = changing_origin(first, second);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {input} --custom-dataset-type dag_jsonl --replay-engine trajectory --scenario agentperf-v2 \
             --request-count 1 --concurrency 1 --workers-max 1 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("changed-remote-dag-trajectory"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(!result.success());
    assert_changed_version_failure(&result);
}

#[tokio::test]
async fn changed_remote_dag_with_explicit_stop_fails_the_parent_pin() {
    let h = AIPerfHarness::new().await;
    let first = concat!(
        "{\"session_id\":\"first\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"first\"}],\"max_tokens\":4}",
        "]}\n"
    );
    let second = concat!(
        "{\"session_id\":\"second\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"second\"}],\"max_tokens\":4}",
        "]}\n"
    );
    let origin = changing_origin(first, second);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {input} --custom-dataset-type dag_jsonl \
             --request-count 1 --concurrency 1 --workers-max 1 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("changed-remote-dag"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(!result.success());
    assert_changed_version_failure(&result);
}

fn assert_graph_remote_metadata(result: &RunResult, input: &str) {
    assert!(
        result.success(),
        "remote graph failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let dataset = &result.artifacts.json()["metadata"]["dataset"];
    assert_eq!(
        dataset["source_type"],
        "remote_file",
        "metadata={:#} input_datasets={:#}",
        result.artifacts.json()["metadata"],
        result.artifacts.json()["input_config"]["datasets"]
    );
    assert_eq!(dataset["ref"], input);
    assert_eq!(dataset["resolved_version"], "etag:\"v1\"");
    assert_eq!(dataset["files"].as_array().unwrap().len(), 1);
    assert_eq!(dataset["files"][0]["sha256"].as_str().unwrap().len(), 64);
}

#[tokio::test]
async fn loopback_remote_weka_exports_graph_provenance() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"id\":\"remote-weka\",\"models\":[\"gpt-4\"],\"block_size\":64,",
        "\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,",
        "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"gpt-4\",\"in\":64,",
        "\"out\":4,\"hash_ids\":[1],\"input_types\":[\"text\"],",
        "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.01,",
        "\"think_time\":0.0}]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {input} --custom-dataset-type weka_trace --fixed-schedule \
             --ignore-trace-delays --request-count 1 --concurrency 1 --workers-max 1 \
             --tokenizer builtin --export-level raw --ui none --no-gpu-telemetry \
             --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("remote-weka"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&result, &input);
}

#[tokio::test]
async fn loopback_remote_weka_trajectory_materializes_and_reuses_offline() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"id\":\"remote-weka\",\"models\":[\"gpt-4\"],\"block_size\":64,",
        "\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,",
        "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"gpt-4\",\"in\":64,",
        "\"out\":4,\"hash_ids\":[1],\"input_types\":[\"text\"],",
        "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.01,",
        "\"think_time\":0.0}]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --input-file {input} --custom-dataset-type weka_trace --replay-engine trajectory \
         --request-count 1 --concurrency 1 --workers-max 1 --tokenizer builtin \
         --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        h.mock.url
    );
    let warm = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-weka-trajectory-warm"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&warm, &input);
    let requests_after_warm = origin.request_count();
    let offline = run_remote_profile(
        &h,
        &args,
        120,
        &h.artifact_path().join("remote-weka-trajectory-offline"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&offline, &input);
    assert_eq!(origin.request_count(), requests_after_warm);
}

#[tokio::test]
async fn loopback_remote_tracelab_exports_graph_provenance() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"claude:native-binary\",\"round_index\":0,\"model\":\"gpt-4\",",
        "\"input_tokens_total\":64,\"prefix_tokens\":0,\"newly_append_tokens\":64,",
        "\"output_tokens\":4,\"timing_events\":[",
        "{\"event_type\":\"user_message\",\"timestamp\":\"2026-08-25T00:00:00Z\"},",
        "{\"event_type\":\"text\",\"timestamp\":\"2026-08-25T00:00:00.010Z\"}]}\n"
    );
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {input} --custom-dataset-type tracelab --ignore-trace-delays \
             --num-conversations 1 --concurrency 1 --workers-max 1 --tokenizer builtin \
             --export-level raw --ui none --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            h.mock.url
        ),
        120,
        &h.artifact_path().join("remote-tracelab"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert_graph_remote_metadata(&result, &input);
}

#[tokio::test]
async fn config_dag_without_stop_condition_fails_before_remote_access() {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start("{\"session_id\":\"chain\",\"turns\":[]}\n", false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_config(&h, "remote-dag-no-stop.yaml", &input);
    let yaml = std::fs::read_to_string(&config)
        .unwrap()
        .replace("mooncake_trace", "dag_jsonl")
        .replace(
            "phases: [{type: concurrency, concurrency: 1, requests: 2}]",
            "phases: [{type: concurrency, concurrency: 1}]",
        );
    std::fs::write(&config, yaml).unwrap();
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &config_remote_args(&config).replace(" --request-count 2", ""),
        120,
        &h.artifact_path().join("config-dag-no-stop"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(!result.success());
    assert!(
        result
            .stderr
            .contains("remote dag_jsonl dataset requires an explicit stop condition"),
        "stderr: {}",
        result.stderr
    );
    assert_eq!(origin.request_count(), 0);
}

#[tokio::test]
async fn config_phase_stop_forms_allow_a_bounded_remote_dag() {
    let h = AIPerfHarness::new().await;
    let body = concat!(
        "{\"session_id\":\"chain\",\"turns\":[",
        "{\"model\":\"gpt-4\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],",
        "\"max_tokens\":4}]}\n"
    );
    for (name, stop) in [
        ("requests", "requests: 1"),
        ("sessions", "sessions: 1"),
        ("duration", "duration: 1.0"),
    ] {
        let origin = Origin::start(body, false);
        let input = format!("{}/trace.jsonl", origin.base_url);
        let config = write_remote_config(&h, &format!("remote-dag-{name}.yaml"), &input);
        let yaml = std::fs::read_to_string(&config)
            .unwrap()
            .replace("mooncake_trace", "dag_jsonl");
        let yaml = yaml.replace(
            "phases: [{type: concurrency, concurrency: 1, requests: 2}]",
            &format!("phases:\n  - type: concurrency\n    concurrency: 1\n    {stop}"),
        );
        std::fs::write(&config, yaml).unwrap();
        let cache = trusted_tempdir();
        let result = run_remote_profile(
            &h,
            &config_remote_args(&config).replace(" --request-count 2", ""),
            120,
            &h.artifact_path().join(format!("config-dag-{name}")),
            &[
                (
                    "AIPERF_DATASET_REMOTE_CACHE_DIR",
                    cache.path().to_str().unwrap(),
                ),
                ("HF_HUB_OFFLINE", "0"),
                ("NO_PROXY", "127.0.0.1,localhost"),
                ("no_proxy", "127.0.0.1,localhost"),
            ],
        );
        assert!(
            result.success(),
            "Config stop form {name} failed:\nstdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
    }
}

#[tokio::test]
async fn remote_dag_without_an_authored_stop_condition_fails_before_access() {
    let h = AIPerfHarness::new().await;
    let result = h.run_no_server_env(
        "profile --model gpt-4 --url http://127.0.0.1:1 --endpoint-type chat \
         --input-file https://127.0.0.1:9/graph.jsonl --custom-dataset-type dag_jsonl \
         --tokenizer builtin --ui none",
        &[("HF_HUB_OFFLINE", "0")],
    );
    assert!(!result.success());
    assert!(
        result
            .stderr
            .contains("remote dag_jsonl dataset requires an explicit stop condition"),
        "stderr:\n{}",
        result.stderr
    );
}

#[tokio::test]
async fn redirect_and_auth_failures_expose_safe_recovery_without_profile_artifacts() {
    let h = AIPerfHarness::new().await;
    for (status, expected) in [
        (
            302,
            "Download the file yourself and load the local copy with --input-file",
        ),
        (401, "URL userinfo credentials or HF_TOKEN"),
    ] {
        let origin = Origin::start_http_failure(status);
        let input = if status == 401 {
            format!(
                "http://user:secret-canary@{}/trace.jsonl",
                origin.base_url.trim_start_matches("http://")
            )
        } else {
            format!("{}/trace.jsonl", origin.base_url)
        };
        let cache = trusted_tempdir();
        let artifact_dir = h.artifact_path().join(format!("http-failure-{status}"));
        let result = run_remote_profile(
            &h,
            &profile_args(&h.mock.url, &input),
            120,
            &artifact_dir,
            &[
                (
                    "AIPERF_DATASET_REMOTE_CACHE_DIR",
                    cache.path().to_str().unwrap(),
                ),
                ("HF_HUB_OFFLINE", "0"),
                ("NO_PROXY", "127.0.0.1,localhost"),
                ("no_proxy", "127.0.0.1,localhost"),
            ],
        );
        assert!(!result.success(), "HTTP {status} unexpectedly succeeded");
        assert!(
            result.stderr.contains(expected),
            "stderr: {}",
            result.stderr
        );
        assert!(
            !result.stderr.contains("secret-canary"),
            "stderr: {}",
            result.stderr
        );
        assert!(
            !result.stdout.contains("secret-canary"),
            "stdout: {}",
            result.stdout
        );
        if artifact_dir.exists() {
            assert!(
                std::fs::read_dir(&artifact_dir)
                    .unwrap()
                    .filter_map(|entry| entry.ok())
                    .all(|entry| {
                        !entry
                            .file_name()
                            .to_string_lossy()
                            .starts_with("profile_export")
                    }),
                "failed HTTP {status} produced a profile export"
            );
        }
    }
}

/// Serve one version through the first full download, then a second valid
/// version. Planning and execution must not silently accept different bytes.
fn changing_origin(first: &'static str, second: &'static str) -> Origin {
    changing_origin_with_version_policy(first, second, true)
}

fn changing_origin_with_version_policy(
    first: &'static str,
    second: &'static str,
    change_version: bool,
) -> Origin {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind changing origin");
    let address = listener.local_addr().expect("changing origin address");
    let stop = Arc::new(AtomicBool::new(false));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let full_gets = Arc::new(Mutex::new(0_usize));
    let stopping = Arc::clone(&stop);
    let captured = Arc::clone(&requests);
    let served = Arc::clone(&full_gets);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            if stopping.load(Ordering::Relaxed) {
                return;
            }
            let Ok(stream) = stream else { continue };
            serve_changed(stream, first, second, change_version, &captured, &served);
        }
    });
    Origin {
        base_url: format!("http://{address}"),
        stop,
        requests,
    }
}

fn serve_changed(
    mut stream: TcpStream,
    first: &str,
    second: &str,
    change_version: bool,
    requests: &Mutex<Vec<String>>,
    full_gets: &Mutex<usize>,
) {
    let mut buffer = [0_u8; 16384];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]).into_owned();
    requests.lock().unwrap().push(request.clone());
    let mut lines = request.lines();
    let first_line = lines.next().unwrap_or_default();
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or(target);
    let is_data = path == "/trace.jsonl";
    let range = request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if !name.eq_ignore_ascii_case("range") {
            return None;
        }
        value.trim().strip_prefix("bytes=0-")?.parse::<usize>().ok()
    });
    let full_data_get = is_data && method == "GET" && range.is_none();
    let generation = {
        let mut full_gets = full_gets.lock().unwrap();
        let generation = *full_gets;
        if full_data_get {
            *full_gets += 1;
        }
        generation
    };
    let (body, etag) = if generation == 0 {
        (first, "\"v1\"")
    } else {
        (second, if change_version { "\"v2\"" } else { "\"v1\"" })
    };
    let response = if is_data && method == "HEAD" {
        format!("HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: {etag}\r\nConnection: close\r\n\r\n")
    } else if is_data && method == "GET" {
        let (status, payload, content_range) = match range {
            Some(end) => {
                let count = end.saturating_add(1).min(body.len());
                (
                    "206 Partial Content",
                    &body[..count],
                    format!("Content-Range: bytes 0-{}/{}\r\n", count - 1, body.len()),
                )
            }
            None => ("200 OK", body, String::new()),
        };
        format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: {etag}\r\n{content_range}Connection: close\r\n\r\n{payload}",
            payload.len(),
        )
    } else {
        let payload = "<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code><Message>missing</Message></Error>";
        format!(
            "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\nContent-Type: application/xml\r\nConnection: close\r\n\r\n{payload}",
            payload.len(),
        )
    };
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

#[tokio::test]
async fn changed_origin_between_planning_and_execution_fails_the_pin() {
    let h = AIPerfHarness::new().await;
    let first = concat!(
        "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
    );
    let second = concat!(
        "{\"timestamp\":100,\"input_length\":64,\"output_length\":1}\n",
        "{\"timestamp\":150,\"input_length\":64,\"output_length\":1}\n"
    );
    let origin = changing_origin(first, second);
    // The query is a credential canary: the execution pin must not be built
    // from the redacted export spelling, or the second resolution loses it.
    let input = format!("{}/trace.jsonl?X-Amz-Signature=secret", origin.base_url);
    let cache = trusted_tempdir();
    let result = run_remote_profile(
        &h,
        &profile_args(&h.mock.url, &input),
        120,
        &h.artifact_path().join("changed-origin"),
        &[
            (
                "AIPERF_DATASET_REMOTE_CACHE_DIR",
                cache.path().to_str().unwrap(),
            ),
            ("HF_HUB_OFFLINE", "0"),
            ("TRANSFORMERS_OFFLINE", "0"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
    );
    assert!(
        !result.success(),
        "the execution stage must refuse bytes that changed after planning:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_changed_version_failure(&result);
    let requests = origin.requests.lock().unwrap();
    let data_requests = requests
        .iter()
        .filter(|request| {
            request
                .split_whitespace()
                .nth(1)
                // Sidecar requests may omit credentials; only the exact data
                // path belongs to the credential-preservation assertion.
                .is_some_and(|target| target.split('?').next() == Some("/trace.jsonl"))
        })
        .collect::<Vec<_>>();
    assert!(!data_requests.is_empty());
    assert!(
        data_requests.iter().all(|request| {
            request
                .split_whitespace()
                .nth(1)
                .is_some_and(|target| target == "/trace.jsonl?X-Amz-Signature=secret")
        }),
        "every planning and execution data request must retain the original credential"
    );
    assert!(
        requests.iter().all(|request| {
            !request.contains("<redacted>") && !request.contains("%3Credacted%3E")
        }),
        "the redacted export spelling must never reach the origin"
    );
}

/// Config for a remote prepared-input archive round trip. The tokenizer is
/// authored so cache creation and the restored profile resolve the same
/// materialization identity without a tokenizer download.
fn write_remote_archive_config(
    h: &AIPerfHarness,
    name: &str,
    input: &str,
    graph: bool,
) -> std::path::PathBuf {
    let (engine, format, phase) = if graph {
        (
            "  replay_engine: graph\n",
            "weka_trace",
            "{type: concurrency, concurrency: 1, sessions: 1}",
        )
    } else {
        (
            "",
            "mooncake_trace",
            "{type: concurrency, concurrency: 1, requests: 2}",
        )
    };
    let path = h.artifact_path().join(name);
    std::fs::write(
        &path,
        format!(
            "schemaVersion: \"2.0\"\nrandom_seed: 7\nbenchmark:\n  model: {DEFAULT_MODEL}\n{engine}  endpoint: {{type: chat, url: {:?}}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: file, format: {format}, path: {:?}}}\n  phases: [{phase}]\n",
            h.mock.url, input
        ),
    )
    .unwrap();
    path
}

/// Profile arguments that leave the archived materialization identity intact:
/// only presentation and export selection, never dataset, phase or runtime.
fn archive_profile_args(config: &Path, archive: Option<&Path>) -> String {
    let mut args = format!(
        "--config {} --tokenizer builtin --export-level raw --ui none \
         --no-gpu-telemetry --no-server-metrics --no-auto-plot",
        config.display()
    );
    if let Some(archive) = archive {
        args.push_str(&format!(" --dataset-cache-archive {}", archive.display()));
    }
    args
}

fn remote_cache_env(cache: &Path, offline: bool) -> Vec<(&'static str, String)> {
    let flag = if offline { "1" } else { "0" };
    let mut env = vec![
        (
            "AIPERF_DATASET_REMOTE_CACHE_DIR",
            cache.display().to_string(),
        ),
        ("HF_HUB_OFFLINE", flag.to_owned()),
        ("TRANSFORMERS_OFFLINE", flag.to_owned()),
        ("NO_PROXY", "127.0.0.1,localhost".to_owned()),
        ("no_proxy", "127.0.0.1,localhost".to_owned()),
    ];
    env.push(("AIPERF_DATASET_REMOTE_OFFLINE", flag.to_owned()));
    env
}

fn borrowed_env<'a>(env: &'a [(&'static str, String)]) -> Vec<(&'static str, &'a str)> {
    env.iter()
        .map(|(name, value)| (*name, value.as_str()))
        .collect()
}

/// Create a prepared-input archive from a remote config in its own process.
fn create_remote_archive(config: &Path, archive: &Path, cache: &Path) {
    let output = std::process::Command::new(exec_binary())
        .args(["cache", "create", "--config"])
        .arg(config)
        .arg("--output")
        .arg(archive)
        .envs(remote_cache_env(cache, false))
        .output()
        .expect("spawn aiperf cache create");
    assert!(
        output.status.success(),
        "remote cache create failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(archive.is_file(), "cache create must write the archive");
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Compare complete raw request/output records without process-local identity
/// and clock noise. The allowlist is path-specific: request/correlation/worker/
/// processor identities, raw monotonic and epoch stamps, transport identity
/// headers, and the mock provider's top-level completion id/created fields.
/// Field presence, record order, session/turn/phase/source metadata, payloads,
/// HTTP status/errors, every response delta, usage and finish reason survive.
/// Embedded user/tool IDs and fields merely containing `id`/`time` are untouched.
fn archive_request_output_facts(records: &[serde_json::Value]) -> Vec<serde_json::Value> {
    fn replace_present(
        object: &mut serde_json::Value,
        keys: &[&str],
        replacement: serde_json::Value,
    ) {
        for key in keys {
            if let Some(value) = object.get_mut(*key) {
                *value = replacement.clone();
            }
        }
    }
    fn provider_document(text: &str) -> String {
        let mut document: serde_json::Value =
            serde_json::from_str(text).expect("the chat mock emits JSON response documents");
        replace_present(&mut document, &["id"], serde_json::json!("<provider-id>"));
        replace_present(&mut document, &["created"], serde_json::json!(0));
        serde_json::to_string(&document).unwrap()
    }

    let mut facts = records.to_vec();
    for record in &mut facts {
        replace_present(record, &["retry_of"], serde_json::json!("<execution-id>"));
        replace_present(
            record,
            &["start_perf_ns", "response_body_eof_perf_ns"],
            serde_json::json!(0),
        );
        let metadata = record.get_mut("metadata").expect("raw record metadata");
        replace_present(
            metadata,
            &[
                "x_request_id",
                "x_correlation_id",
                "worker_id",
                "record_processor_id",
                "parent_correlation_id",
                "root_correlation_id",
            ],
            serde_json::json!("<execution-id>"),
        );
        replace_present(
            metadata,
            &[
                "credit_issued_ns",
                "request_start_ns",
                "request_ack_ns",
                "request_end_ns",
                "cancellation_time_ns",
                "credit_issued_monotonic_ns",
                "request_start_monotonic_ns",
                "first_token_monotonic_ns",
                "request_end_monotonic_ns",
                "cancellation_time_monotonic_ns",
            ],
            serde_json::json!(0),
        );
        if let Some(headers) = record
            .get_mut("request_headers")
            .and_then(serde_json::Value::as_object_mut)
        {
            for (name, value) in headers {
                if ["x-request-id", "x-correlation-id", "x-session-id"]
                    .iter()
                    .any(|header| name.eq_ignore_ascii_case(header))
                {
                    *value = serde_json::json!("<execution-id>");
                }
            }
        }
        for response in record
            .get_mut("responses")
            .and_then(serde_json::Value::as_array_mut)
            .expect("raw response frames")
        {
            replace_present(response, &["perf_ns"], serde_json::json!(0));
            if let Some(text) = response.get_mut("text") {
                *text = serde_json::json!(provider_document(text.as_str().unwrap()));
            } else {
                for packet in response
                    .get_mut("packets")
                    .and_then(serde_json::Value::as_array_mut)
                    .expect("the chat mock emits text or SSE frames")
                {
                    if packet["name"] == "data" && packet["value"] != "[DONE]" {
                        packet["value"] =
                            serde_json::json!(provider_document(packet["value"].as_str().unwrap()));
                    }
                }
            }
        }
    }
    facts
}

#[test]
fn archive_fact_normalization_retains_semantic_input_and_output() {
    let baseline = serde_json::json!({
        "start_perf_ns": 1, "response_body_eof_perf_ns": 2,
        "metadata": {
            "x_request_id": "first", "conversation_id": "source-conversation", "turn_index": 0,
            "credit_issued_ns": 10, "request_start_ns": 11, "request_ack_ns": 12,
            "request_end_ns": 13, "cancellation_time_ns": 14,
            "credit_issued_monotonic_ns": 15, "request_start_monotonic_ns": 16,
            "first_token_monotonic_ns": 17, "request_end_monotonic_ns": 18,
            "cancellation_time_monotonic_ns": 19,
        },
        "payload": {"messages": [{"role": "user", "content": "keep id/time in text"}]},
        "status": 200,
        "responses": [{"perf_ns": 20, "text": "{\"id\":\"first\",\"created\":1,\"choices\":[{\"delta\":{\"content\":\"answer\"},\"finish_reason\":\"stop\"}],\"usage\":{\"completion_tokens\":1}}"}],
    });
    let expected = archive_request_output_facts(std::slice::from_ref(&baseline));
    let mut volatile = baseline.clone();
    volatile["metadata"]["x_request_id"] = serde_json::json!("second");
    // Vary every normalized clock path independently of the helper's own
    // list, including the five emitted run-relative monotonic companions.
    for key in [
        "credit_issued_ns",
        "request_start_ns",
        "request_ack_ns",
        "request_end_ns",
        "cancellation_time_ns",
        "credit_issued_monotonic_ns",
        "request_start_monotonic_ns",
        "first_token_monotonic_ns",
        "request_end_monotonic_ns",
        "cancellation_time_monotonic_ns",
    ] {
        volatile["metadata"][key] = serde_json::json!(100);
    }
    volatile["start_perf_ns"] = serde_json::json!(101);
    volatile["response_body_eof_perf_ns"] = serde_json::json!(102);
    volatile["responses"][0]["perf_ns"] = serde_json::json!(200);
    let mut provider: serde_json::Value =
        serde_json::from_str(volatile["responses"][0]["text"].as_str().unwrap()).unwrap();
    provider["id"] = serde_json::json!("second-completion");
    provider["created"] = serde_json::json!(1000);
    volatile["responses"][0]["text"] = serde_json::json!(serde_json::to_string(&provider).unwrap());
    assert_eq!(archive_request_output_facts(&[volatile]), expected);
    for pointer in [
        "/payload/messages/0/content",
        "/metadata/turn_index",
        "/metadata/conversation_id",
        "/status",
    ] {
        let mut changed = baseline.clone();
        *changed.pointer_mut(pointer).unwrap() = serde_json::json!("changed");
        assert_ne!(
            archive_request_output_facts(&[changed]),
            expected,
            "{pointer}"
        );
    }
    let mut changed = baseline.clone();
    let mut response: serde_json::Value =
        serde_json::from_str(changed["responses"][0]["text"].as_str().unwrap()).unwrap();
    response["choices"][0]["delta"]["content"] = serde_json::json!("different answer");
    changed["responses"][0]["text"] = serde_json::json!(serde_json::to_string(&response).unwrap());
    assert_ne!(archive_request_output_facts(&[changed]), expected);
}

/// Archive create -> origin-free offline restore -> execution -> raw export.
///
/// A fresh online run fixes the expected `metadata.dataset`. The archive is
/// then created by a separate process with its own remote cache, and the
/// restored run executes offline from that archive: it must contact the
/// origin zero times and export the identical redacted provenance block.
async fn assert_remote_archive_round_trip(graph: bool, body: &'static str) {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start(body, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let label = if graph { "graph" } else { "scheduled" };
    let config =
        write_remote_archive_config(&h, &format!("remote-{label}-archive.yaml"), &input, graph);
    let format = if graph {
        "weka_trace"
    } else {
        "mooncake_trace"
    };

    let fresh_cache = trusted_tempdir();
    let fresh = run_remote_profile(
        &h,
        &archive_profile_args(&config, None),
        120,
        &h.artifact_path().join(format!("remote-{label}-fresh")),
        &borrowed_env(&remote_cache_env(fresh_cache.path(), false)),
    );
    assert!(
        fresh.success(),
        "fresh remote {label} run failed:\nstdout:\n{}\nstderr:\n{}",
        fresh.stdout,
        fresh.stderr
    );
    let expected_count = if graph { 1 } else { 2 };
    let fresh_records = fresh.artifacts.raw_records();
    assert_eq!(
        fresh_records.len(),
        expected_count,
        "fresh {label} request count"
    );
    assert!(
        fresh_records.iter().all(|record| record["error"].is_null()),
        "fresh {label} run recorded errors"
    );
    let expected_facts = archive_request_output_facts(&fresh_records);
    let expected = fresh.artifacts.json()["metadata"]["dataset"].clone();
    assert_eq!(expected["source_type"], "remote_file", "{expected:#}");
    assert_eq!(expected["ref"], input);
    assert_eq!(expected["format"], format);
    assert_eq!(expected["resolved_version"], "etag:\"v1\"");
    let files = expected["files"].as_array().expect("provenance files");
    assert_eq!(files.len(), 1, "{expected:#}");
    assert_eq!(files[0]["sha256"], sha256_hex(body.as_bytes()));
    assert_eq!(files[0]["size_bytes"], body.len());

    let archive_cache = trusted_tempdir();
    let archive = h.artifact_path().join(format!("remote-{label}.tar.zst"));
    create_remote_archive(&config, &archive, archive_cache.path());

    let requests_before_restore = origin.request_count();
    let restored = run_remote_profile(
        &h,
        &archive_profile_args(&config, Some(&archive)),
        120,
        &h.artifact_path().join(format!("remote-{label}-restored")),
        &borrowed_env(&remote_cache_env(archive_cache.path(), true)),
    );
    assert!(
        restored.success(),
        "archive-restored remote {label} run failed:\nstdout:\n{}\nstderr:\n{}",
        restored.stdout,
        restored.stderr
    );
    let restored_records = restored.artifacts.raw_records();
    assert_eq!(
        restored_records.len(),
        expected_count,
        "restored {label} request count"
    );
    assert!(
        restored_records
            .iter()
            .all(|record| record["error"].is_null()),
        "restored {label} run recorded errors"
    );
    assert_eq!(
        archive_request_output_facts(&restored_records),
        expected_facts,
        "restored {label} changed request/output facts or their order"
    );
    assert_eq!(
        restored.artifacts.json()["metadata"]["dataset"],
        expected,
        "archive restoration must export the same redacted remote provenance"
    );
    assert_eq!(
        origin.request_count(),
        requests_before_restore,
        "an offline archive restore must not contact the dataset origin"
    );
}

const MANIFEST_ARCHIVE_ROWS: &str = concat!(
    "{\"input_length\":64,\"output_length\":1}\n",
    "{\"input_length\":80,\"output_length\":1}\n"
);

fn write_untyped_remote_archive_config(h: &AIPerfHarness, input: &str) -> std::path::PathBuf {
    let config = write_remote_archive_config(h, "untyped-archive.yaml", input, false);
    let authored = std::fs::read_to_string(&config).expect("read typed archive fixture");
    let untyped = authored.replace("format: mooncake_trace, ", "");
    assert_ne!(untyped, authored, "fixture must omit the authored format");
    std::fs::write(&config, untyped).expect("write untyped archive fixture");
    config
}

/// The creator hashes the authored, omitted format. The profile parent resolves
/// that same source's manifest before handing the run to the archive consumer.
/// Those two stages must agree without erasing explicit format selections.
#[tokio::test]
async fn remote_manifest_inferred_format_archive_executes_with_unchanged_source_and_pins() {
    assert_untyped_remote_archive_round_trip(Some("mooncake_trace")).await;
    assert_untyped_remote_archive_round_trip(None).await;
}

async fn assert_untyped_remote_archive_round_trip(manifest_format: Option<&'static str>) {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start_with_manifest(MANIFEST_ARCHIVE_ROWS, false, manifest_format, false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_untyped_remote_archive_config(&h, &input);
    let cache = trusted_tempdir();
    let archive = h.artifact_path().join("inferred-format.tar.zst");
    create_remote_archive(&config, &archive, cache.path());

    let requests_before_restore = origin.request_count();
    let receipt = std::process::Command::new(exec_binary())
        .args(["cache", "restore", "--config"])
        .arg(&config)
        .arg("--archive")
        .arg(&archive)
        .envs(remote_cache_env(cache.path(), true))
        .output()
        .expect("check inferred-format archive without source acquisition");
    assert!(
        receipt.status.success(),
        "diagnostic restore failed: {}",
        String::from_utf8_lossy(&receipt.stderr)
    );
    assert!(String::from_utf8_lossy(&receipt.stdout).contains("\"compatible\": true"));

    let restored = run_remote_profile(
        &h,
        &archive_profile_args(&config, Some(&archive)),
        120,
        &h.artifact_path().join("inferred-format-restored"),
        &borrowed_env(&remote_cache_env(cache.path(), true)),
    );
    assert!(
        restored.success(),
        "inferred-format archive failed: stdout={}\nstderr={}",
        restored.stdout,
        restored.stderr
    );
    let records = restored.artifacts.raw_records();
    assert_eq!(
        records.len(),
        2,
        "the restored archive must execute real requests"
    );
    assert!(records.iter().all(|record| record["error"].is_null()));
    let dataset = &restored.artifacts.json()["metadata"]["dataset"];
    assert_eq!(
        dataset["ref"], input,
        "the authored source URL must not change"
    );
    assert_eq!(dataset["resolved_version"], "etag:\"v1\"");
    assert!(
        dataset["format"].is_null(),
        "archive replay must preserve the original omitted selector"
    );
    assert_eq!(
        dataset["manifest_sha256"].is_null(),
        manifest_format.is_none()
    );
    assert_eq!(
        dataset["files"][0]["sha256"],
        sha256_hex(MANIFEST_ARCHIVE_ROWS.as_bytes())
    );
    assert_eq!(origin.request_count(), requests_before_restore);
}

#[tokio::test]
async fn remote_manifest_archive_refuses_an_explicit_mismatched_format() {
    let h = AIPerfHarness::new().await;
    let origin =
        Origin::start_with_manifest(MANIFEST_ARCHIVE_ROWS, false, Some("mooncake_trace"), false);
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_untyped_remote_archive_config(&h, &input);
    let cache = trusted_tempdir();
    let archive = h.artifact_path().join("inferred-format.tar.zst");
    create_remote_archive(&config, &archive, cache.path());
    let authored = std::fs::read_to_string(&config).unwrap();
    let requests_before_restore = origin.request_count();
    for format in ["single_turn", "mooncake_trace"] {
        let explicit = authored.replace(
            "dataset: {type: file, ",
            &format!("dataset: {{type: file, format: {format}, "),
        );
        assert_ne!(explicit, authored);
        std::fs::write(&config, explicit).unwrap();
        let refused = run_remote_profile(
            &h,
            &archive_profile_args(&config, Some(&archive)),
            120,
            &h.artifact_path().join(format!("explicit-{format}")),
            &borrowed_env(&remote_cache_env(cache.path(), true)),
        );
        assert!(!refused.success(), "explicit {format} was accepted");
        let diagnostic = format!("{}\n{}", refused.stdout, refused.stderr);
        if format == "single_turn" {
            assert!(
                diagnostic.contains("format") && diagnostic.contains("manifest"),
                "{diagnostic}"
            );
        } else {
            // Without authoritative equivalence, even the same loader cannot
            // erase the difference from the creator's omitted-format identity.
            assert!(
                diagnostic.contains("incompatible")
                    && diagnostic.contains("materialization_config_blake3"),
                "{diagnostic}"
            );
        }
        assert!(
            refused
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .is_none()
        );
        assert_eq!(origin.request_count(), requests_before_restore);
    }
}

/// Only the sidecar changes: object URL, ETag, data bytes and SHA-256 remain
/// identical. Source pins alone must not authorize another scheduled loader.
#[tokio::test]
async fn remote_archive_refuses_sidecar_only_inferred_loader_drift() {
    let h = AIPerfHarness::new().await;
    let (origin, manifest_format) = Origin::start_with_manifest_control(
        MANIFEST_ARCHIVE_ROWS,
        false,
        Some("mooncake_trace"),
        false,
    );
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_untyped_remote_archive_config(&h, &input);
    let archive_cache = trusted_tempdir();
    let archive = h.artifact_path().join("sidecar-drift.tar.zst");
    create_remote_archive(&config, &archive, archive_cache.path());
    *manifest_format.lock().unwrap() = Some("single_turn");
    // A fresh cache forces the parent to observe the new sidecar, rather than
    // satisfying this negative control from its creator's cached manifest.
    let profile_cache = trusted_tempdir();
    let refused = run_remote_profile(
        &h,
        &archive_profile_args(&config, Some(&archive)),
        120,
        &h.artifact_path().join("sidecar-only-drift-refused"),
        &borrowed_env(&remote_cache_env(profile_cache.path(), false)),
    );
    assert!(
        !refused.success(),
        "sidecar-only loader drift reused the previous archive"
    );
    let diagnostic = format!("{}\n{}", refused.stdout, refused.stderr);
    assert!(
        diagnostic.contains("publisher manifest") && diagnostic.contains("differs"),
        "{diagnostic}"
    );
    assert!(
        refused
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none()
    );
    assert!(
        origin
            .requests
            .lock()
            .unwrap()
            .iter()
            .filter(|request| { request.starts_with("GET /trace.jsonl.aiperf.json ") })
            .count()
            >= 2,
        "the new sidecar must actually be requested"
    );
}

#[tokio::test]
async fn remote_archive_refuses_manifest_appearance_and_removal() {
    for (before, after) in [
        (None, Some("mooncake_trace")),
        (Some("mooncake_trace"), None),
    ] {
        let h = AIPerfHarness::new().await;
        let (origin, manifest) =
            Origin::start_with_manifest_control(MANIFEST_ARCHIVE_ROWS, false, before, false);
        let input = format!("{}/trace.jsonl", origin.base_url);
        let config = write_untyped_remote_archive_config(&h, &input);
        let creator_cache = trusted_tempdir();
        let archive = h.artifact_path().join("manifest-presence.tar.zst");
        create_remote_archive(&config, &archive, creator_cache.path());
        *manifest.lock().unwrap() = after;
        let profile_cache = trusted_tempdir();
        let refused = run_remote_profile(
            &h,
            &archive_profile_args(&config, Some(&archive)),
            120,
            &h.artifact_path().join("manifest-presence-refused"),
            &borrowed_env(&remote_cache_env(profile_cache.path(), false)),
        );
        assert!(
            !refused.success(),
            "manifest appearance/removal was treated as a wildcard"
        );
        let diagnostic = format!("{}\n{}", refused.stdout, refused.stderr);
        assert!(
            diagnostic.contains("publisher manifest") && diagnostic.contains("differs"),
            "{diagnostic}"
        );
        assert!(
            refused
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .is_none()
        );
    }
}

fn direct_archive_request(
    config: &Path,
    artifacts: &Path,
) -> aiperf_core::protocol::runner_v2::RunRequestV2 {
    // Use the creator's exact analysis path. Runtime workers and other hashed
    // preparation settings must not be altered just to simplify this fixture.
    let mut request = aiperf_workloads::resolve::config::analysis::analyze_config_v2_path(config)
        .expect("materialize direct archive fixture without a profile parent")
        .request;
    request.run.artifact_dir = artifacts.to_path_buf();
    request
}

/// No profile parent supplies trustworthy evidence here. Old, matching wire
/// pins and a forged H0 marker must not replace the child's H1 observation.
#[tokio::test]
async fn direct_archive_execution_independently_acquires_and_refuses_forged_manifest_evidence() {
    let h = AIPerfHarness::new().await;
    let (origin, manifest) = Origin::start_with_manifest_control(
        MANIFEST_ARCHIVE_ROWS,
        false,
        Some("mooncake_trace"),
        false,
    );
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_untyped_remote_archive_config(&h, &input);
    let creator_cache = trusted_tempdir();
    let archive = h.artifact_path().join("direct-evidence.tar.zst");
    create_remote_archive(&config, &archive, creator_cache.path());
    let h0 = sha256_hex(
        serde_json::to_string(&serde_json::json!({
            "aiperf_manifest_version": 1, "format": "mooncake_trace",
        }))
        .unwrap()
        .as_bytes(),
    );
    let mut request = direct_archive_request(&config, &h.artifact_path().join("direct-matching"));
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut request.run.cfg.datasets.as_mut().unwrap()[0]
    else {
        unreachable!()
    };
    file.resolved_version = Some("etag:\"v1\"".to_owned());
    file.resolved_sha256 = Some(sha256_hex(MANIFEST_ARCHIVE_ROWS.as_bytes()));
    request
        .run
        .cfg
        .input_config_fields
        .get_or_insert_with(Default::default)
        .extend([
            "inferred.datasets.0.remote_format".to_owned(),
            format!("archive.manifest_sha256.{h0}"),
        ]);
    // The withdrawn wire field must be rejected by the closed public DTO, not
    // interpreted as trusted evidence. The executable negative below instead
    // sends legal, caller-controlled metadata so it reaches real acquisition.
    let mut forged = serde_json::to_value(&request).unwrap();
    forged["run"]["cfg"]["datasets"][0]["archive_manifest_pin"] =
        serde_json::json!({"state": "sha256", "digest": h0});
    assert!(
        aiperf_core::protocol::runner_v2::decode_run_request_v2(
            &serde_json::to_vec(&forged).unwrap(),
        )
        .is_err()
    );

    let direct_cache = trusted_tempdir();
    let before = origin.request_count();
    let matching = common::run_execute_v2_request(
        &request,
        Some(&archive),
        &borrowed_env(&remote_cache_env(direct_cache.path(), false)),
        &[],
        120,
    );
    assert!(matching.success(), "{}", matching.output());
    assert_eq!(matching.artifacts.request_count(), 2.0);
    assert!(
        origin.request_count() > before,
        "the child itself must acquire H0"
    );
    request.run.artifact_dir = h.artifact_path().join("direct-matching-offline");
    let before_offline = origin.request_count();
    let offline = common::run_execute_v2_request(
        &request,
        Some(&archive),
        &borrowed_env(&remote_cache_env(direct_cache.path(), true)),
        &[],
        120,
    );
    assert!(offline.success(), "{}", offline.output());
    assert_eq!(offline.artifacts.request_count(), 2.0);
    assert_eq!(
        origin.request_count(),
        before_offline,
        "offline consumer verification uses only verified cache state"
    );

    *manifest.lock().unwrap() = Some("single_turn");
    for with_caller_pins in [true, false] {
        request.run.artifact_dir = h
            .artifact_path()
            .join(format!("direct-forged-{with_caller_pins}"));
        if !with_caller_pins {
            let aiperf_core::config::model::dataset::Dataset::File(file) =
                &mut request.run.cfg.datasets.as_mut().unwrap()[0]
            else {
                unreachable!()
            };
            file.resolved_version = None;
            file.resolved_sha256 = None;
        }
        let cache = trusted_tempdir();
        let before = origin.request_count();
        let refused = common::run_execute_v2_request(
            &request,
            Some(&archive),
            &borrowed_env(&remote_cache_env(cache.path(), false)),
            &[],
            120,
        );
        assert!(
            !refused.success(),
            "forged H0 claims reused an H0 archive while the origin served H1"
        );
        let diagnostic = refused.output();
        assert!(
            diagnostic.contains("publisher manifest")
                && diagnostic.contains("independent source acquisition"),
            "{diagnostic}"
        );
        assert!(
            origin.request_count() > before,
            "a wire assertion cannot skip child acquisition"
        );
        assert!(
            refused
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .is_none()
        );
        assert!(refused.artifacts.find_file("**/aiperf-v2.json").is_none());
    }
}

#[tokio::test]
async fn direct_archive_pin_rejects_new_version_before_downloading_its_body() {
    let h = AIPerfHarness::new().await;
    let origin = changing_origin(
        MANIFEST_ARCHIVE_ROWS,
        "{\"input_length\":96,\"output_length\":1}\n",
    );
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_untyped_remote_archive_config(&h, &input);
    let creator_cache = trusted_tempdir();
    let archive = h.artifact_path().join("direct-version.tar.zst");
    create_remote_archive(&config, &archive, creator_cache.path());
    let mut request =
        direct_archive_request(&config, &h.artifact_path().join("direct-version-refused"));
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut request.run.cfg.datasets.as_mut().unwrap()[0]
    else {
        unreachable!()
    };
    file.resolved_version = Some("etag:\"v1\"".to_owned());
    file.resolved_sha256 = Some(sha256_hex(MANIFEST_ARCHIVE_ROWS.as_bytes()));
    let before = origin.request_count();
    let cache = trusted_tempdir();
    let refused = common::run_execute_v2_request(
        &request,
        Some(&archive),
        &borrowed_env(&remote_cache_env(cache.path(), false)),
        &[],
        120,
    );
    assert!(
        !refused.success(),
        "changed source version bypassed restrictive wire pins"
    );
    assert_changed_version_failure(&refused);
    let requests = origin.requests.lock().unwrap();
    let acquired = &requests[before..];
    assert!(
        acquired
            .iter()
            .any(|request| request.starts_with("HEAD /trace.jsonl "))
    );
    assert!(
        !acquired
            .iter()
            .any(|request| request.starts_with("GET /trace.jsonl ")),
        "a known version mismatch must not download the replacement corpus"
    );
}

#[tokio::test]
async fn unpinned_direct_archive_execution_compares_actual_version_and_content() {
    for change_version in [true, false] {
        let h = AIPerfHarness::new().await;
        let origin = changing_origin_with_version_policy(
            MANIFEST_ARCHIVE_ROWS,
            "{\"input_length\":96,\"output_length\":1}\n",
            change_version,
        );
        let input = format!("{}/trace.jsonl", origin.base_url);
        let config = write_untyped_remote_archive_config(&h, &input);
        let creator_cache = trusted_tempdir();
        let archive = h.artifact_path().join("direct-unpinned.tar.zst");
        create_remote_archive(&config, &archive, creator_cache.path());
        let request =
            direct_archive_request(&config, &h.artifact_path().join("direct-unpinned-refused"));
        let cache = trusted_tempdir();
        let before = origin.request_count();
        let refused = common::run_execute_v2_request(
            &request,
            Some(&archive),
            &borrowed_env(&remote_cache_env(cache.path(), false)),
            &[],
            120,
        );
        assert!(
            !refused.success(),
            "absent caller pins cannot authorize a changed acquired source"
        );
        let expected = if change_version {
            "remote source version differs"
        } else {
            "remote content inventory differs"
        };
        assert!(
            refused.output().contains(expected)
                && refused.output().contains("independent source acquisition"),
            "{}",
            refused.output()
        );
        assert!(
            origin.requests.lock().unwrap()[before..]
                .iter()
                .any(|request| request.starts_with("GET /trace.jsonl ")),
            "the child must compare actual acquired content, not caller assertions"
        );
        assert!(refused.artifacts.find_file("**/aiperf-v2.json").is_none());
    }
}

#[tokio::test]
async fn direct_archive_execution_refuses_distributed_promotion_before_source_access() {
    let h = AIPerfHarness::new().await;
    let origin = Origin::start_with_manifest(MANIFEST_ARCHIVE_ROWS, false, None, false);
    let config = write_remote_archive_config(
        &h,
        "distributed-archive.yaml",
        &format!("{}/trace.jsonl", origin.base_url),
        false,
    );
    let mut request = direct_archive_request(
        &config,
        &h.artifact_path().join("distributed-archive-refused"),
    );
    request.run.cfg.runtime.as_mut().unwrap().worker_groups = 2;
    let cache = trusted_tempdir();
    let absent = h.artifact_path().join("archive-must-not-be-opened.tar.zst");
    let refused = common::run_execute_v2_request(
        &request,
        Some(&absent),
        &borrowed_env(&remote_cache_env(cache.path(), false)),
        &[],
        120,
    );
    assert!(!refused.success());
    assert!(
        refused
            .output()
            .contains("prepared-input archive execution is single-process only"),
        "{}",
        refused.output()
    );
    assert_eq!(origin.request_count(), 0);
}

/// Pin checks remain an independent backstop after archive configuration
/// identity agrees: a new valid origin generation cannot reuse older bytes.
#[tokio::test]
async fn remote_explicit_format_archive_still_refuses_a_changed_origin_pin() {
    let h = AIPerfHarness::new().await;
    let origin = changing_origin(
        MANIFEST_ARCHIVE_ROWS,
        "{\"input_length\":96,\"output_length\":1}\n",
    );
    let input = format!("{}/trace.jsonl", origin.base_url);
    let config = write_remote_archive_config(&h, "pinned-archive.yaml", &input, false);
    let cache = trusted_tempdir();
    let archive = h.artifact_path().join("pinned-format.tar.zst");
    create_remote_archive(&config, &archive, cache.path());
    let refused = run_remote_profile(
        &h,
        &archive_profile_args(&config, Some(&archive)),
        120,
        &h.artifact_path().join("changed-pin-refused"),
        &borrowed_env(&remote_cache_env(cache.path(), false)),
    );
    assert!(
        !refused.success(),
        "changed origin content reused an old archive"
    );
    let diagnostic = format!("{}\n{}", refused.stdout, refused.stderr);
    assert!(
        diagnostic.contains("prepared-input archive holds remote source version"),
        "{diagnostic}"
    );
    assert!(
        diagnostic.contains("v1") && diagnostic.contains("v2"),
        "{diagnostic}"
    );
    assert!(
        refused
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none()
    );
}

#[tokio::test]
async fn remote_scheduled_archive_restores_offline_with_identical_provenance() {
    assert_remote_archive_round_trip(
        false,
        concat!(
            "{\"timestamp\":0,\"input_length\":64,\"output_length\":1}\n",
            "{\"timestamp\":50,\"input_length\":64,\"output_length\":1}\n"
        ),
    )
    .await;
}

#[tokio::test]
async fn remote_graph_archive_restores_offline_with_identical_provenance() {
    assert_remote_archive_round_trip(
        true,
        concat!(
            "{\"id\":\"remote-weka\",\"models\":[\"gpt-4\"],\"block_size\":64,",
            "\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,",
            "\"requests\":[{\"t\":0.0,\"type\":\"n\",\"model\":\"gpt-4\",\"in\":64,",
            "\"out\":4,\"hash_ids\":[1],\"input_types\":[\"text\"],",
            "\"output_types\":[\"text\"],\"stop\":\"end_turn\",\"api_time\":0.01,",
            "\"think_time\":0.0}]}\n"
        ),
    )
    .await;
}
