// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract controls for the results-server analytics merge against the runs
//! index, measured against the current Python operator
//! (`operator/results_db.py` and `routers/results_analytics.py` at
//! da03753e8204471d88478e760821ea9bc168e235).
//!
//! Each control runs the real `aiperf --kube-results-server` role over a
//! fixture results root and a hand-built runs index, and reads only the HTTP
//! answer, so it exercises the current surface and fails on behaviour:
//!
//! * an indexed row whose epoch is not the job's `latest.txt` epoch is
//!   stale and must not be served as current (`_index_run_current`);
//! * a requested metric that is not one of the six indexed ones must either be
//!   projected from the on-disk summary (`_compare_from_disk`) or refused, never
//!   accepted and silently dropped;
//! * an index row carrying an unredacted endpoint must be re-redacted at
//!   read time (`_redact_endpoint`);
//! * non-finite statistics stay missing and numbers ignore the locale.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const READY_MARKER: &str = ".aiperf_results_ready.json";

struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_get(port: u16, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect results server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
    )
    .expect("write request");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").expect("header/body split");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("numeric status");
    (status, body.to_owned())
}

impl Server {
    fn spawn(results: &Path, env: &[(&str, &str)]) -> Self {
        let port = TcpListener::bind(("127.0.0.1", 0))
            .expect("bind probe listener")
            .local_addr()
            .expect("probe address")
            .port();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .arg("--kube-results-server")
            .env("AIPERF_PRIVATE_ROLE_PORT", port.to_string())
            .env("AIPERF_RESULTS_DIR", results)
            .env_remove("AIPERF_DASHBOARD_PORT")
            .env_remove("AIPERF_DASHBOARD_PROXY_ENABLED")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        command.envs(env.iter().copied());
        let child = command.spawn().expect("spawn results server");
        let server = Self { child, port };
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                let (status, body) = http_get(port, "/healthz");
                if status == 200 && body == r#"{"status":"ok"}"# {
                    return server;
                }
            }
            assert!(Instant::now() < deadline, "results server did not bind");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn json(&self, path: &str) -> (u16, Value) {
        let (status, body) = http_get(self.port, path);
        let value = serde_json::from_str(&body).unwrap_or(Value::String(body));
        (status, value)
    }
}

/// `<root>/<ns>/<job>/<epoch>/` with the durable ready marker and a summary.
fn ready_run(root: &Path, job: &str, epoch: &str, summary: &Value) {
    let run = root.join("bench-ns").join(job).join(epoch);
    fs::create_dir_all(&run).expect("create run directory");
    fs::write(run.join(READY_MARKER), "{}").expect("write ready marker");
    fs::write(run.join("profile_export_aiperf.json"), summary.to_string()).expect("write summary");
    fs::write(root.join("bench-ns").join(job).join("latest.txt"), epoch)
        .expect("write latest pointer");
}

/// A complete runs index with the full row schema.
fn index(root: &Path) -> rusqlite::Connection {
    let conn = rusqlite::Connection::open(root.join(".aiperf_index.sqlite")).expect("open index");
    conn.execute_batch(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
         INSERT INTO meta VALUES ('schema_version', '1');
         CREATE TABLE runs (
           namespace TEXT NOT NULL, job_id TEXT NOT NULL, epoch TEXT NOT NULL,
           phase TEXT NOT NULL, is_latest INTEGER NOT NULL DEFAULT 0,
           start_time TEXT, end_time TEXT, created_unix INTEGER NOT NULL,
           mtime_epoch INTEGER, error TEXT, model TEXT, endpoint TEXT,
           gpu_count INTEGER NOT NULL DEFAULT 0, gpu_name TEXT,
           file_count INTEGER NOT NULL DEFAULT 0, total_size_bytes INTEGER NOT NULL DEFAULT 0,
           spec_json BLOB,
           request_throughput_avg REAL, request_throughput_p50 REAL,
           request_throughput_p99 REAL, request_throughput_unit TEXT,
           request_latency_avg REAL, request_latency_p50 REAL, request_latency_p99 REAL,
           request_latency_unit TEXT,
           time_to_first_token_avg REAL, time_to_first_token_p50 REAL,
           time_to_first_token_p99 REAL, time_to_first_token_unit TEXT,
           output_token_throughput_avg REAL, output_token_throughput_p50 REAL,
           output_token_throughput_p99 REAL, output_token_throughput_unit TEXT,
           output_token_throughput_per_user_avg REAL, output_token_throughput_per_user_p50 REAL,
           output_token_throughput_per_user_p99 REAL, output_token_throughput_per_user_unit TEXT,
           inter_token_latency_avg REAL, inter_token_latency_p50 REAL,
           inter_token_latency_p99 REAL, inter_token_latency_unit TEXT,
           metrics_json BLOB,
           sweep_namespace TEXT, sweep_name TEXT, sweep_epoch TEXT, sweep_variation_idx INTEGER,
           PRIMARY KEY (namespace, job_id, epoch)
         );
         CREATE TABLE sweep_variations (namespace TEXT, sweep_name TEXT, sweep_epoch TEXT,
           variation_idx INTEGER, variation_values_json BLOB, mode TEXT, phase TEXT,
           child_namespace TEXT, child_job_id TEXT, child_epoch TEXT, is_best INTEGER,
           pareto_rank INTEGER);",
    )
    .expect("create index schema");
    fs::write(root.join(".aiperf_index_complete"), b"{}").expect("mark catalog complete");
    conn
}

/// Archive-only HTTP reads retain each route's contract, not a shared
/// events/logs success body; config remains a redacted, epoch-bound CR document.
#[test]
fn archived_job_config_and_diagnostics_keep_distinct_http_contracts() {
    let root = tempfile::tempdir().expect("results root");
    for (epoch, model) in [("1777472130", "older"), ("1777472140", "current")] {
        ready_run(root.path(), "job", epoch, &json!({}));
        fs::write(
            root.path()
                .join(format!("bench-ns/job/{epoch}/job_spec.json")),
            json!({"benchmark": {
                "endpoint": {"url": "https://user:secret@example.invalid", "apiKey": "secret"},
                "models": {"items": [{"name": model}]},
            }})
            .to_string(),
        )
        .expect("write archived CR spec");
    }
    // No ambient cluster authority: exercise the native archive-only fallback.
    let missing_config = root.path().join("no-kubeconfig");
    let server = Server::spawn(
        root.path(),
        &[
            ("KUBECONFIG", missing_config.to_str().unwrap()),
            ("KUBERNETES_SERVICE_HOST", ""),
            ("KUBERNETES_SERVICE_PORT", ""),
            ("HOME", root.path().to_str().unwrap()),
        ],
    );
    for (query, model) in [("", "current"), ("?epoch=1777472130", "older")] {
        let (status, raw) = http_get(
            server.port,
            &format!("/api/v1/jobs/bench-ns/job/config{query}"),
        );
        assert_eq!(status, 200, "{raw}");
        let body: Value = serde_json::from_str(&raw).expect("CR config HTTP JSON");
        assert_eq!(body["apiVersion"], "aiperf.nvidia.com/v1alpha1");
        assert_eq!(body["kind"], "AIPerfJob");
        assert_eq!(body["metadata"]["name"], "job");
        assert_eq!(body["metadata"]["namespace"], "bench-ns");
        assert_eq!(
            body["spec"]["benchmark"]["models"]["items"][0]["name"],
            model
        );
        assert_eq!(
            body["spec"]["benchmark"]["endpoint"]["apiKey"],
            "<redacted>"
        );
        assert_eq!(
            body["spec"]["benchmark"]["endpoint"]["url"],
            "https://<redacted>@example.invalid"
        );
        assert!(!raw.contains("secret"), "{raw}");
        assert!(body.get("events").is_none() && body.get("logs").is_none());
    }
    let (status, raw) = http_get(server.port, "/api/v1/jobs/bench-ns/job/events");
    assert_eq!(status, 200, "{raw}");
    assert_eq!(
        serde_json::from_str::<Value>(&raw).unwrap(),
        json!({"events": []})
    );
    for (query, expected) in [
        ("", 422),
        ("?pod=controller&follow=true", 422),
        ("?pod=controller&tail_lines=many", 422),
        ("?pod=Bad_Pod", 400),
        ("?pod=controller&container=Bad_Container", 400),
        ("?pod=controller&tail_lines=0", 400),
        ("?pod=controller&tail_lines=10001", 400),
        ("?pod=controller", 404),
        ("?pod=controller&container=&follow=-1&tail_lines=1", 404),
    ] {
        let (status, raw) = http_get(
            server.port,
            &format!("/api/v1/jobs/bench-ns/job/logs{query}"),
        );
        assert_eq!(status, expected, "{query}: {raw}");
        let body: Value = serde_json::from_str(&raw).expect("log error HTTP JSON");
        assert!(body["detail"].is_string(), "{raw}");
        assert!(
            body.get("events").is_none() && body.get("logs").is_none(),
            "{raw}"
        );
        if expected == 404 {
            assert_eq!(
                body["detail"],
                "Pod 'controller' is not part of job bench-ns/job"
            );
        }
    }
    assert_eq!(server.json("/api/v1/jobs/bench-ns/job/nonsense").0, 404);
}

#[test]
fn current_index_and_analytics_follow_latest_while_pinned_history_remains_readable() {
    let root = tempfile::tempdir().expect("results root");
    for (epoch, value) in [("1777472130", 1.0), ("1777472140", 99.0)] {
        ready_run(
            root.path(),
            "job",
            epoch,
            &json!({
                "start_time": "2026-01-01T00:00:00",
                "request_throughput": {"avg": value, "unit": "req/s"},
            }),
        );
    }
    {
        let conn = index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix,
               request_throughput_avg, request_throughput_unit)
             VALUES ('bench-ns', 'job', '1777472130', 'Failed', 1, 1777472130, 1.0, 'req/s')",
            [],
        )
        .unwrap();
    }
    let server = Server::spawn(root.path(), &[]);
    for route in ["leaderboard", "history"] {
        for (query, epoch, expected) in [
            ("", "1777472140", 99.0),
            ("?epoch=1777472130", "1777472130", 1.0),
        ] {
            let (status, raw) = http_get(server.port, &format!("/api/v1/analytics/{route}{query}"));
            assert_eq!(status, 200, "{raw}");
            let body: Value = serde_json::from_str(&raw).expect("analytics HTTP JSON");
            assert_eq!(body["entries"].as_array().unwrap().len(), 1, "{raw}");
            assert_eq!(body["entries"][0]["epoch"], epoch);
            assert_eq!(body["entries"][0]["value"], expected);
        }
    }
    for (query, expected) in [("", 99.0), ("&epoch=1777472130", 1.0)] {
        let (status, raw) = http_get(
            server.port,
            &format!("/api/v1/analytics/compare?jobs=job&metrics=request_throughput{query}"),
        );
        assert_eq!(status, 200, "{raw}");
        let body: Value = serde_json::from_str(&raw).expect("compare HTTP JSON");
        assert_eq!(body["entries"][0]["values"]["job"], expected);
    }
    let (status, raw) = http_get(server.port, "/api/v1/index");
    assert_eq!(status, 200, "{raw}");
    let body: Value = serde_json::from_str(&raw).expect("index HTTP JSON");
    assert_eq!(body["bench-ns/job"]["epoch"], "1777472140");
}

#[test]
fn incomplete_index_keeps_terminal_causes_summaryless_rows_and_stronger_cancellation() {
    let root = tempfile::tempdir().expect("results root");
    let summary = json!({"start_time": "2026-01-01T00:00:00"});
    marked_run(
        root.path(),
        "failed",
        "1777472150",
        &json!({"ready": true}),
        Some(&summary),
    );
    marked_run(
        root.path(),
        "summaryless",
        "1777472150",
        &json!({"ready": true}),
        None,
    );
    marked_run(
        root.path(),
        "cancelled",
        "1777472150",
        &json!({"ready": true, "terminal_phase": "Cancelled", "was_cancelled": true}),
        Some(&summary),
    );
    {
        let conn = incomplete_index(root.path());
        for job in ["failed", "summaryless", "cancelled"] {
            conn.execute(
                "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix, error)
                 VALUES ('bench-ns', ?1, '1777472150', 'Failed', 1, 1777472150,
                   'fixture failure token=incomplete-index-secret-canary')",
                [job],
            )
            .unwrap();
        }
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, raw) = http_get(server.port, "/api/v1/index");
    assert_eq!(status, 200, "{raw}");
    assert!(!raw.contains("incomplete-index-secret-canary"));
    let body: Value = serde_json::from_str(&raw).expect("incomplete index HTTP JSON");
    assert_eq!(body.as_object().unwrap().len(), 3);
    for job in ["failed", "summaryless"] {
        let row = &body[format!("bench-ns/{job}")];
        assert_eq!(row["phase"], "Failed");
        assert!(row["error"].as_str().unwrap().contains("fixture failure"));
    }
    assert_eq!(body["bench-ns/cancelled"]["phase"], "Cancelled");
    assert!(body["bench-ns/cancelled"]["error"].is_null());
}

/// The index says epoch 1777472030 is the latest run of `job`, but the job's
/// `latest.txt` already points at the newer, ready epoch 1777472040. Python
/// drops the indexed row (`_index_run_current` compares the indexed epoch with
/// `resolve_latest`) and merges the disk row, so the current run wins. A
/// check that only looked for a ready marker in the indexed epoch directory
/// would keep serving the older run while the catalog is marked complete.
#[test]
fn an_indexed_epoch_older_than_latest_txt_does_not_override_the_current_disk_run() {
    let root = tempfile::tempdir().expect("results root");
    let stale = json!({"start_time": "2026-01-01T00:00:00", "request_throughput": {"avg": 1.0}});
    let current = json!({
        "start_time": "2026-01-02T00:00:00",
        "request_throughput": {"avg": 99.0, "unit": "disk-unit"},
    });
    ready_run(root.path(), "job", "1777472030", &stale);
    ready_run(root.path(), "job", "1777472040", &current);
    {
        let conn = index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix,
               request_throughput_avg, request_throughput_unit)
             VALUES ('bench-ns', 'job', '1777472030', 'Succeeded', 1, 1777472030, 1.0, 'index-unit')",
            [],
        )
        .expect("insert stale indexed row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/analytics/leaderboard");
    assert_eq!(status, 200, "{body}");
    let entries = body["entries"].as_array().expect("entries");
    assert_eq!(entries.len(), 1, "{body}");
    assert_eq!(
        entries[0]["value"], 99.0,
        "the leaderboard served the older indexed epoch 1777472030 although \
         latest.txt points at 1777472040: {body}"
    );
    assert_eq!(entries[0]["unit"], "disk-unit", "{body}");
}

#[test]
fn custom_compare_metrics_pivot_summaries_without_widening_leaderboard_or_history() {
    for mode in ["complete", "incomplete", "absent"] {
        let root = tempfile::tempdir().expect("results root");
        let summary = json!({
            "goodput": {"avg": 5.0, "p50": "NaN", "p99": 9.0, "unit": "req/s"},
            "request_throughput": {"avg": 10.0, "unit": "req/s"},
        });
        for (job, summary) in [
            ("gp", &summary),
            ("disk-only", &summary),
            ("empty", &json!({})),
        ] {
            ready_run(root.path(), job, "1777472070", summary);
        }
        if mode != "absent" {
            let conn = if mode == "complete" {
                index(root.path())
            } else {
                incomplete_index(root.path())
            };
            for job in ["gp", "empty"] {
                conn.execute(
                    "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix)
                     VALUES ('bench-ns', ?1, '1777472070', 'Succeeded', 1, 1777472070)",
                    [job],
                )
                .unwrap();
            }
        }
        let server = Server::spawn(root.path(), &[]);
        let (status, raw) = http_get(
            server.port,
            "/api/v1/analytics/compare?jobs=gp&jobs=bench-ns/disk-only&jobs=empty&jobs=missing&metrics=goodput&metrics=unknown",
        );
        assert_eq!(status, 200, "{mode}: {raw}");
        let body: Value = serde_json::from_str(&raw).expect("raw compare JSON");
        assert_eq!(body["metrics"], json!(["goodput", "unknown"]));
        assert_eq!(
            body["entries"].as_array().unwrap().len(),
            2,
            "{mode}: {raw}"
        );
        for (entry, stat, value) in [
            (&body["entries"][0], "avg", 5.0),
            (&body["entries"][1], "p99", 9.0),
        ] {
            assert_eq!(entry["metric"], "goodput");
            assert_eq!(entry["stat"], stat);
            assert_eq!(entry["unit"], "req/s");
            assert_eq!(entry["values"]["gp"], value);
            assert_eq!(entry["values"]["bench-ns/disk-only"], value);
            assert!(entry["values"].get("empty").unwrap().is_null());
            assert!(entry["values"].get("missing").is_none());
        }
        for query in ["metrics=unknown", "metrics=goodput&jobs=empty"] {
            let (status, raw) = http_get(
                server.port,
                &format!("/api/v1/analytics/compare?jobs=empty&{query}"),
            );
            assert_eq!(status, 200, "{mode}: {raw}");
            let body: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(body["entries"], json!([]));
        }
        for route in ["leaderboard", "history"] {
            let (status, raw) = http_get(
                server.port,
                &format!("/api/v1/analytics/{route}?metric=goodput"),
            );
            assert_eq!(status, 200, "{mode}: {raw}");
            let body: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(body["entries"], json!([]));
        }
    }
}

#[test]
fn custom_compare_can_read_a_published_index_summary_without_a_disk_summary() {
    for complete in [false, true] {
        for published in [false, true] {
            let root = tempfile::tempdir().expect("results root");
            marked_run(root.path(), "stored", "1777472070", &json!({}), None);
            if !published {
                fs::remove_file(
                    root.path()
                        .join("bench-ns/stored/1777472070")
                        .join(READY_MARKER),
                )
                .unwrap();
            }
            {
                let conn = if complete {
                    index(root.path())
                } else {
                    incomplete_index(root.path())
                };
                let summary = json!({"goodput": {"avg": 7.0, "unit": "req/s"}});
                let compressed =
                    zstd::stream::encode_all(summary.to_string().as_bytes(), 0).unwrap();
                conn.execute(
                    "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix, metrics_json)
                     VALUES ('bench-ns', 'stored', '1777472070', 'Succeeded', 1, 1777472070, ?1)",
                    [compressed],
                ).unwrap();
            }
            let server = Server::spawn(root.path(), &[]);
            let (status, raw) = http_get(
                server.port,
                "/api/v1/analytics/compare?jobs=stored&metrics=goodput",
            );
            assert_eq!(
                status, 200,
                "complete={complete}, published={published}: {raw}"
            );
            let body: Value = serde_json::from_str(&raw).unwrap();
            if published {
                assert_eq!(body["entries"][0]["values"]["stored"], 7.0, "{raw}");
            } else {
                assert_eq!(body["entries"], json!([]), "{raw}");
            }
        }
    }
}

/// A requested compare metric outside the six indexed ones is accepted today
/// but only those six are ever projected, so a valid custom metric present in
/// the run summary yields no entry at all and the caller cannot tell it from an
/// unknown one. Python scans the disk summaries for it (`_compare_from_disk`,
/// `_compare_query_supported`). The control accepts either a generic projection
/// from the summary or an explicit refusal naming the metric; it rejects the
/// silent drop.
#[test]
fn a_custom_compare_metric_is_projected_or_refused_never_silently_dropped() {
    let root = tempfile::tempdir().expect("results root");
    ready_run(
        root.path(),
        "gp",
        "1777472050",
        &json!({
            "start_time": "2026-01-01T00:00:00",
            "goodput": {"avg": 5.0, "p50": 5.0, "p99": 5.0, "unit": "req/s"},
        }),
    );
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/analytics/compare?jobs=gp&metrics=goodput");
    if status == 422 {
        assert!(
            body.to_string().contains("goodput"),
            "a refusal must name the unsupported metric: {body}"
        );
        return;
    }
    assert_eq!(status, 200, "{body}");
    let projected = body["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .any(|entry| entry["metric"] == "goodput" && entry["values"]["gp"] == 5.0);
    assert!(
        projected,
        "metrics=goodput was accepted but projected nothing from the summary's \
         goodput block: {body}"
    );
}

/// An index row written without writer-side redaction can carry a
/// credentialed endpoint. Python re-redacts at read time (`_redact_endpoint`),
/// so such a row cannot leak through compare's `meta`, and neither may the
/// native server's stored text.
#[test]
fn an_unredacted_indexed_endpoint_is_re_redacted_on_read() {
    let root = tempfile::tempdir().expect("results root");
    ready_run(
        root.path(),
        "sec",
        "1777472060",
        &json!({"start_time": "2026-01-01T00:00:00"}),
    );
    {
        let conn = index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix, model,
               endpoint, request_throughput_avg)
             VALUES ('bench-ns', 'sec', '1777472060', 'Succeeded', 1, 1777472060, 'm',
               'https://user:stored-userinfo-canary@api.example/v1?api_key=stored-query-canary',
               3.0)",
            [],
        )
        .expect("insert unredacted indexed row");
    }
    let server = Server::spawn(root.path(), &[]);
    for path in [
        "/api/v1/analytics/leaderboard",
        "/api/v1/analytics/history",
        "/api/v1/analytics/compare?jobs=sec",
    ] {
        let (status, body) = server.json(path);
        assert_eq!(status, 200, "{path}: {body}");
        let text = body.to_string();
        assert!(
            !text.contains("stored-userinfo-canary") && !text.contains("stored-query-canary"),
            "{path} leaked a credential from an unredacted indexed endpoint: {text}"
        );
    }
}

/// Read-time redaction covers every indexed projection, including a URL that
/// a parser would reject, without changing an ordinary endpoint's bytes or
/// dropping the row. All credential strings are synthetic fixtures.
#[test]
fn index_endpoint_read_redaction_preserves_raw_http_rows_and_public_bytes() {
    let root = tempfile::tempdir().expect("results root");
    let cases = [
        (
            "credentialed",
            "https://user:read-userinfo-canary@api.example/v1?api_key=read-query-canary&model=m",
            "https://<redacted>@api.example/v1?api_key=<redacted>&model=m",
        ),
        (
            "invalid-port",
            "https://user:invalid-userinfo-canary@api.example:99999/v1?api_key=invalid-query-canary&model=m",
            "https://<redacted>@api.example:99999/v1?api_key=<redacted>&model=m",
        ),
        (
            "ordinary",
            "https://api.example:8443/v1?model=m%2Fv1&note=public#response",
            "https://api.example:8443/v1?model=m%2Fv1&note=public#response",
        ),
    ];
    for (job, _, _) in &cases {
        ready_run(
            root.path(),
            job,
            "1777472061",
            &json!({"start_time": "2026-01-01T00:00:00"}),
        );
    }
    {
        let conn = index(root.path());
        for (job, endpoint, _) in &cases {
            conn.execute(
                "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix,
                   model, endpoint, request_throughput_avg)
                 VALUES ('bench-ns', ?1, '1777472061', 'Succeeded', 1, 1777472061, 'm', ?2, 3.0)",
                rusqlite::params![job, endpoint],
            )
            .expect("insert synthetic endpoint without writer-side redaction");
        }
    }
    let server = Server::spawn(root.path(), &[]);
    for path in [
        "/api/v1/analytics/leaderboard",
        "/api/v1/analytics/history",
        "/api/v1/analytics/compare?jobs=credentialed&jobs=invalid-port&jobs=ordinary",
        "/api/v1/index",
    ] {
        let (status, raw) = http_get(server.port, path);
        assert_eq!(status, 200, "{path}: {raw}");
        for canary in [
            "read-userinfo-canary",
            "read-query-canary",
            "invalid-userinfo-canary",
            "invalid-query-canary",
        ] {
            assert!(
                !raw.contains(canary),
                "{path} leaked synthetic credential {canary}"
            );
        }
        let document: Value = serde_json::from_str(&raw).expect("raw HTTP JSON response");
        let rows = if path.contains("/compare?") {
            document["meta"]
                .as_object()
                .expect("compare context")
                .values()
                .collect::<Vec<_>>()
        } else if path == "/api/v1/index" {
            document.as_object().expect("index map").values().collect()
        } else {
            document["entries"]
                .as_array()
                .expect("analytics entries")
                .iter()
                .collect()
        };
        assert_eq!(
            rows.len(),
            cases.len(),
            "{path}: redaction must not drop rows"
        );
        for (_, _, expected) in &cases {
            assert!(
                rows.iter()
                    .any(|row| row["endpoint"].as_str() == Some(*expected)),
                "{path}: endpoint projection did not preserve the expected public bytes"
            );
        }
    }
    for (job, _, _) in &cases {
        let (status, raw) = http_get(server.port, &format!("/admin/index/run/bench-ns/{job}"));
        assert_eq!(status, 200);
        let document: Value = serde_json::from_str(&raw).expect("admin raw HTTP JSON response");
        assert_eq!(document["namespace"], "bench-ns");
        assert_eq!(document["job_id"], *job);
        // The diagnostic route projects identity and metric columns only; it
        // does not have an endpoint field to redact or invent.
        assert!(document.get("endpoint").is_none(), "{raw}");
        for canary in [
            "read-userinfo-canary",
            "read-query-canary",
            "invalid-userinfo-canary",
            "invalid-query-canary",
        ] {
            assert!(!raw.contains(canary), "admin route leaked {canary}");
        }
    }
}

/// Guard: the Rust analytics reader treats a non-finite statistic as missing
/// and formats numbers locale-independently. Python lets non-finite values
/// through some paths and formats with the ambient locale; neither defect is to
/// be ported.
#[test]
fn non_finite_statistics_stay_missing_and_numbers_ignore_the_locale() {
    let root = tempfile::tempdir().expect("results root");
    ready_run(
        root.path(),
        "num",
        "1777472070",
        &json!({
            "start_time": "2026-01-01T00:00:00",
            "request_throughput": {"avg": "NaN", "p50": 12.5, "p99": "Infinity", "unit": "req/s"},
        }),
    );
    let server = Server::spawn(
        root.path(),
        &[("LC_ALL", "de_DE.UTF-8"), ("LANG", "de_DE.UTF-8")],
    );
    let (status, body) = http_get(server.port, "/api/v1/analytics/leaderboard?stat=p50");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("12.5"), "a finite value must use '.': {body}");
    assert!(
        !body.contains("12,5"),
        "numbers must ignore the locale: {body}"
    );
    let (status, body) = http_get(server.port, "/api/v1/analytics/leaderboard?stat=avg");
    assert_eq!(status, 200, "{body}");
    assert!(
        !body.contains("NaN") && !body.contains("Infinity"),
        "a non-finite statistic must stay missing, not be emitted: {body}"
    );
}

/// `<root>/bench-ns/<job>/<epoch>/` with a caller-authored ready marker and an
/// optional summary, plus the job's `latest.txt`.
fn marked_run(root: &Path, job: &str, epoch: &str, marker: &Value, summary: Option<&Value>) {
    let run = root.join("bench-ns").join(job).join(epoch);
    fs::create_dir_all(&run).expect("create run directory");
    fs::write(run.join(READY_MARKER), marker.to_string()).expect("write ready marker");
    if let Some(summary) = summary {
        fs::write(run.join("profile_export_aiperf.json"), summary.to_string())
            .expect("write summary");
    }
    fs::write(root.join("bench-ns").join(job).join("latest.txt"), epoch)
        .expect("write latest pointer");
}

/// A built index whose catalog is NOT marked complete.
fn incomplete_index(root: &Path) -> rusqlite::Connection {
    let conn = index(root);
    fs::remove_file(root.join(".aiperf_index_complete")).expect("drop completeness marker");
    conn
}

/// With an incomplete catalog the disk scan hardcodes `Succeeded`/no error for
/// every row and wins the merge, so a run the operator recorded as `Failed`
/// (with its error) is reported as a clean success. Python keeps the indexed
/// terminal phase and error when a disk row replaces an indexed one
/// (`_TERMINAL_PHASES` in `ResultsDB.index_entries`).
#[test]
fn an_incomplete_catalog_keeps_the_indexed_terminal_phase_and_error() {
    let root = tempfile::tempdir().expect("results root");
    marked_run(
        root.path(),
        "failed-job",
        "1777472080",
        &json!({"ready": true}),
        Some(&json!({"start_time": "2026-01-01T00:00:00"})),
    );
    {
        let conn = incomplete_index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix, error)
             VALUES ('bench-ns', 'failed-job', '1777472080', 'Failed', 1, 1777472080,
               'synthetic failure')",
            [],
        )
        .expect("insert failed row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/index");
    assert_eq!(status, 200, "{body}");
    let entry = &body["bench-ns/failed-job"];
    assert_eq!(
        entry["phase"], "Failed",
        "a disk-derived row replaced the indexed Failed phase with Succeeded: {body}"
    );
    assert_eq!(entry["error"], "synthetic failure", "{body}");
}

/// An incomplete catalog must degrade to a slower read, never hide a run: an
/// indexed run whose summary file is not (yet) on disk disappears entirely when
/// the whole answer degrades to the disk scan, while Python merges the index
/// rows with the disk rows.
#[test]
fn an_incomplete_catalog_does_not_hide_an_indexed_run_without_a_disk_summary() {
    let root = tempfile::tempdir().expect("results root");
    marked_run(
        root.path(),
        "indexed-only",
        "1777472081",
        &json!({"ready": true}),
        None,
    );
    {
        let conn = incomplete_index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix)
             VALUES ('bench-ns', 'indexed-only', '1777472081', 'Succeeded', 1, 1777472081)",
            [],
        )
        .expect("insert indexed row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/index");
    assert_eq!(status, 200, "{body}");
    assert!(
        body.get("bench-ns/indexed-only").is_some(),
        "the indexed run vanished from /api/v1/index while the catalog was incomplete: {body}"
    );
}

/// With the whole database lost the disk scan is the only source. The durable
/// ready marker records a terminal verdict (`terminal_phase`,
/// `terminal_error`, `was_cancelled`); fabricating `Succeeded` over it reports
/// a failed or cancelled run as a success. The index writer's own bootstrap
/// already honours these fields. The error text is redacted before serving.
#[test]
fn losing_the_database_preserves_the_ready_marker_terminal_verdict() {
    let root = tempfile::tempdir().expect("results root");
    let summary = json!({"start_time": "2026-01-01T00:00:00"});
    marked_run(
        root.path(),
        "failed-job",
        "1777472082",
        &json!({
            "ready": true,
            "terminal_phase": "Failed",
            "terminal_error": "synthetic failure token=disk-error-canary",
        }),
        Some(&summary),
    );
    marked_run(
        root.path(),
        "cancelled-job",
        "1777472083",
        &json!({"ready": true, "was_cancelled": true, "terminal_phase": "Cancelled"}),
        Some(&summary),
    );
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/index");
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["bench-ns/failed-job"]["phase"], "Failed",
        "a failed run was reported as Succeeded after the index was lost: {body}"
    );
    let error = body["bench-ns/failed-job"]["error"]
        .as_str()
        .unwrap_or_default();
    assert!(error.contains("synthetic failure"), "{body}");
    assert_eq!(
        body["bench-ns/cancelled-job"]["phase"], "Cancelled",
        "{body}"
    );
    assert!(
        !body.to_string().contains("disk-error-canary"),
        "the recorded error must be redacted before it is served: {body}"
    );
}

/// The index route must apply the same currency check as the analytics routes
/// (`_filter_current_index_rows`): an indexed latest epoch that `latest.txt` no
/// longer names is stale and must not be served after the pointer moved
/// externally.
#[test]
fn the_index_route_does_not_serve_an_epoch_latest_txt_has_moved_past() {
    let root = tempfile::tempdir().expect("results root");
    let marker = json!({"ready": true});
    let summary = json!({"start_time": "2026-01-01T00:00:00"});
    marked_run(root.path(), "job", "1777472090", &marker, Some(&summary));
    marked_run(root.path(), "job", "1777472091", &marker, Some(&summary));
    {
        let conn = index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix)
             VALUES ('bench-ns', 'job', '1777472090', 'Succeeded', 1, 1777472090)",
            [],
        )
        .expect("insert stale latest row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/index");
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["bench-ns/job"]["epoch"], "1777472091",
        "latest.txt names 1777472091 but the stale indexed epoch was served: {body}"
    );
}

#[test]
fn index_stats_are_read_only_diagnostics_without_a_catalog_completeness_claim() {
    for case in ["incomplete", "missing", "corrupt", "unsupported-schema"] {
        let root = tempfile::tempdir().unwrap();
        let database = root.path().join(".aiperf_index.sqlite");
        if case == "corrupt" {
            fs::write(&database, b"corrupt-index-synthetic-canary").unwrap();
        } else if case != "missing" {
            let conn = incomplete_index(root.path());
            conn.execute(
                "INSERT INTO runs (namespace, job_id, epoch, phase, created_unix)
                VALUES ('bench-ns', 'job', '1777472093', 'Failed', 1777472093)",
                [],
            )
            .unwrap();
            if case == "unsupported-schema" {
                conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'", [])
                    .unwrap();
            }
        }
        let before = fs::read(&database).ok();
        let server = Server::spawn(root.path(), &[]);
        let (status, raw) = http_get(server.port, "/admin/index/stats");
        assert!(!raw.contains("corrupt-index-synthetic-canary"));
        assert_eq!(
            status,
            if case == "incomplete" { 200 } else { 503 },
            "{case}: {raw}"
        );
        let body: Value = serde_json::from_str(&raw).expect("stats HTTP JSON");
        if case == "incomplete" {
            assert_eq!(body["runs_count"], 1);
            assert_eq!(body["sweep_variations_count"], 0);
            assert_eq!(body["schema_version"], 1);
            assert!(body["last_bootstrap_unix"].is_null());
            assert_eq!(body["db_bytes"], before.as_ref().unwrap().len() as u64);
        }
        assert_eq!(
            fs::read(&database).ok(),
            before,
            "{case}: diagnostics must not create or repair the database"
        );
        assert!(!root.path().join(".aiperf_index_complete").exists());
        for suffix in ["-journal", "-wal", "-shm"] {
            assert!(
                !root
                    .path()
                    .join(format!(".aiperf_index.sqlite{suffix}"))
                    .exists()
            );
        }
    }
}

/// Contract classification of the completeness gate. The index admin stats are
/// plain counts over an openable database; Python returns them whether or not
/// the catalog is marked complete (completeness only governs whether an
/// index-only answer may skip the disk merge). The native strict gate answers
/// 503 for an incomplete catalog, withholding diagnostics exactly when an
/// operator needs them to see that a bootstrap is unfinished.
#[test]
fn index_stats_are_served_for_an_openable_index_with_an_incomplete_catalog() {
    let root = tempfile::tempdir().expect("results root");
    {
        let conn = incomplete_index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix)
             VALUES ('bench-ns', 'job', '1777472092', 'Succeeded', 1, 1777472092)",
            [],
        )
        .expect("insert row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/admin/index/stats");
    assert_eq!(
        status, 200,
        "stats of an openable index were refused for an incomplete catalog: {body}"
    );
    assert_eq!(body["runs_count"], 1, "{body}");
}

/// A summary blob that is neither JSON nor valid zstd must degrade to the disk
/// summary, as Python does on a `JSONDecodeError`/`ZstdError`
/// (`ResultsDB.summary`): the index is a cache, so a corrupt entry is a miss,
/// not a failed request and not a served error.
#[test]
fn a_corrupt_indexed_summary_blob_falls_through_to_the_disk_summary() {
    let root = tempfile::tempdir().expect("results root");
    ready_run(
        root.path(),
        "corrupt",
        "1777472120",
        &json!({"source": "disk"}),
    );
    {
        let conn = index(root.path());
        conn.execute(
            "INSERT INTO runs (namespace, job_id, epoch, phase, is_latest, created_unix,
               metrics_json)
             VALUES ('bench-ns', 'corrupt', '1777472120', 'Succeeded', 1, 1777472120, ?1)",
            rusqlite::params![b"\x28\xb5\x2f\xfd not a valid frame".to_vec()],
        )
        .expect("insert corrupt blob row");
    }
    let server = Server::spawn(root.path(), &[]);
    let (status, body) = server.json("/api/v1/analytics/summary/bench-ns/corrupt");
    assert_eq!(
        status, 200,
        "a corrupt cache entry failed the request: {body}"
    );
    assert_eq!(body["source"], "disk", "{body}");
}
