// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native local W&B protocol, streaming, integrity and redaction proofs.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use base64::Engine;
use md5::{Digest as _, Md5};
use serde::de::{MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use super::pattern_fixture::{md5_b64_to_hex, pattern, pattern_md5_hex};
use super::report_fixture::fixture;
use aiperf_core::model::metrics::NativeReport;
use aiperf_core::model::report::export_config::{ConsoleMetricMeta, ExportConfig};
use aiperf_core::model::report::report_output::{
    MetricEntry, MetricSeries, ReportDistributionStats, ReportStats, ReportValue,
};
use aiperf_results::export::wandb::online_probe::{
    OnlineClientProbe as OnlineClient, OnlineSettingsProbe as OnlineSettings,
    RunIdentityProbe as RunIdentity, UploadFileProbe as UploadFile, collect_files, config_yaml_key,
    export_with_settings, multipart_threshold, part_size, upload_headers,
};
use anyhow::Result;

fn settings(base: String) -> OnlineSettings {
    OnlineSettings {
        base,
        key: "dummy-key".to_string(),
        multipart: None,
    }
}

/// Extend the established fixture with ordered finite cells and mislabeled
/// non-finite payloads for the online scalar wire regression.
fn fixture_with_multi_cell_metrics() -> (NativeReport, ExportConfig) {
    let (mut report, mut cfg) = fixture();
    cfg.console_txt.metrics.insert(
        "request_latency".into(),
        ConsoleMetricMeta {
            header: "Latency".into(),
            group: "default".into(),
            display_order: Some(1),
            internal: false,
            experimental: false,
            error_only: false,
            cache_hint: false,
            http_trace: false,
        },
    );
    report.metrics.insert(
        "request_latency".into(),
        MetricEntry {
            metric_type: "distribution",
            unit: "ms".into(),
            group: "default",
            higher_is_better: false,
            series: vec![MetricSeries {
                labels: None,
                endpoint_url: None,
                stats: ReportStats::Distribution(ReportDistributionStats {
                    count: Some(10),
                    avg: Some(ReportValue::Finite(1.234)),
                    min: Some(ReportValue::Finite(f64::NAN)),
                    max: Some(ReportValue::Finite(f64::INFINITY)),
                    std: Some(ReportValue::Finite(f64::NEG_INFINITY)),
                    sum: None,
                    percentiles: BTreeMap::from([
                        ("p99".into(), ReportValue::Finite(9.875)),
                        ("p90".into(), ReportValue::NonFinite(f64::NAN)),
                        ("p50".into(), ReportValue::Finite(5.25)),
                    ]),
                }),
                timeslices: Vec::new(),
            }],
        },
    );
    (report, cfg)
}

/// Non-fidelity YAML view: preserve types and decoded strings/string keys, but
/// replace every numeric scalar (including i128/u128) with zero. Numeric identity
/// is checked separately against received raw JSON/YAML, never this view.
#[cfg(unix)]
struct StructuralYaml(serde_yaml::Value);

#[cfg(unix)]
impl StructuralYaml {
    fn number() -> Self {
        Self(serde_yaml::Value::Number(0_u64.into()))
    }
}

#[cfg(unix)]
impl<'de> Deserialize<'de> for StructuralYaml {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(StructuralYamlVisitor)
    }
}

#[cfg(unix)]
struct StructuralYamlVisitor;

#[cfg(unix)]
impl<'de> Visitor<'de> for StructuralYamlVisitor {
    type Value = StructuralYaml;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a complete YAML structure with non-fidelity numeric placeholders")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(StructuralYaml(serde_yaml::Value::Null))
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(StructuralYaml(serde_yaml::Value::Bool(value)))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(StructuralYaml(serde_yaml::Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(StructuralYaml(serde_yaml::Value::String(value)))
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(StructuralYaml::number())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(StructuralYaml::number())
    }

    fn visit_i128<E>(self, _: i128) -> Result<Self::Value, E> {
        Ok(StructuralYaml::number())
    }

    fn visit_u128<E>(self, _: u128) -> Result<Self::Value, E> {
        Ok(StructuralYaml::number())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(StructuralYaml::number())
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element::<StructuralYaml>()? {
            values.push(value.0);
        }
        Ok(StructuralYaml(serde_yaml::Value::Sequence(values)))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut mapping: A) -> Result<Self::Value, A::Error> {
        let mut values = serde_yaml::Mapping::new();
        while let Some((key, value)) = mapping.next_entry::<StructuralYaml, StructuralYaml>()? {
            values.insert(key.0, value.0);
        }
        Ok(StructuralYaml(serde_yaml::Value::Mapping(values)))
    }
}

fn identity() -> RunIdentity {
    RunIdentity::new(
        "team".into(),
        "sample".into(),
        "synthetic".into(),
        "bucket1".into(),
    )
}

fn streamed_history_and_summary(seen: &[(String, Value)]) -> (Value, Value) {
    let history = seen
        .iter()
        .find(|(op, value)| {
            op == "file_stream" && value["files"]["wandb-history.jsonl"].is_object()
        })
        .unwrap();
    let parse = |name: &str| {
        serde_json::from_str(history.1["files"][name]["content"][0].as_str().unwrap()).unwrap()
    };
    (parse("wandb-history.jsonl"), parse("wandb-summary.json"))
}

#[cfg(unix)]
fn write_pattern(path: &std::path::Path, len: usize) {
    let mut file = std::fs::File::create(path).unwrap();
    let mut chunk: Vec<u8> = Vec::with_capacity(1 << 20);
    for byte in pattern(len) {
        chunk.push(byte);
        if chunk.len() == chunk.capacity() {
            file.write_all(&chunk).unwrap();
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        file.write_all(&chunk).unwrap();
    }
}

fn serve(fail: Option<&'static str>) -> (String, thread::JoinHandle<Vec<(String, Value)>>) {
    serve_with_config_cancel(fail, None)
}

fn serve_with_config_cancel(
    fail: Option<&'static str>,
    cancelled: Option<Arc<AtomicBool>>,
) -> (String, thread::JoinHandle<Vec<(String, Value)>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}/");
    let capture_config = fail == Some("capture_config");
    listener.set_nonblocking(capture_config).unwrap();
    let task = thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        let mut seen = Vec::new();
        let mut artifacts = 0;
        let mut manifests = 0;
        // Issued per-part ETags keyed by PUT path, validated verbatim when the
        // client completes a multipart upload.
        let mut part_etags: std::collections::BTreeMap<String, String> =
            std::collections::BTreeMap::new();
        loop {
            if capture_config
                && cancelled
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
            {
                break;
            }
            let (mut socket, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock && capture_config => {
                    if std::time::Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(error) => panic!("accepting local W&B request: {error}"),
            };
            if capture_config {
                socket.set_nonblocking(false).unwrap();
            }
            socket
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut request = Vec::new();
            let end = loop {
                let mut byte = [0u8];
                socket.read_exact(&mut byte).unwrap();
                request.push(byte[0]);
                if request.ends_with(b"\r\n\r\n") {
                    break request.len();
                }
                assert!(request.len() < 8192);
            };
            // The lowercased copy drives matching only: header values (the
            // base64 Content-MD5) are case-sensitive and parsed from `head`.
            let head = String::from_utf8_lossy(&request[..end]).into_owned();
            let headers = head.to_ascii_lowercase();
            let content_md5 = head.lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.trim()
                    .eq_ignore_ascii_case("content-md5")
                    .then(|| value.trim().to_string())
            });
            let length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .and_then(|n| n.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if capture_config {
                assert!(length <= 64 * 1024, "config witness exceeds capture bound");
            }
            let mut body = vec![0u8; length];
            socket.read_exact(&mut body).unwrap();
            let first = headers.lines().next().unwrap_or("").to_string();
            let is_upload = first.starts_with("put ");
            let mut etag = String::new();
            if is_upload {
                assert!(
                    !headers.contains("authorization:"),
                    "API key leaked to signed upload"
                );
                if fail != Some("null_run_file") {
                    assert!(headers.contains("x-mock-wandb-upload: signed"));
                }
                // Object stores answer a PUT with the content's ETag and reject
                // a mismatched Content-MD5; hold the client to both.
                let hex = format!("{:x}", Md5::digest(&body));
                if let Some(given) = &content_md5 {
                    assert_eq!(
                        *given,
                        base64::engine::general_purpose::STANDARD.encode(Md5::digest(&body)),
                        "Content-MD5 must match the received bytes"
                    );
                }
                etag = format!("\"{hex}\"");
                let path = first
                    .strip_prefix("put ")
                    .and_then(|rest| rest.split_once(' '))
                    .map(|(path, _)| path.split('?').next().unwrap_or(""))
                    .unwrap_or("");
                if path.starts_with("/signed/part/") {
                    part_etags.insert(path.to_string(), etag.clone());
                }
                let mut received = json!({"bytes":body.len(),"md5":hex,"content_md5":content_md5});
                // Capture only the tiny TSV fixtures, not large/multipart bodies.
                if fail == Some("reverse_artifact_files")
                    && path.ends_with(".tsv")
                    && body.len() <= 1024
                {
                    received["body"] = json!(body);
                }
                if capture_config && path.starts_with("/signed/run/") {
                    received["body"] = json!(body);
                }
                seen.push((first.clone(), received));
            } else {
                assert!(headers.contains("authorization: basic"));
            }
            let mut code = 200;
            let data = if is_upload {
                json!({})
            } else if first.contains("file_stream") {
                let value: Value = serde_json::from_slice(&body).unwrap();
                let done = value["complete"] == true;
                seen.push(("file_stream".into(), value));
                if done {
                    let response = b"{}";
                    write!(
                        socket,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        response.len()
                    )
                    .unwrap();
                    socket.write_all(response).unwrap();
                    break;
                }
                json!({})
            } else {
                let request: Value = serde_json::from_slice(&body).unwrap();
                let op = request["operationName"].as_str().unwrap().to_string();
                let mut captured = request.clone();
                if capture_config && op == "UpsertBucket" {
                    captured["raw_request_body"] = json!(body);
                }
                seen.push((op.clone(), captured));
                if fail == Some(op.as_str()) {
                    code = 403;
                    json!({"errors":[{"message":"token=very-secret&signed=private"}]})
                } else {
                    let vars = &request["variables"];
                    match op.as_str() {
                        "UpsertBucket" => {
                            json!({"data":{"upsertBucket":{"bucket":{"id":"bucket1","name":vars["name"],"project":{"name":"sample","entity":{"name":"team"}}},"inserted":true}}})
                        }
                        "CreateArtifact" => {
                            artifacts += 1;
                            json!({"data":{"createArtifact":{"artifact":{"id":format!("artifact{artifacts}"),"state":"PENDING","artifactSequence":{"latestArtifact":null}}}}})
                        }
                        "CreateArtifactManifest" => {
                            manifests += 1;
                            let signed = format!("http://{addr}/signed/manifest?token=private");
                            json!({"data":{"createArtifactManifest":{"artifactManifest":{"id":format!("manifest{manifests}"),"file":{"id":format!("file{manifests}"),"uploadUrl":if vars["includeUpload"] == true {Some(signed)} else {None},"uploadHeaders":["X-Mock-Wandb-Upload: signed"]}}}}})
                        }
                        "CreateArtifactFiles" => {
                            let specs = vars["input"]["artifactFiles"].as_array().unwrap();
                            let mut edges: Vec<_> = specs.iter().enumerate().map(|(i, spec)| {
                                let name = spec["name"].as_str().unwrap();
                                let path = if fail == Some("reverse_artifact_files") {
                                    format!("file/{name}")
                                } else {
                                    "file".to_string()
                                };
                                let offered = spec["uploadPartsInput"].as_array().cloned().unwrap_or_default();
                                let multipart = if offered.is_empty() {
                                    Value::Null
                                } else {
                                    let urls: Vec<_> = offered.iter().map(|part| {
                                        let number = part["partNumber"].as_u64().unwrap();
                                        json!({"partNumber":number,
                                            "uploadUrl":format!("http://{addr}/signed/part/{name}/{number}?token=private")})
                                    }).collect();
                                    json!({"uploadID":format!("upload-{name}"),"uploadUrlParts":urls})
                                };
                                json!({"node":{
                                    "displayName":name,"artifact":{"id":format!("artifact{artifacts}")},
                                    "storagePath":format!("storage{i}"),
                                    "uploadUrl":format!("http://{addr}/signed/{path}?token=private"),
                                    "uploadHeaders":["X-Mock-Wandb-Upload: signed"],
                                    "uploadMultipartUrls":multipart
                                }})
                            }).collect();
                            if fail == Some("reverse_artifact_files") {
                                edges.reverse();
                            }
                            json!({"data":{"createArtifactFiles":{"files":{"edges":edges}}}})
                        }
                        "CompleteMultipartUploadArtifact" => {
                            assert_eq!(vars["completeMultipartAction"], "Complete");
                            let upload_id = vars["uploadID"].as_str().unwrap();
                            let name = upload_id.strip_prefix("upload-").unwrap();
                            assert!(!vars["artifactID"].as_str().unwrap().is_empty());
                            assert!(!vars["storagePath"].as_str().unwrap().is_empty());
                            let completed = vars["completedParts"].as_array().unwrap();
                            let mut numbers = Vec::new();
                            for part in completed {
                                let number = part["partNumber"].as_u64().unwrap();
                                let key = format!("/signed/part/{name}/{number}");
                                let issued = part_etags.get(&key).unwrap_or_else(|| {
                                    panic!("multipart part {key} was never uploaded")
                                });
                                assert_eq!(
                                    part["hexMD5"].as_str().unwrap(),
                                    issued,
                                    "completion must round-trip the issued ETag verbatim"
                                );
                                numbers.push(number);
                            }
                            let expected: Vec<u64> = (1..=completed.len() as u64).collect();
                            assert_eq!(numbers, expected, "parts must be 1-indexed and complete");
                            json!({"data":{"completeMultipartUploadArtifact":{"digest":"mock-multipart-digest"}}})
                        }
                        "CommitArtifact" => {
                            json!({"data":{"commitArtifact":{"artifact":{"id":vars["artifactID"],"digest":"ok"}}}})
                        }
                        "CreateRunFiles" => {
                            let mut files: Vec<_> = vars["files"].as_array().unwrap().iter().map(|name| {
                                let path = if capture_config {
                                    format!("run/{}", name.as_str().unwrap())
                                } else {
                                    "run".to_string()
                                };
                                json!({"name":name,"uploadUrl":format!("http://{addr}/signed/{path}?token=private")})
                            }).collect();
                            if fail == Some("reverse_run_files") {
                                files.reverse();
                            }
                            if fail == Some("null_run_file") {
                                files[0]["uploadUrl"] = Value::Null;
                            }
                            let headers = if fail == Some("null_run_file") {
                                Value::Null
                            } else {
                                json!(["X-Mock-Wandb-Upload: signed"])
                            };
                            let id = if fail == Some("wrong_run_id") {
                                "different-bucket"
                            } else {
                                "bucket1"
                            };
                            json!({"data":{"createRunFiles":{"runID":id,"uploadHeaders":headers,"files":files}}})
                        }
                        _ => panic!("unexpected operation {op}"),
                    }
                }
            };
            let text = data.to_string();
            let etag_header = if etag.is_empty() {
                String::new()
            } else {
                format!("ETag: {etag}\r\n")
            };
            write!(socket, "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\n{etag_header}Content-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len()).unwrap();
            if code != 200 {
                break;
            }
        }
        seen
    });
    (base, task)
}

#[cfg(unix)]
#[test]
fn default_tsv_online_upload_preserves_bytes_names_and_no_follow() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let header = b"adapter\ttask_id\tclassification\tcause\n".as_slice();
    let rows =
        b"adapter\ttask_id\tclassification\tcause\nrecorded\ttask-1\tfailed\trequest_error\n"
            .as_slice();
    for subdir in ["nested", "plots", "wandb"] {
        std::fs::create_dir(dir.path().join(subdir)).unwrap();
    }
    for (name, bytes) in [
        ("failures.tsv", rows),
        ("custom_failures.TSV", header),
        ("report.json", b"{}".as_slice()),
        ("plots/latency.html", b"<html></html>".as_slice()),
        ("nested/failures.tsv", rows),
        ("nested/report.json", b"{}".as_slice()),
        ("custom_failures.txt", header),
        ("wandb/private.tsv", b"private state".as_slice()),
        (
            ".aiperf_selected_outputs.00000000-0000-0000-0000-000000000001.tmp",
            b"private provider text".as_slice(),
        ),
        (
            "nested/.aiperf_selected_outputs.00000000-0000-0000-0000-000000000002.tmp",
            b"private indexes".as_slice(),
        ),
    ] {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    let target = outside.path().join("outside.tsv");
    std::fs::write(&target, b"outside sentinel").unwrap();
    std::os::unix::fs::symlink(&target, dir.path().join("linked.tsv")).unwrap();

    let (base, task) = serve(Some("reverse_artifact_files"));
    let (report, cfg) = fixture();
    export_with_settings(&report, dir.path(), &cfg, "sample", settings(base)).unwrap();
    let seen = task.join().unwrap();
    let files = &seen
        .iter()
        .find(|(op, v)| {
            op == "CreateArtifactFiles"
                && v["variables"]["input"]["artifactFiles"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|f| f["name"] == "failures.tsv")
        })
        .unwrap()
        .1["variables"]["input"]["artifactFiles"];
    let files = files.as_array().unwrap();
    let names: Vec<_> = files.iter().map(|f| f["name"].as_str().unwrap()).collect();
    assert_eq!(
        names,
        [
            "custom_failures.TSV",
            "failures.tsv",
            "plots/latency.html",
            "report.json"
        ]
    );
    let uploads: Vec<_> = seen
        .iter()
        .filter(|(op, _)| op.starts_with("put /signed/file/") && op.contains(".tsv?"))
        .collect();
    assert_eq!(uploads.len(), 2);
    for (name, bytes) in [("custom_failures.TSV", header), ("failures.tsv", rows)] {
        let digest = base64::engine::general_purpose::STANDARD.encode(Md5::digest(bytes));
        let spec = files.iter().find(|f| f["name"] == name).unwrap();
        assert_eq!(spec["md5"], digest);
        let path = format!(
            "put /signed/file/{}?token=private http/1.1",
            name.to_ascii_lowercase()
        );
        let received = &uploads.iter().find(|(op, _)| *op == path).unwrap().1;
        assert_eq!(received["body"], json!(bytes));
        assert_eq!(received["bytes"], bytes.len());
        assert_eq!(received["md5"], format!("{:x}", Md5::digest(bytes)));
    }
    let artifacts: Vec<_> = seen
        .iter()
        .filter(|(op, _)| op == "CreateArtifact")
        .collect();
    assert_eq!(artifacts.len(), 2);
    assert_eq!(
        artifacts[0].1["variables"]["input"]["artifactTypeName"],
        "run_table"
    );
    assert_eq!(
        artifacts[1].1["variables"]["input"]["artifactTypeName"],
        "aiperf-run"
    );
    assert_eq!(
        seen.iter().filter(|(op, _)| op == "CommitArtifact").count(),
        2
    );
    let last_upload = seen
        .iter()
        .rposition(|(op, _)| op.starts_with("put /signed/file/"))
        .unwrap();
    let last_commit = seen
        .iter()
        .rposition(|(op, _)| op == "CommitArtifact")
        .unwrap();
    assert!(last_upload < last_commit);
    assert_eq!(seen.last().unwrap().0, "file_stream");
    assert_eq!(seen.last().unwrap().1["complete"], true);
    assert_eq!(seen.last().unwrap().1["exitcode"], 0);
}

#[cfg(unix)]
#[test]
fn online_uploads_table_and_versioned_bundle_before_exit() {
    let (base, task) = serve(None);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("report.json"), b"{\"ok\":true}").unwrap();
    let (report, cfg) = fixture_with_multi_cell_metrics();
    let result = export_with_settings(&report, dir.path(), &cfg, "sample", settings(base));
    result.unwrap();
    let seen = task.join().unwrap();
    let names: Vec<_> = seen.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"UpsertBucket"));
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "CreateArtifact")
            .count(),
        2
    );
    assert_eq!(
        names
            .iter()
            .filter(|name| **name == "CommitArtifact")
            .count(),
        2
    );
    assert_eq!(names.last(), Some(&"file_stream"));
    let final_stream = &seen.last().unwrap().1;
    assert_eq!(final_stream["complete"], true);
    assert_eq!(final_stream["exitcode"], 0);
    let artifacts: Vec<_> = seen
        .iter()
        .filter(|(op, _)| op == "CreateArtifact")
        .collect();
    assert_eq!(
        artifacts[0].1["variables"]["input"]["artifactTypeName"],
        "run_table"
    );
    assert_eq!(
        artifacts[1].1["variables"]["input"]["artifactTypeName"],
        "aiperf-run"
    );
    assert!(
        artifacts[1].1["variables"]["input"]["artifactCollectionName"]
            .as_str()
            .unwrap()
            .starts_with("aiperf-")
    );
    let files = seen.iter().find(|(op, v)| {
        op == "CreateArtifactFiles"
            && v["variables"]["input"]["artifactFiles"]
                .as_array()
                .is_some_and(|a| a.iter().any(|f| f["name"] == "report.json"))
    });
    assert!(files.is_some(), "explicit report artifact not registered");
    let (line, summary) = streamed_history_and_summary(&seen);
    assert_eq!(line["summary_metrics"]["_type"], "table-file");
    assert_eq!(line["_step"], 0);
    for payload in [&line, &summary] {
        assert_eq!(
            payload["metrics/request_throughput/avg"],
            serde_json::json!(42.125),
            "the scalar retains its unrounded value"
        );
        assert_eq!(
            payload
                .as_object()
                .unwrap()
                .keys()
                .filter(|key| key.starts_with("metrics/"))
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "metrics/request_throughput/avg",
                "metrics/request_latency/avg",
                "metrics/request_latency/p99",
                "metrics/request_latency/p50",
            ],
            "visible cells retain row and table-column order; non-finite cells leave no key"
        );
        assert_eq!(payload["metrics/request_latency/avg"], json!(1.234));
        assert_eq!(payload["metrics/request_latency/p99"], json!(9.875));
        assert_eq!(payload["metrics/request_latency/p50"], json!(5.25));
        assert!(
            payload
                .as_object()
                .unwrap()
                .keys()
                .all(|key| !key.starts_with("summary_metrics/")),
            "label-keyed flat cells are not emitted"
        );
    }
    let implicit_input = &artifacts[0].1["variables"]["input"];
    assert_eq!(
        line["summary_metrics"]["artifact_path"],
        format!(
            "wandb-client-artifact://{}/summary_metrics.table.json",
            implicit_input["clientID"].as_str().unwrap()
        )
    );
    assert_eq!(
        line["summary_metrics"]["_latest_artifact_path"],
        format!(
            "wandb-client-artifact://{}:latest/summary_metrics.table.json",
            implicit_input["sequenceClientID"].as_str().unwrap()
        )
    );
    assert!(
        !dir.path().join("wandb").exists(),
        "online export must not write W&B state"
    );
}

#[cfg(unix)]
#[test]
fn online_incomplete_run_streams_table_without_metric_scalars() {
    for (incomplete_reason, was_cancelled) in [(Some("record-stall watchdog"), false), (None, true)]
    {
        let (base, task) = serve(None);
        let dir = tempfile::tempdir().unwrap();
        let (mut report, cfg) = fixture();
        report.summary.incomplete_reason = incomplete_reason.map(str::to_owned);
        report.summary.was_cancelled = was_cancelled;
        export_with_settings(&report, dir.path(), &cfg, "sample", settings(base)).unwrap();
        let seen = task.join().unwrap();
        let (line, summary) = streamed_history_and_summary(&seen);
        assert_eq!(line["summary_metrics"]["_type"], "table-file");
        assert_eq!(line["_step"], 0);
        for payload in [&line, &summary] {
            assert!(
                payload
                    .as_object()
                    .unwrap()
                    .keys()
                    .all(|key| !key.starts_with("metrics/")),
                "explicitly incomplete and cancelled-only reports both omit metric scalars"
            );
            assert!(
                payload
                    .as_object()
                    .unwrap()
                    .keys()
                    .all(|key| !key.starts_with("summary_metrics/"))
            );
        }
    }
}

#[cfg(unix)]
fn capture_online_config(source: Option<&str>, cli_command: Option<&str>) -> (String, String) {
    let cancelled = Arc::new(AtomicBool::new(false));
    let (base, task) = serve_with_config_cancel(Some("capture_config"), Some(cancelled.clone()));
    let dir = tempfile::tempdir().unwrap();
    let (report, mut cfg) = fixture();
    cfg.wandb.config_json = source.map(str::to_owned);
    cfg.wandb.cli_command = cli_command.map(str::to_owned);
    let result = export_with_settings(&report, dir.path(), &cfg, "sample", settings(base));
    if let Err(error) = result {
        eprintln!("CONFIG_EXPORT_FAILED={error:#}");
        cancelled.store(true, Ordering::Relaxed);
        let cleanup = if task.join().is_ok() {
            "joined"
        } else {
            "panicked"
        };
        panic!("complete local online export failed: {error:#}; capture server cleanup: {cleanup}");
    }
    let seen = task.join().expect("local config capture server joined");
    assert_eq!(seen.last().unwrap().0, "file_stream");
    assert_eq!(seen.last().unwrap().1["complete"], true);
    assert_eq!(seen.last().unwrap().1["exitcode"], 0);

    let upserts: Vec<_> = seen.iter().filter(|(op, _)| op == "UpsertBucket").collect();
    assert_eq!(upserts.len(), 1);
    let raw: Vec<u8> = serde_json::from_value(upserts[0].1["raw_request_body"].clone()).unwrap();
    let raw = String::from_utf8(raw).unwrap();
    let upsert: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(upsert["operationName"], "UpsertBucket");
    let config = upsert["variables"]["config"]
        .as_str()
        .expect("UpsertBucket config is a JSONString")
        .to_owned();
    assert_eq!(
        upsert["variables"]["config"],
        upserts[0].1["variables"]["config"]
    );

    let registrations: Vec<_> = seen
        .iter()
        .filter(|(op, value)| {
            op == "CreateRunFiles"
                && value["variables"]["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|name| name == "config.yaml")
        })
        .collect();
    assert_eq!(registrations.len(), 1);
    let uploads: Vec<_> = seen
        .iter()
        .filter(|(request, _)| request.starts_with("put /signed/run/config.yaml?"))
        .collect();
    assert_eq!(
        uploads.len(),
        1,
        "exactly one separately addressed config.yaml upload"
    );
    assert_eq!(
        seen.iter()
            .filter(|(request, _)| { request.starts_with("put /signed/run/wandb-summary.json?") })
            .count(),
        1,
        "summary has a different upload address"
    );
    let yaml: Vec<u8> = serde_json::from_value(uploads[0].1["body"].clone()).unwrap();
    assert_eq!(uploads[0].1["bytes"].as_u64().unwrap(), yaml.len() as u64);
    let yaml = String::from_utf8(yaml).unwrap();
    eprintln!(
        "UPSERT_RAW_REQUEST={}",
        serde_json::to_string(&raw).unwrap()
    );
    eprintln!("CONFIG_YAML={}", serde_json::to_string(&yaml).unwrap());
    eprintln!("CONFIG_CAPTURE_COMPLETE upsert=1 yaml=1 summary=1 exitcode=0");
    (config, yaml)
}

#[cfg(unix)]
const WIDE_CONFIG_SOURCE: &str = r#"{"datasets":[{"id":"AA","hash_ids":[18446744073709551616]},{"id":"AB","hash_ids":[18446744073709551617]}],"signed_values":{"boundary":-9223372036854775808,"wide":-9223372036854775809}}"#;
#[cfg(unix)]
const WIDE_CONFIG_JSON: &str = r#"{"_wandb":{"desc":null,"value":{}},"datasets":{"desc":null,"value":[{"id":"AA","hash_ids":[18446744073709551616]},{"id":"AB","hash_ids":[18446744073709551617]}]},"signed_values":{"desc":null,"value":{"boundary":-9223372036854775808,"wide":-9223372036854775809}}}"#;
#[cfg(unix)]
const WIDE_CONFIG_YAML: &str = "wandb_version: 1\n\n_wandb:\n  desc: null\n  value: {}\ndatasets:\n  desc: null\n  value:\n  - id: AA\n    hash_ids:\n    - 18446744073709551616\n  - id: AB\n    hash_ids:\n    - 18446744073709551617\nsigned_values:\n  desc: null\n  value:\n    boundary: -9223372036854775808\n    wide: -9223372036854775809\n";

#[cfg(unix)]
#[test]
fn online_config_upsert_keeps_exact_wide_integers() {
    let (config, _) = capture_online_config(Some(WIDE_CONFIG_SOURCE), None);
    assert_eq!(
        config, WIDE_CONFIG_JSON,
        "received JSON numeric tokens, not f64 equality"
    );
}

#[cfg(unix)]
#[test]
fn online_config_yaml_keeps_exact_wide_integers() {
    let (_, yaml) = capture_online_config(Some(WIDE_CONFIG_SOURCE), None);
    assert_eq!(
        yaml, WIDE_CONFIG_YAML,
        "received unquoted YAML integer tokens"
    );
}

#[cfg(unix)]
#[test]
fn online_config_capture_preserves_duplicates_order_and_scalars() {
    let source = r#"{"z":1e2,"a":{"z":1,"a":"A\n\t世界","z":2},"z":-0,"array":[1.2500,true,null],"_wandb":{"x":1},"aiperf.cli_command":"discarded"}"#;
    let (config, yaml) = capture_online_config(Some(source), Some("aiperf profile"));
    let expected = r#"{"_wandb":{"desc":null,"value":{"x":1}},"a":{"desc":null,"value":{"z":2,"a":"A\n\t世界"}},"aiperf.cli_command":{"desc":null,"value":"aiperf profile"},"array":{"desc":null,"value":[1.25,true,null]},"z":{"desc":null,"value":-0.0}}"#;
    assert_eq!(config, expected);
    let body = yaml.strip_prefix("wandb_version: 1\n\n").unwrap();
    let actual: serde_yaml::Value = serde_yaml::from_str(body).unwrap();
    let expected: Value = serde_json::from_str(expected).unwrap();
    assert_eq!(actual, serde_yaml::to_value(expected).unwrap());
}

#[cfg(unix)]
#[test]
fn online_config_capture_preserves_absent_config_bookkeeping() {
    let (config, yaml) = capture_online_config(None, None);
    assert_eq!(config, r#"{"_wandb":{"desc":null,"value":{}}}"#);
    assert_eq!(
        yaml,
        "wandb_version: 1\n\n_wandb:\n  desc: null\n  value: {}\n"
    );
    let failure = std::panic::catch_unwind(|| capture_online_config(Some("{"), None))
        .expect_err("invalid config must retain its original export diagnostic");
    let message = failure.downcast_ref::<String>().unwrap();
    assert!(message.contains("parsing projected wandb config_json"));
    assert!(message.contains("capture server cleanup: joined"));
}

#[cfg(unix)]
#[test]
fn online_config_capture_keeps_wide_duplicates_and_collisions() {
    let source = r#"{"z":0,"datasets":[{"id":"discarded","hash_ids":[18446744073709551616]}],"z":1,"datasets":[{"id":"AA","id":"AB","hash_ids":[18446744073709551616],"hash_ids":[18446744073709551617]}],"_wandb":{"n":18446744073709551617},"aiperf.cli_command":"discarded"}"#;
    let (config, yaml) = capture_online_config(Some(source), Some("aiperf profile"));
    assert_eq!(
        config,
        r#"{"_wandb":{"desc":null,"value":{"n":18446744073709551617}},"aiperf.cli_command":{"desc":null,"value":"aiperf profile"},"datasets":{"desc":null,"value":[{"id":"AB","hash_ids":[18446744073709551617]}]},"z":{"desc":null,"value":1}}"#
    );
    assert!(!yaml.contains("18446744073709551616"));
    assert_eq!(yaml.matches("18446744073709551617").count(), 2);
    assert!(yaml.contains("  - id: AB\n    hash_ids:\n    - 18446744073709551617\n"));
    assert!(yaml.find("_wandb:\n").unwrap() < yaml.find("aiperf.cli_command:\n").unwrap());
    assert!(yaml.find("aiperf.cli_command:\n").unwrap() < yaml.find("datasets:\n").unwrap());
}

#[cfg(unix)]
#[test]
fn online_config_yaml_keeps_nested_collection_shapes_and_scalar_types() {
    let source = r#"{"mixed":[[18446744073709551617,1e2],{"list":[true,null,{},[],-0,1.2500],"empty":"","quoted":"18446744073709551617"}]}"#;
    let (config, yaml) = capture_online_config(Some(source), None);
    assert_eq!(
        config,
        r#"{"_wandb":{"desc":null,"value":{}},"mixed":{"desc":null,"value":[[18446744073709551617,100.0],{"list":[true,null,{},[],-0.0,1.25],"empty":"","quoted":"18446744073709551617"}]}}"#
    );
    assert_eq!(
        yaml,
        concat!(
            "wandb_version: 1\n\n_wandb:\n  desc: null\n  value: {}\n",
            "mixed:\n  desc: null\n  value:\n",
            "  - - 18446744073709551617\n    - 100.0\n",
            "  - list:\n    - true\n    - null\n    - {}\n    - []\n    - -0.0\n    - 1.25\n",
            "    empty: ''\n    quoted: '18446744073709551617'\n",
        )
    );
    let StructuralYaml(document) = serde_yaml::from_str(&yaml).unwrap();
    let mixed = document["mixed"]["value"].as_sequence().unwrap();
    assert_eq!(mixed.len(), 2);
    let numbers = mixed[0].as_sequence().unwrap();
    assert_eq!(numbers.len(), 2);
    assert!(numbers.iter().all(serde_yaml::Value::is_number));
    let list = mixed[1]["list"].as_sequence().unwrap();
    assert_eq!(list.len(), 6);
    assert_eq!(list[0].as_bool(), Some(true));
    assert!(list[1].is_null());
    assert!(list[2].as_mapping().unwrap().is_empty());
    assert!(list[3].as_sequence().unwrap().is_empty());
    assert!(list[4..].iter().all(serde_yaml::Value::is_number));
    assert_eq!(mixed[1]["empty"].as_str(), Some(""));
    assert_eq!(mixed[1]["quoted"].as_str(), Some("18446744073709551617"));
}

#[cfg(unix)]
#[test]
fn online_config_yaml_quotes_multiline_keys_and_control_codepoints() {
    let text =
        "\n\r\n\0\t\"\\\u{7f}\u{85}\u{2028}\u{2029}\u{feff}\u{fffe}\u{ffff}\n---\nvalue: unchanged";
    let top_key = "top\nkey:\u{85}";
    let inner_key = "inner\nkey:\u{2028}";
    let source = format!(
        r#"{{"mixed":{{"wide":18446744073709551617,"text":{},"blank":"\n\n",{}:18446744073709551617}},{}:{{"wide":-9223372036854775809}}}}"#,
        serde_json::to_string(text).unwrap(),
        serde_json::to_string(inner_key).unwrap(),
        serde_json::to_string(top_key).unwrap(),
    );
    let (config, yaml) = capture_online_config(Some(&source), None);
    let values: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(&config).unwrap();
    let mixed: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(values["mixed"].get()).unwrap();
    let mixed: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(mixed["value"].get()).unwrap();
    assert_eq!(mixed["wide"].get(), "18446744073709551617");
    assert_eq!(
        serde_json::from_str::<String>(mixed["text"].get()).unwrap(),
        text
    );
    for (prefix, expected) in [("    text: ", text), ("    blank: ", "\n\n")] {
        let scalar = yaml
            .lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap();
        assert_eq!(serde_yaml::from_str::<String>(scalar).unwrap(), expected);
    }
    let top = yaml.lines().find(|line| line.starts_with("\"top")).unwrap();
    assert_eq!(
        serde_yaml::from_str::<String>(top.strip_suffix(':').unwrap()).unwrap(),
        top_key
    );
    let inner = yaml
        .lines()
        .find_map(|line| line.trim_start().strip_prefix("\"inner"))
        .unwrap();
    let (key, value) = inner.rsplit_once(": ").unwrap();
    assert_eq!(
        serde_yaml::from_str::<String>(&format!("\"inner{key}")).unwrap(),
        inner_key
    );
    assert_eq!(value, "18446744073709551617");
    assert!(yaml.contains("wide: -9223372036854775809\n"));
    // This whole-document view deliberately abstracts all numeric values;
    // the raw numeric-token assertions above remain the fidelity authority.
    let StructuralYaml(document) = serde_yaml::from_str(&yaml).unwrap();
    assert_eq!(document.as_mapping().unwrap().len(), 4);
    assert_eq!(document["mixed"]["value"].as_mapping().unwrap().len(), 4);
    assert_eq!(document["mixed"]["value"]["text"].as_str(), Some(text));
    assert_eq!(document["mixed"]["value"]["blank"].as_str(), Some("\n\n"));
    assert!(document["mixed"]["value"][inner_key].is_number());
    assert!(document[top_key]["value"]["wide"].is_number());
    assert!(document.get("value").is_none());
    for character in [
        '\u{7f}', '\u{85}', '\u{2028}', '\u{2029}', '\u{feff}', '\u{fffe}', '\u{ffff}',
    ] {
        assert!(
            !yaml.contains(character),
            "raw YAML-sensitive codepoint {character:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn online_config_yaml_handles_explicit_and_syntax_sensitive_keys() {
    let long_key = "k".repeat(1100);
    let sequence_text = "sequence\ntext";
    let source = format!(
        r#"{{{}:{{"wide":18446744073709551617}},"nested":{{{}:18446744073709551617}},"sequence":[{{{}:{{"wide":18446744073709551617,"text":{}}},"label":"kept"}}]}}"#,
        serde_json::to_string(&long_key).unwrap(),
        serde_json::to_string(&long_key).unwrap(),
        serde_json::to_string(&long_key).unwrap(),
        serde_json::to_string(sequence_text).unwrap(),
    );
    let (config, yaml) = capture_online_config(Some(&source), None);
    assert!(yaml.contains(&format!("? {long_key}\n:\n  desc: null\n")));
    assert!(yaml.contains(&format!("    ? {long_key}\n    : 18446744073709551617\n")));
    assert!(yaml.contains(&format!("  - ? {long_key}\n    :\n")));
    assert_eq!(yaml.matches("18446744073709551617").count(), 3);
    let raw: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(&config).unwrap();
    let wrapper: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(raw["sequence"].get()).unwrap();
    let sequence: Vec<Box<serde_json::value::RawValue>> =
        serde_json::from_str(wrapper["value"].get()).unwrap();
    let object: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(sequence[0].get()).unwrap();
    let leaf: BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(object[&long_key].get()).unwrap();
    assert_eq!(leaf["wide"].get(), "18446744073709551617");
    assert_eq!(
        serde_json::from_str::<String>(leaf["text"].get()).unwrap(),
        sequence_text
    );
    // Numeric placeholders check type/placement only. Exact integer identity
    // remains with the received raw JSON/YAML witnesses above.
    let StructuralYaml(document) = serde_yaml::from_str(&yaml).unwrap();
    assert_eq!(document.as_mapping().unwrap().len(), 5);
    assert!(document[long_key.as_str()]["value"]["wide"].is_number());
    assert!(document["nested"]["value"][long_key.as_str()].is_number());
    let sequence = document["sequence"]["value"].as_sequence().unwrap();
    assert_eq!(sequence.len(), 1);
    assert_eq!(sequence[0].as_mapping().unwrap().len(), 2);
    assert_eq!(sequence[0]["label"].as_str(), Some("kept"));
    assert!(sequence[0][long_key.as_str()]["wide"].is_number());
    assert_eq!(
        sequence[0][long_key.as_str()]["text"].as_str(),
        Some(sequence_text)
    );
    for key in [
        "",
        "null",
        "true",
        "123",
        "a: b",
        "#note",
        "[a]",
        "&anchor",
        "*alias",
        "!tag",
        "---",
        "...",
        long_key.as_str(),
    ] {
        let mut lines = config_yaml_key(key).unwrap();
        lines.last_mut().unwrap().push_str(" preserved");
        let mapping: BTreeMap<String, String> = serde_yaml::from_str(&lines.join("\n")).unwrap();
        assert_eq!(mapping.len(), 1);
        assert_eq!(mapping.get(key).map(String::as_str), Some("preserved"));
    }
}

#[test]
fn wrong_run_file_storage_id_fails_before_run_file_upload() {
    let (base, task) = serve(Some("wrong_run_id"));
    let dir = tempfile::tempdir().unwrap();
    let (report, cfg) = fixture();
    let error = export_with_settings(&report, dir.path(), &cfg, "sample", settings(base))
        .err()
        .unwrap()
        .to_string();
    let seen = task.join().unwrap();
    assert!(error.contains("unexpected run identity"));
    assert_eq!(seen.last().unwrap().1["exitcode"], 1);
    assert_eq!(
        seen.iter().filter(|(op, _)| op.starts_with("put ")).count(),
        2
    );
}

#[test]
fn run_files_match_reordered_reply_by_name() {
    let (base, task) = serve(Some("reverse_run_files"));
    let client = OnlineClient::new(settings(base)).unwrap();
    let identity = RunIdentity::new(
        "team".into(),
        "sample".into(),
        "synthetic".into(),
        "bucket1".into(),
    );
    client
        .run_files(
            &identity,
            vec![
                UploadFile::new_bytes("config.yaml".into(), vec![b'a']),
                UploadFile::new_bytes("wandb-summary.json".into(), vec![b'b', b'c']),
            ],
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    let uploads: Vec<_> = seen
        .iter()
        .filter(|(operation, _)| operation.starts_with("put "))
        .map(|(_, body)| body["bytes"].as_u64().unwrap())
        .collect();
    assert_eq!(uploads, [1, 2]);
    assert!(upload_headers(&Value::Null, false).unwrap().is_empty());
}

#[test]
fn artifact_files_match_reordered_reply_by_name() {
    let (base, task) = serve(Some("reverse_artifact_files"));
    let client = OnlineClient::new(settings(base)).unwrap();
    let identity = RunIdentity::new(
        "team".into(),
        "sample".into(),
        "synthetic".into(),
        "bucket1".into(),
    );
    client
        .upload_artifact(
            &identity,
            "aiperf-synthetic",
            "aiperf-run",
            vec![
                UploadFile::new_bytes("a.json".into(), vec![b'a']),
                UploadFile::new_bytes("b.json".into(), vec![b'b', b'c']),
            ],
            None,
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    let uploads: Vec<_> = seen
        .iter()
        .filter(|(operation, _)| operation.starts_with("put /signed/file/"))
        .map(|(operation, body)| (operation.as_str(), body["bytes"].as_u64().unwrap()))
        .collect();
    assert_eq!(
        uploads,
        [
            ("put /signed/file/a.json?token=private http/1.1", 1),
            ("put /signed/file/b.json?token=private http/1.1", 2),
        ]
    );
    let request = seen
        .iter()
        .find(|(operation, _)| operation == "CreateArtifactFiles")
        .unwrap();
    assert!(request.1["query"].as_str().unwrap().contains("displayName"));
}

#[test]
fn run_files_skip_null_upload_url_without_acknowledgment() {
    let (base, task) = serve(Some("null_run_file"));
    let client = OnlineClient::new(settings(base)).unwrap();
    let identity = RunIdentity::new(
        "team".into(),
        "sample".into(),
        "synthetic".into(),
        "bucket1".into(),
    );
    client
        .run_files(
            &identity,
            vec![
                UploadFile::new_bytes("config.yaml".into(), vec![b'a']),
                UploadFile::new_bytes("wandb-summary.json".into(), vec![b'b', b'c']),
            ],
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    assert_eq!(
        seen.iter()
            .filter(|(operation, _)| operation.starts_with("put "))
            .count(),
        1
    );
    let acknowledgments: Vec<_> = seen
        .iter()
        .filter_map(|(operation, body)| {
            (operation == "file_stream")
                .then_some(body["uploaded"][0].as_str())
                .flatten()
        })
        .collect();
    assert_eq!(acknowledgments, ["wandb-summary.json"]);
}

#[test]
fn artifact_registration_batches_over_512_files() {
    let (base, task) = serve(None);
    let client = OnlineClient::new(settings(base)).unwrap();
    let identity = RunIdentity::new(
        "team".into(),
        "sample".into(),
        "synthetic".into(),
        "bucket1".into(),
    );
    let files: Vec<_> = (0..513)
        .map(|i| UploadFile::new_bytes(format!("file-{i:04}.json"), vec![i as u8]))
        .collect();
    client
        .upload_artifact(&identity, "aiperf-synthetic", "aiperf-run", files, None)
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    assert_eq!(
        seen.iter()
            .filter(|(operation, _)| operation == "CreateArtifactFiles")
            .count(),
        5
    );
    assert_eq!(
        seen.iter()
            .filter(|(operation, _)| operation.starts_with("put "))
            .count(),
        514
    );
}

#[test]
fn response_errors_do_not_include_backend_secrets() {
    let (base, task) = serve(Some("UpsertBucket"));
    let dir = tempfile::tempdir().unwrap();
    let (report, cfg) = fixture();
    let error = export_with_settings(&report, dir.path(), &cfg, "sample", settings(base))
        .err()
        .unwrap()
        .to_string();
    task.join().unwrap();
    assert!(!error.contains("dummy-key"));
    assert!(!error.contains("very-secret"));
    assert!(!error.contains("token="));
}

#[cfg(unix)]
#[test]
fn multipart_artifact_upload_streams_parts_and_completes() {
    let (base, task) = serve(None);
    let client = OnlineClient::new(settings(base)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    // 64 KiB threshold with 256 KiB parts: 640 KiB crosses the threshold as
    // three parts (256 + 256 + 128 KiB) on the SDK-shaped multipart lane.
    let len = 640 * 1024;
    write_pattern(&dir.path().join("records.jsonl"), len);
    let (anchor, files) = collect_files(dir.path(), 64 << 10, 256 << 10).unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(md5_b64_to_hex(files[0].digest()), pattern_md5_hex(0, len));
    let part_shape: Vec<(u64, u64, u64, String)> = files[0].part_shape();
    let expected_parts = [
        (1, 0, 256 << 10, pattern_md5_hex(0, 256 << 10)),
        (
            2,
            256 << 10,
            256 << 10,
            pattern_md5_hex(256 << 10, 256 << 10),
        ),
        (
            3,
            512 << 10,
            128 << 10,
            pattern_md5_hex(512 << 10, 128 << 10),
        ),
    ];
    assert_eq!(part_shape, expected_parts);
    client
        .upload_artifact(
            &identity(),
            "aiperf-synthetic",
            "aiperf-run",
            files,
            Some(&anchor),
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    // The part MD5s are declared up front in CreateArtifactFiles, matching
    // the SDK's uploadPartsInput.
    let registration = seen
        .iter()
        .find(|(op, _)| op == "CreateArtifactFiles")
        .unwrap();
    let specs = registration.1["variables"]["input"]["artifactFiles"]
        .as_array()
        .unwrap();
    assert_eq!(specs.len(), 1);
    let declared: Vec<(u64, String)> = specs[0]["uploadPartsInput"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| {
            (
                part["partNumber"].as_u64().unwrap(),
                part["hexMD5"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let expected_declared: Vec<(u64, String)> = [
        (1, 0, 256 << 10),
        (2, 256 << 10, 256 << 10),
        (3, 512 << 10, 128 << 10),
    ]
    .into_iter()
    .map(|(number, start, plen)| (number, pattern_md5_hex(start, plen)))
    .collect();
    assert_eq!(declared, expected_declared);
    // Each part streams its slice as its own signed PUT; the fixture already
    // asserted the declared Content-MD5 against the received bytes.
    let part_puts: Vec<(String, u64, String)> = seen
        .iter()
        .filter(|(op, _)| op.starts_with("put /signed/part/"))
        .map(|(op, body)| {
            assert!(
                body["content_md5"].is_string(),
                "part PUT must declare Content-MD5: {op}"
            );
            (
                op.clone(),
                body["bytes"].as_u64().unwrap(),
                body["md5"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let expected_puts: Vec<(String, u64, String)> = [
        (1, 0, 256 << 10),
        (2, 256 << 10, 256 << 10),
        (3, 512 << 10, 128 << 10),
    ]
    .into_iter()
    .map(|(number, start, plen)| {
        (
            format!("put /signed/part/records.jsonl/{number}?token=private http/1.1"),
            plen as u64,
            pattern_md5_hex(start, plen),
        )
    })
    .collect();
    assert_eq!(part_puts, expected_puts);
    assert!(
        !seen
            .iter()
            .any(|(op, _)| op.starts_with("put /signed/file")),
        "multipart files must not use the file-level upload URL"
    );
    assert!(
        seen.iter()
            .any(|(op, _)| op.starts_with("put /signed/manifest"))
    );
    let complete = seen
        .iter()
        .position(|(op, _)| op == "CompleteMultipartUploadArtifact")
        .unwrap();
    let last_part = seen
        .iter()
        .rposition(|(op, _)| op.starts_with("put /signed/part/"))
        .unwrap();
    let commit = seen
        .iter()
        .position(|(op, _)| op == "CommitArtifact")
        .unwrap();
    assert!(
        last_part < complete && complete < commit,
        "completion must follow the last part PUT and precede the commit"
    );
}

#[cfg(unix)]
#[test]
fn multipart_override_flows_through_export_settings() {
    let (base, task) = serve(None);
    let mut online = settings(base);
    // The test-only override shrinks the SDK thresholds so the full export
    // flow exercises the multipart lane without a multi-GiB artifact.
    online.multipart = Some((64 << 10, 256 << 10));
    let dir = tempfile::tempdir().unwrap();
    write_pattern(&dir.path().join("records.jsonl"), 640 * 1024);
    let (report, cfg) = fixture();
    export_with_settings(&report, dir.path(), &cfg, "sample", online).unwrap();
    let seen = task.join().unwrap();
    let part_puts: Vec<u64> = seen
        .iter()
        .filter(|(op, _)| op.starts_with("put /signed/part/records.jsonl/"))
        .map(|(_, body)| body["bytes"].as_u64().unwrap())
        .collect();
    assert_eq!(part_puts, [256 << 10, 256 << 10, 128 << 10]);
    let complete = seen
        .iter()
        .position(|(op, _)| op == "CompleteMultipartUploadArtifact")
        .unwrap();
    let last_part = seen
        .iter()
        .rposition(|(op, _)| op.starts_with("put /signed/part/"))
        .unwrap();
    assert!(complete > last_part);
    assert!(
        seen.iter()
            .filter(|(op, _)| op.starts_with("put /signed/file"))
            .all(|(_, body)| body["bytes"].as_u64().unwrap() < 640 * 1024),
        "the multipart file must not also use the single-PUT lane"
    );
}

#[cfg(unix)]
#[test]
fn large_artifact_files_stream_through_the_single_put_lane() {
    // 200 MiB + 100 MiB: both below the 2 GiB multipart threshold, so they
    // stream through the single-PUT lane.
    let (base, task) = serve(None);
    let client = OnlineClient::new(settings(base)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_pattern(&dir.path().join("records.jsonl"), 200 << 20);
    write_pattern(&dir.path().join("report.html"), 100 << 20);
    let (anchor, files) = collect_files(dir.path(), multipart_threshold(), part_size()).unwrap();
    assert_eq!(files.len(), 2);
    assert!(files.iter().all(|file| file.part_shape().is_empty()));
    client
        .upload_artifact(
            &identity(),
            "aiperf-synthetic",
            "aiperf-run",
            files,
            Some(&anchor),
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    let mut uploads: Vec<(u64, String)> = seen
        .iter()
        .filter(|(op, _)| op.starts_with("put /signed/file"))
        .map(|(_, body)| {
            (
                body["bytes"].as_u64().unwrap(),
                body["md5"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    uploads.sort();
    assert_eq!(
        uploads,
        [
            (100 << 20, pattern_md5_hex(0, 100 << 20)),
            (200 << 20, pattern_md5_hex(0, 200 << 20)),
        ]
    );
}

#[cfg(unix)]
#[test]
fn changed_artifact_file_fails_closed_before_upload() {
    let (base, task) = serve(None);
    let client = OnlineClient::new(settings(base)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("records.jsonl");
    std::fs::write(&path, b"original").unwrap();
    let (anchor, files) = collect_files(dir.path(), multipart_threshold(), part_size()).unwrap();
    // Replacing the file between collection and upload must fail closed
    // rather than stream divergent bytes under the stale digest.
    std::fs::write(&path, b"replaced-with-different-length").unwrap();
    let error = client
        .upload_artifact(
            &identity(),
            "aiperf-synthetic",
            "aiperf-run",
            files,
            Some(&anchor),
        )
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("changed during export"),
        "unexpected error: {error}"
    );
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":1}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    assert!(
        !seen
            .iter()
            .any(|(op, _)| op.starts_with("put /signed/file")),
        "a changed file must never reach the signed upload URL"
    );
}

#[cfg(unix)]
#[test]
fn empty_artifact_file_streams_as_a_zero_byte_put() {
    let (base, task) = serve(None);
    let client = OnlineClient::new(settings(base)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("empty.json"), b"").unwrap();
    let (anchor, files) = collect_files(dir.path(), multipart_threshold(), part_size()).unwrap();
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].byte_len(), 0);
    assert!(files[0].part_shape().is_empty());
    assert_eq!(
        md5_b64_to_hex(files[0].digest()),
        format!("{:x}", Md5::digest(b""))
    );
    client
        .upload_artifact(
            &identity(),
            "aiperf-synthetic",
            "aiperf-run",
            files,
            Some(&anchor),
        )
        .unwrap();
    client
        .stream(
            "team",
            "sample",
            "synthetic",
            json!({"complete":true,"exitcode":0}),
        )
        .unwrap();
    let seen = task.join().unwrap();
    let put = seen
        .iter()
        .find(|(op, _)| op.starts_with("put /signed/file"))
        .unwrap();
    assert_eq!(put.1["bytes"], 0);
    assert_eq!(
        put.1["md5"].as_str().unwrap(),
        format!("{:x}", Md5::digest(b""))
    );
}
