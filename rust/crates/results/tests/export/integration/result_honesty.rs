// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifact-level controls for truthful export outcomes and announcements.

use std::collections::BTreeMap;

use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportDistributionStats;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportTimeslice;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_results::export::timeslice::TimesliceExporter;
use aiperf_results::report::model::exporter::Exporter;

fn timeslice_report_with(metric: &str) -> NativeReport {
    let stats = ReportStats::Distribution(ReportDistributionStats {
        count: Some(10),
        avg: Some(ReportValue::Finite(4.0)),
        min: Some(ReportValue::Finite(1.0)),
        max: Some(ReportValue::Finite(9.0)),
        std: Some(ReportValue::Finite(1.0)),
        sum: Some(ReportValue::Finite(40.0)),
        percentiles: BTreeMap::new(),
    });
    let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
    report.metrics.insert(
        metric.to_string(),
        MetricEntry {
            metric_type: "distribution",
            unit: "ms".to_string(),
            group: "default",
            higher_is_better: false,
            series: vec![MetricSeries {
                labels: None,
                endpoint_url: None,
                stats: stats.clone(),
                timeslices: vec![ReportTimeslice {
                    start_ns: 1000,
                    end_ns: 2000,
                    complete: true,
                    stats,
                }],
            }],
        },
    );
    report
}

fn timeslice_config() -> ExportConfig {
    ExportConfig {
        timeslice: aiperf_core::model::report::export_config::TimesliceExportConfig {
            json: true,
            csv: true,
            ..Default::default()
        },
        ..ExportConfig::default()
    }
}

#[test]
fn visible_timeslices_are_announced_and_written() {
    let report = timeslice_report_with("request_latency");
    let cfg = timeslice_config();
    let dir = tempfile::tempdir().unwrap();

    TimesliceExporter.export(&report, dir.path(), &cfg).unwrap();

    assert_eq!(TimesliceExporter.announced_files(&report, &cfg).len(), 2);
    assert!(
        dir.path()
            .join("profile_export_aiperf_timeslices.json")
            .exists()
    );
    assert!(
        dir.path()
            .join("profile_export_aiperf_timeslices.csv")
            .exists()
    );
}

#[test]
fn hidden_only_timeslices_are_not_announced_or_written() {
    let report = timeslice_report_with("credit_to_start_latency");
    let cfg = timeslice_config();
    let dir = tempfile::tempdir().unwrap();

    TimesliceExporter.export(&report, dir.path(), &cfg).unwrap();

    assert!(TimesliceExporter.announced_files(&report, &cfg).is_empty());
    assert!(
        !dir.path()
            .join("profile_export_aiperf_timeslices.json")
            .exists()
    );
    assert!(
        !dir.path()
            .join("profile_export_aiperf_timeslices.csv")
            .exists()
    );
}

#[cfg(feature = "mlflow")]
mod mlflow {
    use super::*;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use aiperf_core::model::report::export_config::MlflowExportConfig;
    use aiperf_results::export::mlflow::MlflowExporter;

    #[derive(Clone)]
    struct Recorded {
        method: String,
        path: String,
        body: Vec<u8>,
    }

    struct ArtifactFailureServer {
        addr: String,
        socket_address: SocketAddr,
        requests: Arc<Mutex<Vec<Recorded>>>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl ArtifactFailureServer {
        fn start() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let socket_address = listener.local_addr().unwrap();
            let addr = format!("http://{socket_address}");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let requests_thread = requests.clone();
            let stop_thread = stop.clone();
            let handle = std::thread::spawn(move || {
                while !stop_thread.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            if stop_thread.load(Ordering::Acquire) {
                                break;
                            }
                            if let Some(recorded) = read_request(&mut stream) {
                                let response = response_for(&recorded.path);
                                requests_thread.lock().unwrap().push(recorded);
                                let _ = stream.write_all(response.as_bytes());
                                let _ = stream.flush();
                            }
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                socket_address,
                requests,
                stop,
                handle: Some(handle),
            }
        }

        fn requests(&self) -> Vec<Recorded> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for ArtifactFailureServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            let _ = TcpStream::connect(self.socket_address);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn response_for(path: &str) -> String {
        let (status, body) = if path.contains("experiments/get-by-name") {
            (
                404,
                r#"{"error_code":"RESOURCE_DOES_NOT_EXIST"}"#.to_string(),
            )
        } else if path.contains("experiments/create") {
            (200, r#"{"experiment_id":"7"}"#.to_string())
        } else if path.contains("runs/create") {
            (
                200,
                r#"{"run":{"info":{"run_id":"run-xyz","run_name":"my-run","artifact_uri":"mlflow-artifacts:/7/run-xyz/artifacts"}}}"#.to_string(),
            )
        } else if path.ends_with("/exports/profile_export.json") {
            (500, r#"{"error_code":"TEMPORARY"}"#.to_string())
        } else {
            (200, "{}".to_string())
        };
        format!(
            "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn read_request(stream: &mut TcpStream) -> Option<Recorded> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 1024];
        let header_end = loop {
            let count = stream.read(&mut chunk).ok()?;
            if count == 0 {
                return None;
            }
            buf.extend_from_slice(&chunk[..count]);
            if let Some(position) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
                break position + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]);
        let mut lines = headers.lines();
        let mut request_line = lines.next().unwrap_or_default().split_whitespace();
        let method = request_line.next().unwrap_or_default().to_string();
        let path = request_line.next().unwrap_or_default().to_string();
        let content_length = lines
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|value| value.trim().parse::<usize>().unwrap_or(0))
            })
            .unwrap_or(0);
        let mut body = buf[header_end..].to_vec();
        while body.len() < content_length {
            let count = stream.read(&mut chunk).ok()?;
            if count == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..count]);
        }
        Some(Recorded { method, path, body })
    }

    #[test]
    fn rest_artifact_upload_failure_fails_export_without_finishing_run() {
        let server = ArtifactFailureServer::start();
        let temp = tempfile::tempdir().unwrap();
        let artifact_dir = temp.path().join("artifacts");
        std::fs::create_dir_all(&artifact_dir).unwrap();
        std::fs::write(artifact_dir.join("profile_export.json"), b"{}").unwrap();
        let cfg = ExportConfig {
            mlflow: MlflowExportConfig {
                enabled: true,
                tracking_uri: Some(server.addr.clone()),
                experiment: Some("aiperf".to_string()),
                run_name: Some("my-run".to_string()),
                export_timeout_seconds: Some(5),
                ..Default::default()
            },
            ..ExportConfig::default()
        };
        let report = NativeReport::new(&AccumulatorSummary::new(), None);

        let result = MlflowExporter.export(&report, &artifact_dir, &cfg);

        assert!(
            result.is_err(),
            "a failed planned artifact upload must fail the export"
        );
        let terminal_updates: Vec<String> = server
            .requests()
            .iter()
            .filter(|request| request.method == "POST" && request.path.contains("runs/update"))
            .map(|request| String::from_utf8_lossy(&request.body).into_owned())
            .collect();
        assert!(
            terminal_updates
                .iter()
                .all(|body| !body.contains("FINISHED")),
            "a run with a failed artifact must never be finished: {terminal_updates:?}"
        );
        assert!(
            terminal_updates.iter().any(|body| body.contains("KILLED")),
            "the run must be marked KILLED: {terminal_updates:?}"
        );
        assert!(
            !artifact_dir.join("mlflow_export.json").exists(),
            "no metadata may claim the failed export"
        );
    }
}
