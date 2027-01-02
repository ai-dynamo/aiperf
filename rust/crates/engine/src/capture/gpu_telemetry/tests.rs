// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::report::metric_tag::MetricTagId;
use {
    aiperf_results::gpu_telemetry::AMD_GPU_TELEMETRY_PLATFORM,
    aiperf_results::gpu_telemetry::GpuMetadata, aiperf_results::gpu_telemetry::GpuScrape,
    aiperf_results::gpu_telemetry::GpuScrapeMode, aiperf_results::gpu_telemetry::GpuTelemetryError,
    aiperf_results::gpu_telemetry::GpuTelemetrySource,
    aiperf_results::gpu_telemetry::NVIDIA_GPU_TELEMETRY_PLATFORM,
};

#[test]
fn dcgm_scrape_read_bound_is_separate_from_the_request_budget() {
    let config = dcgm_http_client_config(20_000_000_000, 1_250_000_000);
    assert_eq!(config.request_timeout_ns, Some(20_000_000_000));
    assert_eq!(config.connect_timeout_ns, Some(20_000_000_000));
    assert_eq!(config.response_head_timeout_ns, None);
    assert_eq!(config.head_idle_timeout_ns, Some(1_250_000_000));
    assert_eq!(config.read_idle_timeout_ns, Some(1_250_000_000));
    assert_eq!(config.total_timeout_ns, None);
}

/// The DCGM lane follows the oracle's shared metrics-session `trust_env`:
/// direct by default, ambient-proxied only under `AIPERF_HTTP_TRUST_ENV=true`,
/// and an unparseable value stays direct through the tolerant lane-local read.
/// Each case runs in a fresh child because the decision reads the process
/// environment; the child learns its expectation from a test-only variable.
#[test]
fn dcgm_scrape_proxy_decision_follows_the_trust_env_opt_in() {
    const EXPECT: &str = "AIPERF_TEST_DCGM_EXPECT_PROXY_FROM_ENV";
    for (value, expected) in [
        (None, "false"),
        (Some("true"), "true"),
        (Some("false"), "false"),
        (Some("maybe"), "false"),
    ] {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dcgm_scrape_proxy_decision_follows_the_trust_env_opt_in"
            ),
            &[("AIPERF_HTTP_TRUST_ENV", value), (EXPECT, Some(expected))],
        ) {
            continue;
        }
        let expected = std::env::var(EXPECT).expect("the parent sets the expectation") == "true";
        let config = dcgm_http_client_config(20_000_000_000, 1_250_000_000);
        assert_eq!(
            config.proxy_from_env,
            expected,
            "AIPERF_HTTP_TRUST_ENV={:?}",
            std::env::var("AIPERF_HTTP_TRUST_ENV").ok()
        );
        return;
    }
}

#[test]
fn dcgm_environment_read_bound_times_out_a_stalled_response_head() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dcgm_environment_read_bound_times_out_a_stalled_response_head"
        ),
        &[("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", Some("5"))],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (request_tx, request_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut stream = listener.accept().await.unwrap().0;
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                let size = stream.read(&mut chunk).await.unwrap();
                assert!(size > 0);
                bytes.extend_from_slice(&chunk[..size]);
            }
            request_tx.send(()).unwrap();
            // Hold the socket open without a response head until the client
            // gives up; closing here would be an EOF control, not a stall.
            let _ = stream.read(&mut chunk).await;
        });
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
        let config = dcgm_http_client_config(
            20_000_000_000,
            aiperf_core::transport_http_wire::config::defaults::metrics_scrape_read_timeout_from_env()
                .unwrap(),
        )
        .with_environment()
        .unwrap();
        let transport = aiperf_core::transport_http_wire::transport::http_transport::HttpTransport::new(
            clock, config,
        );
        let request = aiperf_core::transport_http_wire::models::RequestConfig::new(format!(
            "http://{address}/metrics"
        ));
        let driver_clock = sim.clone();
        let driver = tokio::task::spawn_local(async move {
            request_rx.await.unwrap();
            let at = driver_clock.next_event_time().expect("response-head timer");
            driver_clock.advance_to(at);
        });
        let record = transport.get(&request).await;
        let error = record
            .error
            .as_ref()
            .expect("a stalled response head must fail");
        assert_eq!(
            error.kind,
            aiperf_core::model::exchange::measure::ErrorKind::Timeout,
            "{error:?}"
        );
        assert!(
            error
                .message
                .starts_with("response read idle timeout after 5 s"),
            "{error:?}"
        );
        assert_eq!(sim.now_ns(), 5_000_000_000);
        driver.abort();
        server.abort();
    });
}

#[test]
fn oracle_source_display_spells_the_oracle_metrics_url() {
    assert_eq!(
        oracle_source_display("http://localhost:9400#gpu-source-0"),
        "http://localhost:9400/metrics"
    );
    assert_eq!(
        oracle_source_display("https://dcgm.example:9500#gpu-source-3"),
        "https://dcgm.example:9500/metrics"
    );
    assert_eq!(
        oracle_source_display("http://<redacted>@dcgm.example:9500/metrics?token=<redacted>"),
        "http://<redacted>@dcgm.example:9500/metrics?token=<redacted>"
    );
    assert_eq!(
        oracle_source_display("pynvml://localhost"),
        "pynvml://localhost"
    );
}

#[test]
fn displayed_configured_count_uses_projected_configured_endpoints() {
    let status = |configured: &[&str], reachable: &[&str]| ReportGpuTelemetryStatus {
        endpoints_configured: configured.iter().map(|s| s.to_string()).collect(),
        endpoints_reachable: reachable.iter().map(|s| s.to_string()).collect(),
        ..ReportGpuTelemetryStatus::default()
    };
    let defaults = [
        "http://localhost:9400/metrics",
        "http://localhost:9401/metrics",
    ];
    assert_eq!(displayed_configured_count(&status(&[], &[])), 0);
    assert_eq!(
        displayed_configured_count(&status(&defaults[..1], &defaults[..1])),
        1
    );
    let authored = "http://gpu-node:9500/metrics";
    assert_eq!(
        displayed_configured_count(&status(&[authored, defaults[1]], &[defaults[1]])),
        2
    );
}

#[test]
fn source_plan_globally_suffixes_collisions_and_keeps_them_on_one_worker() {
    let sources = vec![
        GpuTelemetrySourceSpec::Dcgm {
            url: "http://ops:one@node-a:9401/metrics".to_string(),
            is_default: false,
        },
        GpuTelemetrySourceSpec::Dcgm {
            url: "http://ops:two@node-a:9401/metrics".to_string(),
            is_default: false,
        },
        GpuTelemetrySourceSpec::Dcgm {
            url: "http://node:9400/a/b/metrics".to_string(),
            is_default: false,
        },
        GpuTelemetrySourceSpec::Dcgm {
            url: "http://node:9400/a_b/metrics".to_string(),
            is_default: false,
        },
    ];
    let plans = plan_dcgm_sources(&sources);
    let first = plans[0].as_ref().unwrap();
    let second = plans[1].as_ref().unwrap();
    assert_eq!(first.assignment_index, 0);
    assert_eq!(second.assignment_index, 0);
    assert_eq!(
        first.collector_id,
        "collector_http___<redacted>@node-a_9401_metrics"
    );
    assert_eq!(second.collector_id, format!("{}_1", first.collector_id));
    assert!(!first.collector_id.contains("ops:one"));
    assert!(!second.collector_id.contains("ops:two"));

    let slash = plans[2].as_ref().unwrap();
    let underscore = plans[3].as_ref().unwrap();
    assert_eq!(slash.assignment_index, 2);
    assert_eq!(underscore.assignment_index, 3);
    assert_eq!(slash.collector_id, "collector_http___node_9400_a_b_metrics");
    assert_eq!(
        underscore.collector_id,
        "collector_http___node_9400_a_b_metrics_1"
    );
}

#[test]
fn oracle_grace_env_defaults_and_rejects_invalid_values() {
    assert_eq!(parse_final_scrape_grace_ns(None).unwrap(), 666_000_000);
    assert_eq!(
        parse_final_scrape_grace_ns(Some(OsStr::new("0"))).unwrap(),
        0
    );
    assert_eq!(
        parse_final_scrape_grace_ns(Some(OsStr::new("60000000000"))).unwrap(),
        60_000_000_000
    );
    for invalid in ["-1", "60000000001", "abc", ""] {
        assert!(parse_final_scrape_grace_ns(Some(OsStr::new(invalid))).is_err());
    }
}

/// A record carrying exactly one metric, so `value` alone decides how the
/// row serializes.
fn record_with_metric(gpu_index: i32, value: f64) -> GpuTelemetryRecord {
    GpuTelemetryRecord {
        timestamp_ns: 1,
        endpoint_url: "amdsmi://localhost".to_string(),
        metadata: GpuMetadata {
            gpu_index,
            gpu_uuid: format!("GPU-{gpu_index}"),
            gpu_model_name: "MI300X".to_string(),
            pci_bus_id: None,
            device: None,
            hostname: None,
            namespace: None,
            pod_name: None,
            platform: AMD_GPU_TELEMETRY_PLATFORM.to_string(),
        },
        metrics: BTreeMap::from([("amd_power".to_string(), value)]),
    }
}

#[test]
fn a_non_finite_metric_serializes_as_null_without_dropping_any_row() {
    // Pins why this writer needs no per-record error recovery. A row can
    // only carry `i64`/`String`/`f64` fields, and serde_json renders a
    // non-finite `f64` as `null` rather than failing, so `to_writer` here
    // cannot fail on data -- only on the underlying writer. That makes
    // propagating the error the correct response: it means the file itself
    // is broken, not one row.
    let records = [
        record_with_metric(0, 100.0),
        record_with_metric(1, f64::NAN),
        record_with_metric(2, 300.0),
    ];
    let mut buffer = Vec::new();
    write_telemetry_rows(&mut buffer, records.iter(), Path::new("test.jsonl"), None)
        .expect("writing to a Vec cannot fail");
    let export = String::from_utf8(buffer).expect("export must be valid UTF-8");
    let lines = export.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 3, "every row is written");
    assert!(lines[1].contains("\"amd_power\":null"), "got {}", lines[1]);
}

struct FixtureSource {
    calls: Cell<i64>,
    shutdown_calls: Cell<u32>,
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for FixtureSource {
    fn endpoint_url(&self) -> &str {
        "amdsmi://localhost"
    }

    async fn scrape(&self, _mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        let timestamp_ns = 100 + self.calls.get() * 50;
        self.calls.set(self.calls.get() + 1);
        Ok(Some(GpuScrape {
            timestamp_ns,
            endpoint_url: self.endpoint_url().to_string(),
            records: vec![GpuTelemetryRecord {
                timestamp_ns,
                endpoint_url: self.endpoint_url().to_string(),
                metadata: GpuMetadata {
                    gpu_index: 0,
                    gpu_uuid: "GPU-fixture".to_string(),
                    gpu_model_name: "MI300X".to_string(),
                    pci_bus_id: Some("0000:41:00.0".to_string()),
                    device: Some("amd0".to_string()),
                    hostname: Some("localhost".to_string()),
                    namespace: None,
                    pod_name: None,
                    platform: AMD_GPU_TELEMETRY_PLATFORM.to_string(),
                },
                metrics: BTreeMap::from([
                    (
                        "amd_energy_consumption".to_string(),
                        1.0 + timestamp_ns as f64,
                    ),
                    ("amd_throttle_status".to_string(), 1.0),
                ]),
            }],
        }))
    }

    async fn shutdown(&self) -> Result<(), GpuTelemetryError> {
        self.shutdown_calls.set(self.shutdown_calls.get() + 1);
        Ok(())
    }
}

#[test]
fn snapshot_merge_keeps_all_endpoints_and_uses_runtime_boundary() {
    let first = GpuBoundarySnapshot {
        timestamp_ns: 10,
        counters: BTreeMap::new(),
    };
    let second = GpuBoundarySnapshot {
        timestamp_ns: 20,
        counters: BTreeMap::new(),
    };
    assert_eq!(
        combine_snapshots(&[first.clone(), second.clone()], 30).timestamp_ns,
        30
    );
    assert_eq!(combine_snapshots(&[first, second], 40).timestamp_ns, 40);
}

#[test]
fn two_worker_groups_partition_remote_sources_but_both_start_local_sources() {
    let first = ModuloWorkerGroupPartition::new(0, 2).unwrap();
    let second = ModuloWorkerGroupPartition::new(1, 2).unwrap();
    let remote = GpuTelemetrySourceSpec::Dcgm {
        url: "http://dcgm/metrics".to_string(),
        is_default: false,
    };

    assert_ne!(
        owns_gpu_source(&remote, 0, first),
        owns_gpu_source(&remote, 0, second),
        "same-host remote source must have exactly one owner"
    );
    assert!(
        owns_gpu_source(&GpuTelemetrySourceSpec::Nvml {}, 1, first)
            && owns_gpu_source(&GpuTelemetrySourceSpec::Nvml {}, 1, second),
        "same-host local collectors run in every worker and partition devices"
    );
    assert!(
        owns_gpu_source(&GpuTelemetrySourceSpec::AmdSmi {}, 1, first)
            && owns_gpu_source(&GpuTelemetrySourceSpec::AmdSmi {}, 1, second),
        "cross-host local collectors are host-local and retain every device"
    );
}

#[test]
fn same_host_local_source_partitions_scraped_devices_across_worker_groups() {
    let scrape = GpuScrape {
        timestamp_ns: 100,
        endpoint_url: "nvml://localhost".to_string(),
        records: (0..4)
            .map(|gpu_index| {
                let mut record = record_with_metric(gpu_index, gpu_index as f64);
                record.endpoint_url = "nvml://localhost".to_string();
                record.metadata.platform = NVIDIA_GPU_TELEMETRY_PLATFORM.to_string();
                record
            })
            .collect(),
    };
    let first = filter_local_gpu_scrape(
        scrape.clone(),
        ModuloWorkerGroupPartition::new(0, 2).unwrap(),
    );
    let second = filter_local_gpu_scrape(scrape, ModuloWorkerGroupPartition::new(1, 2).unwrap());

    assert_eq!(
        first
            .records
            .iter()
            .map(|record| record.metadata.gpu_index)
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        second
            .records
            .iter()
            .map(|record| record.metadata.gpu_index)
            .collect::<Vec<_>>(),
        vec![1, 3]
    );
}

struct ConfigureErrorSource {
    endpoint: String,
    message: &'static str,
    kind: ErrorKind,
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for ConfigureErrorSource {
    fn endpoint_url(&self) -> &str {
        &self.endpoint
    }

    async fn scrape(&self, _mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        panic!("configuration probe is overridden")
    }

    async fn probe_reachability(&self) -> Result<bool, GpuTelemetryError> {
        Err(GpuTelemetryError::Transport {
            message: self.message.to_string(),
            kind: self.kind,
            cause: None,
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn configure_status_preserves_only_classifiable_redacted_detail() {
    let safe_endpoint = "http://<redacted>@node-a:9401/metrics";
    let safe = Rc::new(ConfigureErrorSource {
        endpoint: safe_endpoint.to_string(),
        message: "503, url=http://ops:secret@node-a:9401/metrics",
        kind: ErrorKind::Connect,
    });
    let mut safe_status = ReportGpuTelemetryStatus {
        endpoints_configured: vec![safe_endpoint.to_string()],
        ..Default::default()
    };
    configure_collectors(
        vec![Rc::new(GpuTelemetryCollector::new(safe, "safe_collector"))],
        &BTreeSet::new(),
        &mut safe_status,
    )
    .await;
    assert_eq!(safe_status.failures.len(), 1);
    assert_eq!(
        safe_status.failures[0].reason,
        "503, url=http://<redacted>@node-a:9401/metrics"
    );
    assert!(!safe_status.failures[0].reason.contains("secret"));

    let unsafe_endpoint = "http://host:9400/token=path-secret/metrics#gpu-source-1";
    let unsafe_source = Rc::new(ConfigureErrorSource {
        endpoint: unsafe_endpoint.to_string(),
        message: "connect to http://host:9400/token=path-secret/metrics failed",
        kind: ErrorKind::Connect,
    });
    let mut unsafe_status = ReportGpuTelemetryStatus {
        endpoints_configured: vec![redact_endpoint_url(unsafe_endpoint)],
        ..Default::default()
    };
    configure_collectors(
        vec![Rc::new(GpuTelemetryCollector::new(
            unsafe_source,
            "unsafe_collector",
        ))],
        &BTreeSet::new(),
        &mut unsafe_status,
    )
    .await;
    assert_eq!(unsafe_status.failures.len(), 1);
    assert_eq!(unsafe_status.failures[0].reason, "transport_failed");
    assert!(
        !serde_json::to_string(&unsafe_status)
            .unwrap()
            .contains("path-secret")
    );
}

struct ReachableDcgmSource;

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for ReachableDcgmSource {
    fn endpoint_url(&self) -> &str {
        "http://localhost:9400/metrics"
    }

    async fn scrape(&self, _mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        let mut record = record_with_metric(0, 250.0);
        record.endpoint_url = self.endpoint_url().to_string();
        record.metadata.platform = NVIDIA_GPU_TELEMETRY_PLATFORM.to_string();
        record.metrics = BTreeMap::from([("nvidia_power_usage".to_string(), 250.0)]);
        Ok(Some(GpuScrape {
            timestamp_ns: 100,
            endpoint_url: self.endpoint_url().to_string(),
            records: vec![record],
        }))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn configure_status_filters_unreachable_defaults_but_keeps_authored_fallback() {
    let authored_raw = "http://localhost:9400/token=path-secret/metrics";
    let authored_fallback = redacted_dcgm_endpoint(authored_raw, 2);
    assert_eq!(authored_fallback, "http://localhost:9400#gpu-source-2");
    let reachable = Rc::new(GpuTelemetryCollector::new(
        Rc::new(ReachableDcgmSource),
        "default_collector",
    ));
    let unreachable_default = Rc::new(GpuTelemetryCollector::new(
        Rc::new(ConfigureErrorSource {
            endpoint: "http://localhost:9401/metrics".to_string(),
            message: "connection refused",
            kind: ErrorKind::Connect,
        }),
        "default_collector_1",
    ));
    let unreachable_authored = Rc::new(GpuTelemetryCollector::new(
        Rc::new(ConfigureErrorSource {
            endpoint: format!("{authored_raw}#gpu-source-2"),
            message: "connection refused",
            kind: ErrorKind::Connect,
        }),
        "authored_collector",
    ));
    let mut status = ReportGpuTelemetryStatus {
        endpoints_configured: vec![
            "http://localhost:9400/metrics".to_string(),
            "http://localhost:9401/metrics".to_string(),
            authored_fallback.clone(),
        ],
        ..Default::default()
    };
    configure_collectors(
        vec![reachable, unreachable_default, unreachable_authored],
        &BTreeSet::from([
            "default_collector".to_string(),
            "default_collector_1".to_string(),
        ]),
        &mut status,
    )
    .await;
    assert_eq!(
        status.endpoints_configured,
        vec!["http://localhost:9400/metrics", authored_fallback.as_str()]
    );
    assert_eq!(
        status.endpoints_reachable,
        vec!["http://localhost:9400/metrics"]
    );
    assert_eq!(
        status.failures.len(),
        1,
        "the unreachable default must not produce an export error: {:?}",
        status.failures
    );
    assert_eq!(status.failures[0].endpoint, authored_fallback);
    assert_eq!(status.failures[0].stage, "configure");
    assert!(
        !serde_json::to_string(&status)
            .unwrap()
            .contains("path-secret")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn configure_status_distinguishes_authored_and_implicit_identical_default_urls() {
    let endpoint = "http://localhost:9400/metrics";
    let collector = |collector_id: &str| {
        Rc::new(GpuTelemetryCollector::new(
            Rc::new(ConfigureErrorSource {
                endpoint: endpoint.to_string(),
                message: "connection refused",
                kind: ErrorKind::Connect,
            }),
            collector_id,
        ))
    };
    let mut status = ReportGpuTelemetryStatus {
        endpoints_configured: vec![endpoint.to_string(), endpoint.to_string()],
        ..Default::default()
    };
    configure_collectors(
        vec![collector("implicit_default"), collector("authored")],
        &BTreeSet::from(["implicit_default".to_string()]),
        &mut status,
    )
    .await;

    assert_eq!(status.endpoints_configured, vec![endpoint]);
    assert!(status.endpoints_reachable.is_empty());
    assert!(status.implicit_dcgm_endpoints.is_empty());
    assert_eq!(status.implicit_dcgm_unreachable, vec![endpoint]);
    assert_eq!(status.failures.len(), 1);
    assert_eq!(status.failures[0].endpoint, endpoint);
    assert_eq!(status.failures[0].stage, "configure");
    assert_eq!(
        status.failures[0].count, 1,
        "only the authored occurrence may be recorded: {:?}",
        status.failures
    );
}

#[tokio::test(flavor = "current_thread")]
async fn configure_status_preserves_reachable_authored_default_url_when_implicit_fails() {
    let endpoint = "http://localhost:9400/metrics";
    let implicit = Rc::new(GpuTelemetryCollector::new(
        Rc::new(ConfigureErrorSource {
            endpoint: endpoint.to_string(),
            message: "connection refused",
            kind: ErrorKind::Connect,
        }),
        "implicit_default",
    ));
    let authored = Rc::new(GpuTelemetryCollector::new(
        Rc::new(ReachableDcgmSource),
        "authored",
    ));
    let mut status = ReportGpuTelemetryStatus {
        endpoints_configured: vec![endpoint.to_string(), endpoint.to_string()],
        ..Default::default()
    };
    let collectors = configure_collectors(
        vec![implicit, authored],
        &BTreeSet::from(["implicit_default".to_string()]),
        &mut status,
    )
    .await;

    assert_eq!(collectors.len(), 1);
    assert_eq!(status.endpoints_configured, vec![endpoint]);
    assert_eq!(status.endpoints_reachable, vec![endpoint]);
    assert!(status.implicit_dcgm_endpoints.is_empty());
    assert_eq!(status.implicit_dcgm_unreachable, vec![endpoint]);
    assert!(status.failures.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn configure_retains_local_collectors_whose_initialization_failed() {
    let endpoints = vec![
        "pynvml://localhost".to_string(),
        "amdsmi://localhost".to_string(),
    ];
    let mut status = ReportGpuTelemetryStatus {
        endpoints_configured: endpoints.clone(),
        failures: vec![ReportGpuTelemetryFailure {
            endpoint: "pynvml://localhost".to_string(),
            stage: "initialize".to_string(),
            reason: "source_unavailable".to_string(),
            count: 1,
            phase_index: None,
        }],
        ..Default::default()
    };
    let collectors = configure_collectors(Vec::new(), &BTreeSet::new(), &mut status).await;
    assert!(collectors.is_empty());
    assert_eq!(status.endpoints_configured, endpoints);
    assert_eq!(status.failures[0].stage, "initialize");
}

#[tokio::test(flavor = "current_thread")]
async fn default_dcgm_identity_reaches_status_and_jsonl() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let default_url = "http://localhost:9400/metrics";
            let collectors = vec![
                Rc::new(GpuTelemetryCollector::new(
                    Rc::new(ReachableDcgmSource),
                    "default_collector",
                )),
                Rc::new(GpuTelemetryCollector::new(
                    Rc::new(ReachableDcgmSource),
                    "default_collector_1",
                )),
            ];
            let mut status = ReportGpuTelemetryStatus {
                endpoints_configured: vec![default_url.to_string(), default_url.to_string()],
                ..Default::default()
            };
            let collectors = configure_collectors(collectors, &BTreeSet::new(), &mut status).await;
            assert!(status.enabled);
            assert_eq!(status.endpoints_configured, vec![default_url, default_url]);
            assert_eq!(status.endpoints_reachable, vec![default_url, default_url]);

            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                collectors,
                GpuTelemetryAccumulator::new(),
            );
            sidecar.start().await.unwrap();
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            let temporary = tempfile::tempdir().unwrap();
            let output = temporary.path().join("gpu.jsonl");
            sidecar.write_records_jsonl(&output).unwrap();
            let rows = std::fs::read_to_string(&output).unwrap();
            assert!(!rows.is_empty());
            assert!(rows.lines().all(|line| {
                serde_json::from_str::<serde_json::Value>(line).unwrap()["telemetry_source_url"]
                    == default_url
            }));
        })
        .await;
}

struct FailsBoundarySource {
    inner: FixtureSource,
    boundary_calls: Cell<usize>,
    fail_on_call: usize,
    terminal: bool,
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for FailsBoundarySource {
    fn endpoint_url(&self) -> &str {
        self.inner.endpoint_url()
    }

    async fn scrape(&self, mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        if mode == GpuScrapeMode::Boundary {
            let calls = self.boundary_calls.replace(self.boundary_calls.get() + 1);
            if calls == self.fail_on_call {
                if self.terminal {
                    return Err(GpuTelemetryError::IncompatibleEndpoint(
                        "terminal boundary scrape failure".to_string(),
                    ));
                }
                return Err(GpuTelemetryError::Transport {
                    message: "boundary scrape failed".to_string(),
                    kind: ErrorKind::Connect,
                    cause: None,
                });
            }
        }
        self.inner.scrape(mode).await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn final_scrape_failure_does_not_revoke_configured_availability() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = Rc::new(FailsBoundarySource {
                inner: FixtureSource {
                    calls: Cell::new(0),
                    shutdown_calls: Cell::new(0),
                },
                boundary_calls: Cell::new(0),
                fail_on_call: 2,
                terminal: false,
            });
            let mut configured_status = ReportGpuTelemetryStatus {
                endpoints_configured: vec!["amdsmi://localhost".to_string()],
                ..Default::default()
            };
            let collectors = configure_collectors(
                vec![Rc::new(GpuTelemetryCollector::new(
                    source,
                    "fixture_collector",
                ))],
                &BTreeSet::new(),
                &mut configured_status,
            )
            .await;
            assert!(configured_status.enabled);
            assert_eq!(
                configured_status.endpoints_reachable,
                vec!["amdsmi://localhost".to_string()]
            );
            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                collectors,
                GpuTelemetryAccumulator::new(),
            );
            *sidecar.state.status.borrow_mut() = configured_status;
            sidecar.start().await.unwrap();
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            let status = sidecar.state.status.borrow();
            assert!(
                status.enabled,
                "a final scrape must not undo configure status"
            );
            assert_eq!(
                status.endpoints_reachable,
                vec!["amdsmi://localhost".to_string()]
            );
            assert!(
                status
                    .failures
                    .iter()
                    .any(|failure| failure.stage == "final")
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn failed_baseline_keeps_configured_collector_active() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = Rc::new(FailsBoundarySource {
                inner: FixtureSource {
                    calls: Cell::new(0),
                    shutdown_calls: Cell::new(0),
                },
                boundary_calls: Cell::new(0),
                fail_on_call: 1,
                terminal: false,
            });
            let mut configured_status = ReportGpuTelemetryStatus {
                endpoints_configured: vec!["amdsmi://localhost".to_string()],
                ..Default::default()
            };
            let collectors = configure_collectors(
                vec![Rc::new(GpuTelemetryCollector::new(
                    source.clone(),
                    "fixture_collector",
                ))],
                &BTreeSet::new(),
                &mut configured_status,
            )
            .await;
            assert!(configured_status.enabled);
            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                collectors,
                GpuTelemetryAccumulator::new(),
            );
            *sidecar.state.status.borrow_mut() = configured_status;
            sidecar.start().await.unwrap();
            assert_eq!(sidecar.state.active.borrow().len(), 1);
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            assert_eq!(source.boundary_calls.get(), 3);
            let status = sidecar.state.status.borrow();
            assert!(status.enabled);
            assert_eq!(status.endpoints_reachable, vec!["amdsmi://localhost"]);
            assert!(
                status
                    .failures
                    .iter()
                    .any(|failure| failure.stage == "baseline")
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_baseline_failure_disables_the_source_across_phases() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = Rc::new(FailsBoundarySource {
                inner: FixtureSource {
                    calls: Cell::new(0),
                    shutdown_calls: Cell::new(0),
                },
                boundary_calls: Cell::new(0),
                fail_on_call: 1,
                terminal: true,
            });
            let mut configured_status = ReportGpuTelemetryStatus {
                endpoints_configured: vec!["amdsmi://localhost".to_string()],
                ..Default::default()
            };
            let collectors = configure_collectors(
                vec![Rc::new(GpuTelemetryCollector::new(
                    source.clone(),
                    "terminal",
                ))],
                &BTreeSet::new(),
                &mut configured_status,
            )
            .await;
            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                collectors,
                GpuTelemetryAccumulator::new(),
            );
            *sidecar.state.status.borrow_mut() = configured_status;
            sidecar.start().await.unwrap();
            assert!(sidecar.state.active.borrow().is_empty());
            assert!(sidecar.state.terminal_sources.borrow().contains("terminal"));
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            sidecar.start().await.unwrap();
            assert_eq!(
                source.boundary_calls.get(),
                2,
                "only configuration and the first baseline reach the terminal source"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_final_failure_disables_the_next_phase_baseline() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = Rc::new(FailsBoundarySource {
                inner: FixtureSource {
                    calls: Cell::new(0),
                    shutdown_calls: Cell::new(0),
                },
                boundary_calls: Cell::new(0),
                fail_on_call: 2,
                terminal: true,
            });
            let mut configured_status = ReportGpuTelemetryStatus::default();
            let collectors = configure_collectors(
                vec![Rc::new(GpuTelemetryCollector::new(
                    source.clone(),
                    "terminal",
                ))],
                &BTreeSet::new(),
                &mut configured_status,
            )
            .await;
            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                collectors,
                GpuTelemetryAccumulator::new(),
            );
            sidecar.start().await.unwrap();
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            assert!(sidecar.state.terminal_sources.borrow().contains("terminal"));
            sidecar.start().await.unwrap();
            assert!(sidecar.state.active.borrow().is_empty());
            assert_eq!(source.boundary_calls.get(), 3);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn final_energy_grace_does_not_park_the_boundary_on_a_clock_sleep() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock = Rc::new(SimClock::new());
            let source = Rc::new(FixtureSource {
                calls: Cell::new(0),
                shutdown_calls: Cell::new(0),
            });
            let sidecar = GpuTelemetrySidecar::new(
                clock.clone(),
                1_000_000,
                666_000_000,
                vec![Rc::new(GpuTelemetryCollector::new(
                    source.clone(),
                    "fixture_collector",
                ))],
                GpuTelemetryAccumulator::new(),
            );
            sidecar.start().await.unwrap();
            tokio::task::yield_now().await;
            sidecar.on_phase_start(100);
            clock.advance_to(200);
            sidecar.on_phase_end(200);
            // Join cadence separately so only final-boundary preparation
            // is polled here, without a reactor or virtual-time pump.
            sidecar.state.stop_cadence().await;
            let before = source.calls.get();
            futures::FutureExt::now_or_never(sidecar.finish())
                .expect("a grace allowance must not park the final barrier")
                .unwrap();
            assert_eq!(clock.now_ns(), 200);
            assert_eq!(source.calls.get(), before + 1);
            assert_eq!(
                sidecar
                    .state
                    .boundary
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .end
                    .timestamp_ns,
                200
            );
            sidecar.state.shutdown_sources().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn zero_collectors_preserve_measured_callbacks_without_scrape_rows() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let sidecar = Rc::new(GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                Vec::new(),
                GpuTelemetryAccumulator::new(),
            ));
            sidecar.start().await.unwrap();
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();
            let run = GpuTelemetryRun {
                sidecar,
                is_live_from_start: false,
            };
            let anchor =
                aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
                    .unwrap();
            assert_eq!(
                run.phase_span_utc_ns(Some(anchor)).unwrap(),
                Some((1_700_000_000_000_000_100, 1_700_000_000_000_000_200))
            );
            assert!(run.phase_span_utc_ns(None).unwrap().is_none());
            let wire = run.wire_state(50).unwrap();
            assert_eq!(wire.phase_span_ns(), Some((50, 150)));
            assert!(wire.status().is_some());
            assert!(run.sidecar.state.accumulator.borrow().records().is_empty());
            let temporary = tempfile::tempdir().unwrap();
            let path = temporary.path().join("gpu.jsonl");
            run.write_records_jsonl(&path).unwrap();
            assert!(std::fs::read(path).unwrap().is_empty());
            run.sidecar.state.shutdown_sources().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn fixture_source_exercises_sidecar_lifecycle_jsonl_and_summary() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let source = Rc::new(FixtureSource {
                calls: Cell::new(0),
                shutdown_calls: Cell::new(0),
            });
            let collector = Rc::new(GpuTelemetryCollector::new(
                source.clone(),
                "fixture_collector",
            ));
            let sidecar = GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                vec![collector],
                GpuTelemetryAccumulator::new(),
            );

            sidecar.start().await.unwrap();
            tokio::task::yield_now().await;
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(200);
            sidecar.finish().await.unwrap();

            assert_eq!(source.shutdown_calls.get(), 0);
            let temporary = tempfile::tempdir().unwrap();
            let output = temporary.path().join("gpu.jsonl");
            sidecar.write_records_jsonl(&output).unwrap();
            let rows = std::fs::read_to_string(&output)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 3);
            assert!(
                rows.iter()
                    .all(|row| row["telemetry_source_url"] == "amdsmi://localhost")
            );
            assert!(rows.iter().all(|row| row.get("dcgm_url").is_none()));
            assert!(rows.iter().all(|row| row["platform"] == "amd"));
            assert!(rows.iter().all(|row| {
                row["telemetry_data"]["amd_energy_consumption"].is_number()
                    && row["telemetry_data"]["amd_throttle_status"] == 1.0
            }));

            let summary = sidecar.state.accumulator.borrow().summarize(
                &ExportContext::all(),
                &EnergyEfficiencyInputs {
                    total_output_tokens: Some(10.0),
                    concurrency: Some(1),
                    ..Default::default()
                },
            );
            assert_eq!(summary.energy_gpu_count(), 1);
            assert!(
                summary
                    .sidecar_metrics()
                    .contains_key("amd_energy_consumption")
            );
            assert!(
                summary
                    .sidecar_metrics()
                    .contains_key("amd_throttle_status")
            );
            sidecar.start().await.unwrap();
            sidecar.on_phase_start(300);
            sidecar.on_phase_end(400);
            sidecar.finish().await.unwrap();
            {
                let boundaries = sidecar.state.phase_boundaries.borrow();
                assert_eq!(boundaries.len(), 2);
                assert_eq!(boundaries[0].as_ref().unwrap().start.timestamp_ns, 100);
                assert_eq!(boundaries[1].as_ref().unwrap().start.timestamp_ns, 300);
            }
            assert_eq!(source.shutdown_calls.get(), 0);
            let run = GpuTelemetryRun {
                sidecar: Rc::new(sidecar),
                is_live_from_start: false,
            };
            for phase_index in 0..2 {
                assert_eq!(
                    run.summarize_phase(phase_index, &EnergyEfficiencyInputs::default())
                        .unwrap()
                        .energy_gpu_count(),
                    1
                );
            }
            assert!(
                run.summarize_phase(2, &EnergyEfficiencyInputs::default())
                    .is_none()
            );
            run.shutdown().await;
            assert_eq!(source.shutdown_calls.get(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn run_window_summary_is_not_attributed_to_phase_zero() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let source = Rc::new(FixtureSource {
                calls: Cell::new(0),
                shutdown_calls: Cell::new(0),
            });
            let run = GpuTelemetryRun {
                sidecar: Rc::new(GpuTelemetrySidecar::new(
                    Rc::new(SimClock::new()),
                    1_000_000,
                    0,
                    vec![Rc::new(GpuTelemetryCollector::new(
                        source,
                        "fixture_collector",
                    ))],
                    GpuTelemetryAccumulator::new(),
                )),
                is_live_from_start: false,
            };
            let sidecar = run.run_window_sidecar();
            sidecar.start().await.unwrap();
            tokio::task::yield_now().await;
            // Independent dispatch retains one whole-run boundary, but the
            // profiling export derives its own baseline from retained samples.
            sidecar.on_phase_start(100);
            sidecar.on_phase_end(400);
            sidecar.finish().await.unwrap();
            let inputs = EnergyEfficiencyInputs {
                total_output_tokens: Some(10.0),
                ..Default::default()
            };
            let summary = run.summarize(&ExportContext::time_range(175, 400), &inputs);
            assert_eq!(summary.energy_gpu_count(), 1);
            assert_eq!(
                summary.injections()[&MetricTagId::AmdTotalGpuEnergy].as_f64(),
                Some(50_000_000.0),
                "the pre-profiling 100/150 samples stay out of the 175-400 export"
            );
            assert!(run.summarize_phase(0, &inputs).is_none());
            assert!(run.summarize_phase(1, &inputs).is_none());
            assert!(!run.sidecar.state.accumulator.borrow().records().is_empty());
            run.shutdown().await;
        })
        .await;
}

struct TimedGpuSource {
    clock: Rc<SimClock>,
    url: String,
    continuous_latency_ns: i64,
    terminal_on_continuous: bool,
    starts: RefCell<Vec<(GpuScrapeMode, i64)>>,
}

impl TimedGpuSource {
    fn new(clock: &Rc<SimClock>, url: &str, continuous_latency_ns: i64) -> Rc<Self> {
        Rc::new(Self {
            clock: clock.clone(),
            url: url.to_owned(),
            continuous_latency_ns,
            terminal_on_continuous: false,
            starts: RefCell::new(Vec::new()),
        })
    }

    fn new_terminal(clock: &Rc<SimClock>, url: &str) -> Rc<Self> {
        Rc::new(Self {
            clock: clock.clone(),
            url: url.to_owned(),
            continuous_latency_ns: 0,
            terminal_on_continuous: true,
            starts: RefCell::new(Vec::new()),
        })
    }

    fn continuous_starts(&self) -> Vec<i64> {
        self.starts
            .borrow()
            .iter()
            .filter(|(mode, _)| *mode == GpuScrapeMode::Continuous)
            .map(|(_, started_ns)| *started_ns)
            .collect()
    }
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for TimedGpuSource {
    fn endpoint_url(&self) -> &str {
        &self.url
    }

    async fn scrape(&self, mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        let started_ns = self.clock.now_ns();
        self.starts.borrow_mut().push((mode, started_ns));
        if mode == GpuScrapeMode::Continuous {
            self.clock.clone().sleep(self.continuous_latency_ns).await;
            if self.terminal_on_continuous {
                return Err(GpuTelemetryError::IncompatibleEndpoint(
                    "expected Prometheus text but received application/json".to_owned(),
                ));
            }
        }
        Ok(Some(GpuScrape {
            timestamp_ns: started_ns,
            endpoint_url: self.url.clone(),
            records: Vec::new(),
        }))
    }
}

fn drive_gpu<T>(clock: Rc<SimClock>, body: impl std::future::Future<Output = T>) -> T {
    use std::pin::pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Poll, Wake, Waker};

    struct FlagWaker(Arc<AtomicBool>);
    impl Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    let _guard = runtime.enter();
    let local = tokio::task::LocalSet::new();
    let future = local.run_until(body);
    let mut future = pin!(future);
    let flag = Arc::new(AtomicBool::new(true));
    let waker = Waker::from(Arc::new(FlagWaker(flag.clone())));
    let mut context = Context::from_waker(&waker);
    loop {
        flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending if flag.load(Ordering::SeqCst) => {}
            Poll::Pending => match clock.next_event_time() {
                Some(at_ns) => clock.advance_to(at_ns),
                None => panic!("GPU telemetry sidecar deadlocked with no clock event"),
            },
        }
    }
}

#[test]
fn collectors_skip_busy_ticks_without_head_of_line_blocking() {
    const INTERVAL_NS: i64 = 333_000_000;
    let clock = Rc::new(SimClock::new());
    let fast = TimedGpuSource::new(&clock, "http://fast/metrics", 4_000_000);
    let slow = TimedGpuSource::new(&clock, "http://slow/metrics", 1_000_000_000);
    let sidecar = GpuTelemetrySidecar::new(
        clock.clone(),
        INTERVAL_NS,
        0,
        vec![
            Rc::new(GpuTelemetryCollector::new(fast.clone(), "fast")),
            Rc::new(GpuTelemetryCollector::new(slow.clone(), "slow")),
        ],
        GpuTelemetryAccumulator::new(),
    );
    let body_clock = clock.clone();
    drive_gpu(clock, async move {
        sidecar.start().await.unwrap();
        sidecar.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(2_900_000_000).await;
        sidecar.on_phase_end(body_clock.now_ns());
        sidecar.finish().await.unwrap();
        assert!(sidecar.state.tasks.borrow().is_empty());
    });

    let expected_ticks: Vec<i64> = (0..=8).map(|tick| tick * INTERVAL_NS).collect();
    assert_eq!(fast.continuous_starts(), expected_ticks);
    assert_eq!(
        slow.continuous_starts(),
        vec![0, 1_332_000_000, 2_664_000_000]
    );
    assert!(
        slow.starts.borrow().iter().any(|(mode, started_ns)| {
            *mode == GpuScrapeMode::Boundary && (2_664_000_000..3_664_000_000).contains(started_ns)
        }),
        "the END boundary overlaps the unfinished periodic scrape"
    );
}

#[test]
fn terminal_incompatibility_stops_only_that_collectors_periodic_cadence() {
    const INTERVAL_NS: i64 = 100_000_000;
    let clock = Rc::new(SimClock::new());
    let terminal = TimedGpuSource::new_terminal(&clock, "http://terminal/metrics");
    let healthy = TimedGpuSource::new(&clock, "http://terminal/metrics", 0);
    let sidecar = GpuTelemetrySidecar::new(
        clock.clone(),
        INTERVAL_NS,
        0,
        vec![
            Rc::new(GpuTelemetryCollector::new(
                terminal.clone(),
                "terminal-shared-url",
            )),
            Rc::new(GpuTelemetryCollector::new(
                healthy.clone(),
                "healthy-shared-url",
            )),
        ],
        GpuTelemetryAccumulator::new(),
    );
    let body_clock = clock.clone();
    drive_gpu(clock, async move {
        sidecar.start().await.unwrap();
        sidecar.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(550_000_000).await;
        sidecar.on_phase_end(body_clock.now_ns());
        sidecar.finish().await.unwrap();
    });

    assert_eq!(terminal.continuous_starts(), vec![0]);
    assert_eq!(
        healthy.continuous_starts(),
        (0..=5).map(|tick| tick * INTERVAL_NS).collect::<Vec<_>>()
    );
    assert!(
        terminal
            .starts
            .borrow()
            .iter()
            .any(|(mode, _)| *mode == GpuScrapeMode::Boundary),
        "direct boundary scrapes retain their bypass semantics"
    );
    assert!(
        healthy
            .starts
            .borrow()
            .iter()
            .any(|(mode, _)| *mode == GpuScrapeMode::Boundary),
        "a terminal credential variant does not suppress the healthy variant's final boundary"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_stops_cadence_before_shutting_down_sources() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let source = Rc::new(FixtureSource {
                calls: Cell::new(0),
                shutdown_calls: Cell::new(0),
            });
            let sidecar = Rc::new(GpuTelemetrySidecar::new(
                Rc::new(SimClock::new()),
                1_000_000,
                0,
                vec![Rc::new(GpuTelemetryCollector::new(
                    source.clone(),
                    "fixture_collector",
                ))],
                GpuTelemetryAccumulator::new(),
            ));
            let run = GpuTelemetryRun {
                sidecar: sidecar.clone(),
                is_live_from_start: false,
            };

            sidecar.start().await.unwrap();
            tokio::task::yield_now().await;
            run.shutdown().await;

            assert!(sidecar.state.tasks.borrow().is_empty());
            assert_eq!(source.shutdown_calls.get(), 1);
        })
        .await;
}

#[test]
fn telemetry_row_preserves_native_local_source_identity() {
    let record = GpuTelemetryRecord {
        timestamp_ns: 42,
        endpoint_url: "amdsmi://localhost".to_string(),
        metadata: GpuMetadata {
            gpu_index: 0,
            gpu_uuid: "GPU-amd".to_string(),
            gpu_model_name: "MI300X".to_string(),
            pci_bus_id: Some("0000:41:00.0".to_string()),
            device: Some("amd0".to_string()),
            hostname: Some("localhost".to_string()),
            namespace: None,
            pod_name: None,
            platform: AMD_GPU_TELEMETRY_PLATFORM.to_string(),
        },
        metrics: BTreeMap::from([
            ("amd_energy_consumption".to_string(), 1.25),
            ("amd_throttle_status".to_string(), 1.0),
        ]),
    };
    let value = serde_json::to_value(TelemetryRow::from(&record)).unwrap();
    assert_eq!(value["telemetry_source_url"], "amdsmi://localhost");
    assert!(value.get("dcgm_url").is_none());
    assert_eq!(value["platform"], "amd");
    assert_eq!(value["pci_bus_id"], "0000:41:00.0");
    assert_eq!(value["telemetry_data"]["amd_energy_consumption"], 1.25);
    assert_eq!(value["telemetry_data"]["amd_throttle_status"], 1.0);
}

#[test]
fn telemetry_row_jsonl_includes_platform_and_normalized_metrics() {
    let metrics = BTreeMap::from([("nvidia_power_usage".to_string(), 250.0)]);
    let record = GpuTelemetryRecord {
        timestamp_ns: 42,
        endpoint_url: "http://dcgm/metrics".to_string(),
        metadata: GpuMetadata {
            gpu_index: 0,
            gpu_uuid: "GPU-a".to_string(),
            gpu_model_name: "H100".to_string(),
            pci_bus_id: None,
            device: None,
            hostname: Some("n1".to_string()),
            namespace: None,
            pod_name: None,
            platform: NVIDIA_GPU_TELEMETRY_PLATFORM.to_string(),
        },
        metrics,
    };
    let row = TelemetryRow::from(&record);
    let value = serde_json::to_value(&row).unwrap();
    assert_eq!(value["platform"], "nvidia");
    assert_eq!(value["telemetry_source_url"], "http://dcgm/metrics");
    assert_eq!(value["telemetry_data"]["nvidia_power_usage"], 250.0);
    assert!(value["telemetry_data"].get("gpu_power_usage").is_none());
}

#[test]
fn unavailable_native_source_warning_carries_the_refusal_text() {
    // A refused source fails closed, but the operator still has to learn why.
    // The AMD SMI ABI gate's message names the decoded library version, and
    // that text is the only thing that tells a reader which ROCm is installed.
    let error = GpuTelemetryError::Worker(
        "unsupported AMD SMI ABI 25.3.0, expected major 26 (ROCm 7.0-7.2)".to_string(),
    );
    let ((), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        warn_unavailable_native_source("amdsmi", &error)
    });
    assert!(
        logs.contains("unsupported AMD SMI ABI 25.3.0, expected major 26 (ROCm 7.0-7.2)"),
        "the refusal text must reach the operator: {logs}"
    );
    assert!(
        logs.contains("worker_failed"),
        "the stable code stays beside the message: {logs}"
    );
    assert!(
        logs.contains("amdsmi"),
        "the warning still names the source: {logs}"
    );
}

#[test]
fn unavailable_native_source_warning_never_prints_a_transport_message() {
    // `Transport` carries the fetcher's own message, which the report contract
    // treats as credential-bearing. Only initialization failures (Worker and
    // Protocol) may be printed verbatim.
    let error = GpuTelemetryError::Transport {
        message: "connect to http://user:secret@host:9400 failed".to_string(),
        kind: ErrorKind::Connect,
        cause: None,
    };
    let ((), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        warn_unavailable_native_source("amdsmi", &error)
    });
    assert!(
        !logs.contains("secret"),
        "a transport message must not be printed: {logs}"
    );
    assert!(
        logs.contains("transport_failed"),
        "the stable code is the fallback: {logs}"
    );
}

/// Boundary scrapes succeed; every cadence scrape fails with the same
/// transport error, the shape of a collector that is down mid-run.
struct FailingCadenceSource {
    inner: FixtureSource,
}

#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for FailingCadenceSource {
    fn endpoint_url(&self) -> &str {
        self.inner.endpoint_url()
    }

    async fn scrape(&self, mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        if mode == GpuScrapeMode::Continuous {
            return Err(GpuTelemetryError::Transport {
                message: "cadence scrape failed".to_string(),
                kind: ErrorKind::Connect,
                cause: None,
            });
        }
        self.inner.scrape(mode).await
    }
}

/// The oracle counts every collection error (`ErrorDetailsCount`) in the
/// telemetry `error_summary`; the retained status deduplicates a repeated
/// cadence failure to one entry with no occurrence count, so a source that
/// failed on every tick is indistinguishable from one that failed once.
#[test]
fn repeated_cadence_failures_retain_an_occurrence_count() {
    const INTERVAL_NS: i64 = 100_000_000;
    let clock = Rc::new(SimClock::new());
    let sidecar = GpuTelemetrySidecar::new(
        clock.clone(),
        INTERVAL_NS,
        0,
        vec![Rc::new(GpuTelemetryCollector::new(
            Rc::new(FailingCadenceSource {
                inner: FixtureSource {
                    calls: Cell::new(0),
                    shutdown_calls: Cell::new(0),
                },
            }),
            "failing-cadence",
        ))],
        GpuTelemetryAccumulator::new(),
    );
    let body_clock = clock.clone();
    let status = drive_gpu(clock, async move {
        sidecar.start().await.unwrap();
        sidecar.on_phase_start(body_clock.now_ns());
        body_clock.clone().sleep(550_000_000).await;
        sidecar.on_phase_end(body_clock.now_ns());
        sidecar.finish().await.unwrap();
        serde_json::to_value(&*sidecar.state.status.borrow()).unwrap()
    });

    let failures = status["failures"].as_array().expect("failures array");
    let cadence: Vec<_> = failures
        .iter()
        .filter(|failure| failure["stage"] == "cadence")
        .collect();
    assert_eq!(
        cadence.len(),
        1,
        "one distinct cadence failure expected: {failures:?}"
    );
    // Cadence ticks at 0, 100, ..., 500 ms all failed (6 attempts).
    assert!(
        cadence[0]["count"].as_u64().is_some_and(|count| count >= 5),
        "a failure repeated on every cadence tick must carry its occurrence count: {:?}",
        cadence[0]
    );
}
