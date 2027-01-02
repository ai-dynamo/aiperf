// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profiling-phase GPU telemetry composition for the single-run process.
//!
//! The phase driver supplies the hard barriers. This module forces a counter
//! scrape from every configured source (DCGM, NVML, or AMD-SMI) before
//! issuance, samples gauges on the injected Clock, forces the closing counter
//! scrape after all returns, and joins the resulting efficiency values into the
//! same native-v2 report as request metrics. The leaf crate
//! [`aiperf_results::gpu_telemetry`] owns the telemetry vocabulary — import it directly.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::model::metrics::ExportContext;
use aiperf_core::model::report::oracle_log::telemetry::DcgmTelemetryStatus;
use aiperf_core::model::report::oracle_log::telemetry::GpuTelemetrySourceUnreachable;
use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::units::Unit;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
#[cfg(feature = "amdsmi")]
use aiperf_results::gpu_telemetry::amdsmi::AmdSmiTelemetrySource;
#[cfg(feature = "nvml")]
use aiperf_results::gpu_telemetry::nvml::NvmlTelemetrySource;
use aiperf_results::gpu_telemetry::source::{redact_endpoint_url, redacted_dcgm_endpoint};
use aiperf_results::server_metrics::HttpMetricsFetcher;
use aiperf_results::server_metrics::MetricsFetcher;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use tokio::sync::Notify;
use tokio::task::{JoinError, JoinHandle};
use {
    crate::kernel::telemetry_writer::FlushPolicy, crate::kernel::telemetry_writer::JsonlStream,
    crate::kernel::telemetry_writer::flush_and_sync_data,
    crate::kernel::telemetry_writer::open_truncated_writer,
};
use {
    aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    aiperf_core::model::distributed::WorkerGroupPartition,
};
#[allow(unused_imports)]
use {
    aiperf_results::gpu_telemetry::AMD_GPU_TELEMETRY_PLATFORM,
    aiperf_results::gpu_telemetry::DcgmPrometheusDecoder,
    aiperf_results::gpu_telemetry::DcgmTelemetrySource,
    aiperf_results::gpu_telemetry::EnergyEfficiencyInputs,
    aiperf_results::gpu_telemetry::GpuBoundarySnapshot, aiperf_results::gpu_telemetry::GpuMetadata,
    aiperf_results::gpu_telemetry::GpuMetricKind, aiperf_results::gpu_telemetry::GpuPhaseBoundary,
    aiperf_results::gpu_telemetry::GpuScrape, aiperf_results::gpu_telemetry::GpuScrapeMode,
    aiperf_results::gpu_telemetry::GpuTelemetryAccumulator,
    aiperf_results::gpu_telemetry::GpuTelemetryCollector,
    aiperf_results::gpu_telemetry::GpuTelemetryError,
    aiperf_results::gpu_telemetry::GpuTelemetryRecord,
    aiperf_results::gpu_telemetry::GpuTelemetrySource,
    aiperf_results::gpu_telemetry::GpuTelemetrySummary,
    aiperf_results::gpu_telemetry::NVIDIA_GPU_TELEMETRY_PLATFORM,
    aiperf_results::gpu_telemetry::RuntimeGpuMetricSpec,
    aiperf_results::gpu_telemetry::load_custom_dcgm_metrics,
};
use {
    aiperf_results::gpu_telemetry::accumulator::DEFAULT_FINAL_SCRAPE_GRACE_NS,
    aiperf_results::gpu_telemetry::accumulator::FINAL_SCRAPE_GRACE_ENV,
    aiperf_results::gpu_telemetry::accumulator::MAX_FINAL_SCRAPE_GRACE_NS,
};

use {
    aiperf_core::protocol::protocol_dto::GpuTelemetrySourceSpec,
    aiperf_core::protocol::protocol_dto::GpuTelemetrySpec,
    aiperf_core::protocol::protocol_dto::GpuTelemetryUnitSpec,
};

fn parse_final_scrape_grace_ns(raw: Option<&OsStr>) -> Result<i64> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_FINAL_SCRAPE_GRACE_NS);
    };
    let grace_ns = raw
        .to_str()
        .and_then(|value| value.parse::<i64>().ok())
        .context("AIPERF_GPU_FINAL_SCRAPE_GRACE_NS must be an integer nanosecond value")?;
    ensure!(
        (0..=MAX_FINAL_SCRAPE_GRACE_NS).contains(&grace_ns),
        "AIPERF_GPU_FINAL_SCRAPE_GRACE_NS must be between 0 and {MAX_FINAL_SCRAPE_GRACE_NS}"
    );
    Ok(grace_ns)
}

async fn configure_collectors(
    candidates: Vec<Rc<GpuTelemetryCollector>>,
    default_collectors: &BTreeSet<String>,
    status: &mut ReportGpuTelemetryStatus,
) -> Vec<Rc<GpuTelemetryCollector>> {
    let mut reachable = Vec::new();
    let mut unreachable_defaults = BTreeMap::<String, usize>::new();
    for collector in candidates {
        let source = redact_endpoint_url(collector.endpoint_url());
        let is_default = default_collectors.contains(collector.collector_id());
        if is_default {
            status.implicit_dcgm_endpoints.push(source.clone());
        }
        let (probe_code, probe_detail) = match collector.probe_reachability().await {
            Ok(true) => {
                status.endpoints_reachable.push(source);
                reachable.push(collector);
                continue;
            }
            Ok(false) => ("source_unavailable", "source_unavailable".to_string()),
            Err(error) => (
                error.reason_code(),
                error.redacted_detail(collector.endpoint_url()),
            ),
        };
        if is_default {
            *unreachable_defaults.entry(source.clone()).or_default() += 1;
            status.implicit_dcgm_unreachable.push(source.clone());
        } else {
            status.record_failure(ReportGpuTelemetryFailure::once(
                source.clone(),
                "configure",
                probe_detail.clone(),
            ));
        }
        // The oracle's per-source warning; the probe detail stays bounded by
        // the same source-aware redaction as the report status.
        aiperf_core::oracle_log!(GpuTelemetrySourceUnreachable {
            source: &oracle_source_display(&source),
        });
        tracing::debug!(collector_id = collector.collector_id(), source = %source, reason = probe_code, error = %probe_detail, "GPU telemetry source unavailable at configuration");
        if let Err(error) = collector.shutdown().await {
            let detail = error.redacted_detail(collector.endpoint_url());
            status.record_failure(ReportGpuTelemetryFailure::once(
                source.clone(),
                "shutdown",
                detail.clone(),
            ));
            tracing::warn!(source = %source, reason = error.reason_code(), error = %detail, "GPU telemetry source shutdown failed");
        }
    }
    // Preserve the authored source order. Remove only implicit defaults whose
    // configure probe failed, keeping their retained-configured occurrence
    // metadata aligned. Local collectors whose initialization failed remain
    // configured, and an authored default URL is retained with its configure
    // error even when its text matches a default.
    let implicit_endpoints = &mut status.implicit_dcgm_endpoints;
    status.endpoints_configured.retain(|endpoint| {
        let Some(misses) = unreachable_defaults.get_mut(endpoint.as_str()) else {
            return true;
        };
        if *misses == 0 {
            return true;
        }
        let Some(implicit_index) = implicit_endpoints
            .iter()
            .position(|candidate| candidate == endpoint)
        else {
            // The implicit occurrence was already removed; this is authored.
            return true;
        };
        implicit_endpoints.remove(implicit_index);
        *misses -= 1;
        false
    });
    status.enabled = !reachable.is_empty();
    status.reason = (!status.enabled).then(|| "no telemetry sources reachable".to_string());
    tracing::debug!(
        configured = status.endpoints_configured.len(),
        reachable = status.endpoints_reachable.len(),
        enabled = status.enabled,
        "GPU telemetry configured"
    );
    // The oracle controller's telemetry status line.
    aiperf_core::oracle_log!(match &status.reason {
        Some(reason) => DcgmTelemetryStatus::Skipped {
            reason: Some(reason.as_str()),
        },
        None => DcgmTelemetryStatus::Enabled {
            reachable: status.endpoints_reachable.len(),
            configured: displayed_configured_count(status),
        },
    });
    reachable
}

/// The text an initialization failure may show the operator.
///
/// A refused source fails closed, but the reason code alone (`worker_failed`)
/// does not tell anyone what to fix — the AMD SMI ABI gate's message names the
/// decoded library version, and that is the whole point of the gate. `spawn`
/// returns only [`GpuTelemetryError::Worker`] or
/// [`GpuTelemetryError::Protocol`] errors, which describe the local vendor
/// library and never embed a scrape URL; every other variant falls back to the
/// stable code, because [`GpuTelemetryError::Transport`] carries the fetcher's
/// own message and the report contract treats raw source errors as
/// credential-bearing.
#[cfg(any(test, feature = "nvml", feature = "amdsmi"))]
fn init_failure_detail(error: &GpuTelemetryError) -> &str {
    match error {
        GpuTelemetryError::Worker(message) | GpuTelemetryError::Protocol(message) => message,
        other => other.reason_code(),
    }
}

/// Labels a native source that failed to initialize, including the refusal
/// text, before it is dropped from the collector set.
#[cfg(any(test, feature = "nvml", feature = "amdsmi"))]
fn warn_unavailable_native_source(collector: &'static str, error: &GpuTelemetryError) {
    tracing::warn!(
        reason = error.reason_code(),
        error = init_failure_detail(error),
        collector,
        "GPU telemetry skipped unavailable native source"
    );
}

/// A redacted source identity in the oracle's warning spelling. Ordinary DCGM
/// sources already carry their full redacted metrics URL. The native ordinal
/// fallback still renders as an origin-level `/metrics` warning, never as the
/// ambiguous authored path that selected the fallback.
fn oracle_source_display(redacted: &str) -> String {
    let Some((origin, _)) = redacted.split_once("#gpu-source-") else {
        return redacted.to_owned();
    };
    if origin.starts_with("http://") || origin.starts_with("https://") {
        format!("{origin}/metrics")
    } else {
        origin.to_owned()
    }
}

/// Oracle collector IDs use the redacted URL and an occurrence suffix. Record
/// identity deliberately does not include this suffix: two credential-only
/// variants still group by their shared redacted URL and GPU UUID.
fn dcgm_collector_id(redacted_url: &str, occurrence: usize) -> String {
    let base = format!("collector_{}", redacted_url.replace([':', '/'], "_"));
    if occurrence == 0 {
        base
    } else {
        format!("{base}_{occurrence}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DcgmSourcePlan {
    assignment_index: usize,
    collector_id: String,
}

fn next_dcgm_collector_id(occurrences: &mut BTreeMap<String, usize>, redacted_url: &str) -> String {
    let base = dcgm_collector_id(redacted_url, 0);
    let occurrence = occurrences.entry(base.clone()).or_default();
    let current = *occurrence;
    *occurrence += 1;
    dcgm_collector_id(redacted_url, current)
}

/// Assign every redacted-URL collision class to one worker group before
/// partitioning, and allocate collector suffixes in global authoring order.
/// Public records can then share redacted URL+GPU UUID without becoming a
/// cross-partition duplicate-owner error.
fn plan_dcgm_sources(sources: &[GpuTelemetrySourceSpec]) -> Vec<Option<DcgmSourcePlan>> {
    let mut collision_assignments = BTreeMap::<String, usize>::new();
    let mut collector_id_occurrences = BTreeMap::new();
    sources
        .iter()
        .enumerate()
        .map(|(source_index, source)| match source {
            GpuTelemetrySourceSpec::Dcgm { url, .. } => {
                let redacted = redacted_dcgm_endpoint(url, source_index);
                let assignment_index = *collision_assignments
                    .entry(redacted.clone())
                    .or_insert(source_index);
                let collector_id = next_dcgm_collector_id(&mut collector_id_occurrences, &redacted);
                Some(DcgmSourcePlan {
                    assignment_index,
                    collector_id,
                })
            }
            GpuTelemetrySourceSpec::Nvml {} | GpuTelemetrySourceSpec::AmdSmi {} => None,
        })
        .collect()
}

/// The configured-endpoint count the oracle displays
/// (`_compute_endpoints_for_display`). The configure projection already keeps
/// authored sources and only reachable implicit defaults.
fn displayed_configured_count(status: &ReportGpuTelemetryStatus) -> usize {
    status.endpoints_configured.len()
}

/// Build the shared DCGM scrape policy. The request budget and metrics read-gap
/// budget are independent, matching the oracle's separate manager and sock_read
/// deadlines.
fn dcgm_http_client_config(request_timeout_ns: i64, scrape_read_timeout_ns: i64) -> ClientConfig {
    ClientConfig {
        connect_timeout_ns: Some(request_timeout_ns),
        request_timeout_ns: Some(request_timeout_ns),
        response_head_timeout_ns: None,
        head_idle_timeout_ns: Some(scrape_read_timeout_ns),
        total_timeout_ns: None,
        read_idle_timeout_ns: Some(scrape_read_timeout_ns),
        // The oracle's DCGM collector shares the server-metrics session mixin,
        // built with `trust_env=AioHttpDefaults.TRUST_ENV`
        // (`base_metrics_collector_mixin.py`), so `AIPERF_HTTP_TRUST_ENV=true`
        // routes each GPU-telemetry scrape through the ambient proxy (loopback
        // excluded). The default stays direct.
        proxy_from_env: aiperf_core::env::http_trust_env(),
        ..ClientConfig::default()
    }
}

/// Run-owned GPU telemetry state and its profiling-phase sidecar.
pub struct GpuTelemetryRun {
    sidecar: Rc<GpuTelemetrySidecar>,
    is_live_from_start: bool,
}

impl GpuTelemetryRun {
    /// Build the configured sources: DCGM scrapers share one Clock-injected
    /// control transport, while the URL-less NVML/AMD-SMI collectors each spawn a
    /// local source. A local source that fails to spawn is warned about and
    /// dropped rather than failing the run, so the collector set can end up
    /// smaller than the authored source list (an empty set leaves telemetry
    /// silent).
    pub async fn new(spec: &GpuTelemetrySpec, clock: Rc<dyn Clock>) -> Result<Self> {
        ensure!(
            spec.collection_interval_ns > 0,
            "GPU telemetry collection_interval_ns must be positive"
        );
        ensure!(
            spec.request_timeout_ns > 0,
            "GPU telemetry request_timeout_ns must be positive"
        );
        ensure!(
            !spec.sources.is_empty(),
            "GPU telemetry requires at least one source"
        );
        for source in &spec.sources {
            match source {
                GpuTelemetrySourceSpec::Dcgm { url, .. } => {
                    ensure!(!url.trim().is_empty(), "DCGM telemetry URL cannot be empty");
                }
                // The local collectors are URL-less by construction, so there is
                // nothing to check beyond their strict decode.
                GpuTelemetrySourceSpec::Nvml {} | GpuTelemetrySourceSpec::AmdSmi {} => {}
            }
        }

        let final_scrape_grace_ns = parse_final_scrape_grace_ns(
            aiperf_core::env::read_raw_os(FINAL_SCRAPE_GRACE_ENV).as_deref(),
        )?;

        // Custom metric files fail closed before any source process starts.
        let loaded_custom = match &spec.metrics_file {
            Some(path) => Some(load_custom_dcgm_metrics(path)?),
            None => None,
        };

        // Validate the complete catalog before supervising source processes.
        let accumulator = if let Some(loaded) = &loaded_custom {
            GpuTelemetryAccumulator::new()
                .with_additional_metric_specs(loaded.specs.iter().cloned())?
        } else {
            GpuTelemetryAccumulator::new().with_additional_metric_specs(
                spec.custom_metrics
                    .iter()
                    .map(|metric| RuntimeGpuMetricSpec {
                        name: metric.name.clone(),
                        header: metric.header.clone(),
                        unit: native_unit(metric.unit),
                        kind: GpuMetricKind::Gauge,
                    }),
            )?
        };

        let scrape_read_timeout_ns =
            aiperf_core::transport_http_wire::config::defaults::metrics_scrape_read_timeout_from_env()?;
        let transport = Rc::new(HttpTransport::new(
            clock.clone(),
            dcgm_http_client_config(spec.request_timeout_ns, scrape_read_timeout_ns)
                .with_environment()?,
        ));
        let fetcher: Rc<dyn MetricsFetcher> = Rc::new(HttpMetricsFetcher::new(transport));
        let mut collectors = Vec::with_capacity(spec.sources.len());
        let mut default_collectors = BTreeSet::new();
        let source_plans = plan_dcgm_sources(&spec.sources);
        let mut status = ReportGpuTelemetryStatus::default();
        let partition = ModuloWorkerGroupPartition::from_env().unwrap_or_default();
        #[cfg(any(feature = "nvml", feature = "amdsmi"))]
        let cross_host = crate::kernel::worker_group_launcher::is_cross_host_launcher();
        for (source_index, source) in spec.sources.iter().enumerate() {
            let assignment_index = source_plans[source_index]
                .as_ref()
                .map_or(source_index, |plan| plan.assignment_index);
            if !owns_gpu_source(source, assignment_index, partition) {
                continue;
            }
            match source {
                GpuTelemetrySourceSpec::Dcgm { url, is_default } => {
                    let source = match &loaded_custom {
                        Some(loaded) => Rc::new(DcgmTelemetrySource::with_decoder(
                            clock.clone(),
                            fetcher.clone(),
                            url.clone(),
                            source_index,
                            Rc::new(DcgmPrometheusDecoder::with_custom_fields(
                                loaded.decoder_fields.clone(),
                            )),
                        )),
                        None => Rc::new(DcgmTelemetrySource::new(
                            clock.clone(),
                            fetcher.clone(),
                            url.clone(),
                            source_index,
                        )),
                    };
                    let redacted_url = redact_endpoint_url(source.endpoint_url());
                    let Some(plan) = &source_plans[source_index] else {
                        anyhow::bail!("missing DCGM source plan for authoring index {source_index}")
                    };
                    status.endpoints_configured.push(redacted_url);
                    if *is_default {
                        default_collectors.insert(plan.collector_id.clone());
                    }
                    collectors.push(Rc::new(GpuTelemetryCollector::new(
                        source,
                        plan.collector_id.clone(),
                    )));
                }
                GpuTelemetrySourceSpec::Nvml {} => {
                    status
                        .endpoints_configured
                        .push("pynvml://localhost".to_string());
                    #[cfg(feature = "nvml")]
                    match NvmlTelemetrySource::spawn(clock.clone(), spec.request_timeout_ns).await {
                        Ok(source) => collectors.push(Rc::new(GpuTelemetryCollector::new(
                            partition_local_gpu_source(Rc::new(source), partition, cross_host),
                            "pynvml_collector",
                        ))),
                        Err(error) => {
                            status.record_failure(ReportGpuTelemetryFailure::once(
                                "pynvml://localhost",
                                "initialize",
                                "source_unavailable",
                            ));
                            warn_unavailable_native_source("pynvml", &error);
                        }
                    }
                    #[cfg(not(feature = "nvml"))]
                    anyhow::bail!(
                        "GPU telemetry source `nvml` selected but this binary was built without the `nvml` feature"
                    );
                }
                GpuTelemetrySourceSpec::AmdSmi {} => {
                    status
                        .endpoints_configured
                        .push("amdsmi://localhost".to_string());
                    #[cfg(feature = "amdsmi")]
                    match AmdSmiTelemetrySource::spawn(clock.clone(), spec.request_timeout_ns).await
                    {
                        Ok(source) => collectors.push(Rc::new(GpuTelemetryCollector::new(
                            partition_local_gpu_source(Rc::new(source), partition, cross_host),
                            "amdsmi_collector",
                        ))),
                        Err(error) => {
                            status.record_failure(ReportGpuTelemetryFailure::once(
                                "amdsmi://localhost",
                                "initialize",
                                "source_unavailable",
                            ));
                            warn_unavailable_native_source("amdsmi", &error);
                        }
                    }
                    #[cfg(not(feature = "amdsmi"))]
                    anyhow::bail!(
                        "GPU telemetry source `amdsmi` selected but this binary was built without the `amdsmi` feature"
                    );
                }
            }
        }
        let collectors = configure_collectors(collectors, &default_collectors, &mut status).await;
        let sidecar = Rc::new(GpuTelemetrySidecar::new(
            clock,
            spec.collection_interval_ns,
            final_scrape_grace_ns,
            collectors,
            accumulator,
        ));
        *sidecar.state.status.borrow_mut() = status;
        Ok(Self {
            sidecar,
            is_live_from_start: spec.live_from_start,
        })
    }

    /// Build a source-free lifecycle fixture without opening a telemetry
    /// endpoint. This exercises ownership and boundary policy, not collection.
    #[cfg(any(test, feature = "test-util"))]
    pub fn empty_for_test(clock: Rc<dyn Clock>) -> Result<Self> {
        let accumulator = GpuTelemetryAccumulator::new().with_additional_metric_specs(Vec::new())?;
        Ok(Self::from_accumulator_for_test(clock, accumulator, 0))
    }

    /// Build a source-free run over retained samples and a measured boundary.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_accumulator_for_test(
        clock: Rc<dyn Clock>,
        accumulator: GpuTelemetryAccumulator,
        final_scrape_grace_ns: i64,
    ) -> Self {
        Self {
            sidecar: Rc::new(GpuTelemetrySidecar::new(
                clock,
                1_000_000_000,
                final_scrape_grace_ns,
                Vec::new(),
                accumulator,
            )),
            is_live_from_start: false,
        }
    }

    /// Whether this run publishes live GPU telemetry from the start of
    /// collection (`realtime_dashboard` mode or a dashboard UI).
    pub fn is_live_from_start(&self) -> bool {
        self.is_live_from_start
    }

    /// Publish live `gpu_telemetry` events through `publisher` whenever its
    /// switch is on, at most once per its live interval.
    pub fn attach_live(&self, publisher: GpuLivePublisher) {
        *self.sidecar.state.live.borrow_mut() = Some(publisher);
    }

    /// Returns the object-safe phase lifecycle adapter.
    pub fn sidecar(&self) -> Rc<dyn ScheduledPhaseSidecar> {
        self.sidecar.clone()
    }

    /// Returns a lifecycle adapter for a whole run, not an individual phase.
    /// Its retained boundary must never be joined to phase-indexed inference metrics.
    pub fn run_window_sidecar(&self) -> Rc<dyn ScheduledPhaseSidecar> {
        self.sidecar.state.is_run_window.set(true);
        self.sidecar()
    }

    /// Computes native scalar joins and labeled per-GPU series in the inference export window.
    pub fn summarize(
        &self,
        context: &ExportContext,
        inputs: &EnergyEfficiencyInputs,
    ) -> GpuTelemetrySummary {
        let accumulator = self.sidecar.state.accumulator.borrow();
        if self.sidecar.state.is_run_window.get() {
            accumulator.summarize(context, inputs)
        } else {
            accumulator.summarize_with_retained_gauges(context, inputs)
        }
    }

    /// Summarize one completed phase using its own retained barriers.
    pub fn summarize_phase(
        &self,
        phase_index: usize,
        inputs: &EnergyEfficiencyInputs,
    ) -> Option<GpuTelemetrySummary> {
        if self.sidecar.state.is_run_window.get() {
            return None;
        }
        let boundaries = self.sidecar.state.phase_boundaries.borrow();
        let boundary = boundaries.get(phase_index)?.as_ref()?;
        Some(
            self.sidecar
                .state
                .accumulator
                .borrow()
                .summarize_phase(boundary, inputs),
        )
    }

    /// The raw per-device state a distributed worker group ships across the
    /// wire boundary (`union_by_device_key`) so the controller can dedupe
    /// devices two worker groups both scraped rather than double-counting an
    /// already-rolled-up scalar.
    #[cfg(any(feature = "distributed", test))]
    pub fn wire_state(
        &self,
        run_origin_ns: i64,
    ) -> Result<aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState> {
        let mut wire = self.sidecar.wire_state();
        wire.set_status(self.status());
        wire.relative_to(run_origin_ns)
            .context("rebasing GPU telemetry partition timeline")
    }

    /// Project measured callbacks, not successful request timestamps, onto UTC.
    pub fn phase_span_utc_ns(
        &self,
        anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    ) -> Result<Option<(i64, i64)>> {
        let Some(anchor) = anchor else {
            return Ok(None);
        };
        let retained = self.sidecar.state.boundary.borrow();
        let Some(boundary) = retained.as_ref() else {
            return Ok(None);
        };
        Ok(Some((
            anchor.utc_ns_at(boundary.start.timestamp_ns)?,
            anchor.utc_ns_at(boundary.end.timestamp_ns)?,
        )))
    }

    /// Returns redacted source availability even when no samples were collected.
    pub fn status(&self) -> ReportGpuTelemetryStatus {
        self.sidecar.state.status.borrow().clone()
    }

    /// Project JSONL row timestamps onto UTC epoch nanoseconds with the run's
    /// anchor. Call before collection starts so streamed and final rows agree.
    pub fn set_utc_anchor(&self, anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>) {
        self.sidecar.state.utc_anchor.set(anchor);
    }

    /// Writes every retained scrape record in the established JSONL shape.
    pub fn write_records_jsonl(&self, path: &Path) -> Result<()> {
        self.sidecar.write_records_jsonl(path)
    }

    /// Start collection-time JSONL durability after the artifact root exists.
    pub fn activate_jsonl_stream(&self, path: &Path) {
        self.sidecar.activate_jsonl_stream(path);
    }

    /// Flush and close the collection-time writer before canonical final export.
    pub async fn finish_jsonl_stream(&self) {
        self.sidecar.finish_jsonl_stream().await;
    }

    /// Gracefully stop supervised sources when execution ends before a phase
    /// can own their normal `finish` barrier.
    pub async fn shutdown(&self) {
        self.sidecar.state.stop_cadence().await;
        self.sidecar.state.shutdown_sources().await;
        self.sidecar.finish_jsonl_stream().await;
    }
}

fn owns_gpu_source(
    source: &GpuTelemetrySourceSpec,
    source_index: usize,
    partition: ModuloWorkerGroupPartition,
) -> bool {
    match source {
        GpuTelemetrySourceSpec::Dcgm { .. } => partition.owns(source_index as u64),
        GpuTelemetrySourceSpec::Nvml {} | GpuTelemetrySourceSpec::AmdSmi {} => true,
    }
}

#[cfg(any(feature = "nvml", feature = "amdsmi"))]
fn partition_local_gpu_source(
    source: Rc<dyn GpuTelemetrySource>,
    partition: ModuloWorkerGroupPartition,
    cross_host: bool,
) -> Rc<dyn GpuTelemetrySource> {
    if cross_host || partition.worker_group_count() == 1 {
        source
    } else {
        Rc::new(PartitionedLocalGpuSource { source, partition })
    }
}

#[cfg(any(feature = "nvml", feature = "amdsmi"))]
struct PartitionedLocalGpuSource {
    source: Rc<dyn GpuTelemetrySource>,
    partition: ModuloWorkerGroupPartition,
}

#[cfg(any(feature = "nvml", feature = "amdsmi"))]
#[async_trait::async_trait(?Send)]
impl GpuTelemetrySource for PartitionedLocalGpuSource {
    fn endpoint_url(&self) -> &str {
        self.source.endpoint_url()
    }

    async fn scrape(&self, mode: GpuScrapeMode) -> Result<Option<GpuScrape>, GpuTelemetryError> {
        self.source
            .scrape(mode)
            .await
            .map(|scrape| scrape.map(|scrape| filter_local_gpu_scrape(scrape, self.partition)))
    }

    async fn shutdown(&self) -> Result<(), GpuTelemetryError> {
        self.source.shutdown().await
    }
}

#[cfg(any(test, feature = "nvml", feature = "amdsmi"))]
fn filter_local_gpu_scrape(
    mut scrape: GpuScrape,
    partition: ModuloWorkerGroupPartition,
) -> GpuScrape {
    scrape.records.retain(|record| {
        u64::try_from(record.metadata.gpu_index)
            .ok()
            .is_some_and(|gpu_index| partition.owns(gpu_index))
    });
    scrape
}

struct GpuTelemetrySidecar {
    state: Rc<GpuTelemetryState>,
}

struct GpuTelemetryState {
    clock: Rc<dyn Clock>,
    collection_interval_ns: i64,
    final_scrape_grace_ns: i64,
    candidates: Vec<Rc<GpuTelemetryCollector>>,
    terminal_sources: RefCell<BTreeSet<String>>,
    active: RefCell<Vec<Rc<GpuTelemetryCollector>>>,
    accumulator: Rc<RefCell<GpuTelemetryAccumulator>>,
    start_snapshots: RefCell<Vec<GpuBoundarySnapshot>>,
    boundary: RefCell<Option<GpuPhaseBoundary>>,
    phase_boundaries: RefCell<Vec<Option<GpuPhaseBoundary>>>,
    is_run_window: Cell<bool>,
    phase_start_ns: Cell<Option<i64>>,
    /// The run's UTC anchor; JSONL rows carry wall-clock epoch nanoseconds.
    utc_anchor: Cell<Option<aiperf_core::clock::UtcMonotonicAnchor>>,
    /// Phases this sidecar has seen start, the ordinal retained failures cite.
    phases_started: Cell<usize>,
    phase_end_ns: Cell<Option<i64>>,
    opening_scrape_ns: Cell<Option<i64>>,
    closing_scrape_ns: Cell<Option<i64>>,
    stop: Rc<Notify>,
    stopping: Cell<bool>,
    tasks: RefCell<Vec<JoinHandle<()>>>,
    started: Cell<bool>,
    finished: Cell<bool>,
    sources_shutdown: Cell<bool>,
    jsonl_stream: RefCell<Option<JsonlStream>>,
    status: RefCell<ReportGpuTelemetryStatus>,
    live: RefCell<Option<GpuLivePublisher>>,
}

impl GpuTelemetrySidecar {
    fn new(
        clock: Rc<dyn Clock>,
        collection_interval_ns: i64,
        final_scrape_grace_ns: i64,
        candidates: Vec<Rc<GpuTelemetryCollector>>,
        accumulator: GpuTelemetryAccumulator,
    ) -> Self {
        Self {
            state: Rc::new(GpuTelemetryState {
                clock,
                collection_interval_ns,
                final_scrape_grace_ns,
                candidates,
                terminal_sources: RefCell::new(BTreeSet::new()),
                active: RefCell::new(Vec::new()),
                accumulator: Rc::new(RefCell::new(accumulator)),
                start_snapshots: RefCell::new(Vec::new()),
                boundary: RefCell::new(None),
                phase_boundaries: RefCell::new(Vec::new()),
                is_run_window: Cell::new(false),
                phase_start_ns: Cell::new(None),
                phases_started: Cell::new(0),
                utc_anchor: Cell::new(None),
                phase_end_ns: Cell::new(None),
                opening_scrape_ns: Cell::new(None),
                closing_scrape_ns: Cell::new(None),
                stop: Rc::new(Notify::new()),
                stopping: Cell::new(false),
                tasks: RefCell::new(Vec::new()),
                started: Cell::new(false),
                finished: Cell::new(false),
                sources_shutdown: Cell::new(false),
                jsonl_stream: RefCell::new(None),
                status: RefCell::new(ReportGpuTelemetryStatus::default()),
                live: RefCell::new(None),
            }),
        }
    }

    fn activate_jsonl_stream(&self, path: &Path) {
        if self.state.jsonl_stream.borrow().is_some() {
            return;
        }
        *self.state.jsonl_stream.borrow_mut() = Some(JsonlStream::spawn(
            path.to_path_buf(),
            self.state.clock.clone(),
            FlushPolicy::for_collection_interval(self.state.collection_interval_ns),
        ));
    }

    async fn finish_jsonl_stream(&self) {
        let stream = self.state.jsonl_stream.borrow_mut().take();
        if let Some(mut stream) = stream {
            stream.finish().await;
        }
    }

    #[cfg(any(feature = "distributed", test))]
    fn wire_state(&self) -> aiperf_results::gpu_telemetry::accumulator::GpuTelemetryWireState {
        self.state.accumulator.borrow().wire_state()
    }

    fn write_records_jsonl(&self, path: &Path) -> Result<()> {
        let mut writer = open_truncated_writer(path)
            .with_context(|| format!("creating GPU telemetry export {}", path.display()))?;
        write_telemetry_rows(
            &mut writer,
            self.state.accumulator.borrow().records().iter(),
            path,
            self.state.utc_anchor.get(),
        )?;
        flush_and_sync_data(&mut writer)
            .with_context(|| format!("syncing GPU telemetry export {}", path.display()))
    }
}

impl ScheduledPhaseSidecar for GpuTelemetrySidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let state = self.state.clone();
        Box::pin(async move { state.start().await })
    }

    fn on_phase_start(&self, timestamp_ns: i64) {
        self.state.phase_start_ns.set(Some(timestamp_ns));
        self.state
            .phases_started
            .set(self.state.phases_started.get() + 1);
    }

    fn on_phase_end(&self, timestamp_ns: i64) {
        self.state.phase_end_ns.set(Some(timestamp_ns));
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let state = self.state.clone();
        Box::pin(async move { state.finish().await })
    }
}

impl GpuTelemetryState {
    async fn start(self: &Rc<Self>) -> Result<()> {
        if self.started.get() && !self.finished.get() {
            return Ok(());
        }
        self.started.set(true);
        self.finished.set(false);
        self.stopping.set(false);
        *self.boundary.borrow_mut() = None;
        self.closing_scrape_ns.set(None);

        let mut active = Vec::new();
        let mut snapshots = Vec::new();
        let mut opening_scrape_ns = None;
        for collector in &self.candidates {
            if self
                .terminal_sources
                .borrow()
                .contains(collector.collector_id())
            {
                continue;
            }
            match collector.collect_boundary().await {
                Ok((scrape, snapshot)) => {
                    opening_scrape_ns = Some(
                        opening_scrape_ns.map_or(scrape.timestamp_ns, |current: i64| {
                            current.min(scrape.timestamp_ns)
                        }),
                    );
                    GpuTelemetryCollector::ingest_scrape(
                        &scrape,
                        &mut self.accumulator.borrow_mut(),
                    );
                    self.emit_scrape(&scrape).await;
                    snapshots.push(snapshot);
                }
                Err(error) => {
                    let detail = error.redacted_detail(collector.endpoint_url());
                    self.record_failure(collector.endpoint_url(), "baseline", &detail);
                    tracing::warn!(
                        source = %redact_endpoint_url(collector.endpoint_url()),
                        reason = error.reason_code(),
                        terminal = error.is_terminal(),
                        error = %detail,
                        "GPU telemetry baseline scrape failed"
                    );
                    if error.is_terminal() {
                        self.terminal_sources
                            .borrow_mut()
                            .insert(collector.collector_id().to_owned());
                        continue;
                    }
                }
            }
            active.push(collector.clone());
        }
        *self.active.borrow_mut() = active;
        *self.start_snapshots.borrow_mut() = snapshots;
        self.opening_scrape_ns.set(opening_scrape_ns);
        if self.active.borrow().is_empty() {
            return Ok(());
        }

        *self.tasks.borrow_mut() = self
            .active
            .borrow()
            .iter()
            .map(|collector| {
                let state = self.clone();
                let collector = collector.clone();
                tokio::task::spawn_local(async move {
                    state.collector_cadence(collector).await;
                })
            })
            .collect();
        Ok(())
    }

    /// Drive one collector at fixed tick spacing, skipping a tick while its
    /// previous periodic scrape is unfinished. Other collectors and direct
    /// boundary scrapes are independent of this guard.
    async fn collector_cadence(self: Rc<Self>, collector: Rc<GpuTelemetryCollector>) {
        let mut in_flight: Option<JoinHandle<bool>> = None;
        let mut next_tick_ns = self.clock.now_ns();
        loop {
            let stopped = self.stop.notified();
            tokio::pin!(stopped);
            stopped.as_mut().enable();
            if self.stopping.get() {
                break;
            }
            if in_flight.as_ref().is_some_and(|task| task.is_finished())
                && let Some(task) = in_flight.take()
                && !self.observe_periodic_result(task.await)
            {
                break;
            }
            let tick_ns = next_tick_ns;
            if in_flight.is_none() {
                let state = self.clone();
                let collector = collector.clone();
                in_flight = Some(tokio::task::spawn_local(async move {
                    let continue_cadence = state.collect_periodic(&collector).await;
                    state.publish_live();
                    continue_cadence
                }));
            }
            let remaining_ns = tick_ns
                .saturating_add(self.collection_interval_ns)
                .saturating_sub(self.clock.now_ns())
                .max(0);
            let sleep = self.clock.clone().sleep(remaining_ns);
            tokio::pin!(sleep);
            tokio::select! {
                biased;
                () = &mut stopped => break,
                () = &mut sleep => {}
            }
            next_tick_ns = next_tick_ns.saturating_add(self.collection_interval_ns);
        }
        if let Some(task) = in_flight {
            // The vendor worker treats a dropped reply as fatal. Let the bounded
            // in-flight scrape finish instead of aborting its reply channel.
            self.observe_periodic_result(task.await);
        }
    }

    fn observe_periodic_result(&self, result: Result<bool, JoinError>) -> bool {
        match result {
            Ok(continue_cadence) => continue_cadence,
            Err(error) => {
                if !(self.stopping.get() && error.is_cancelled()) {
                    self.record_failure("<cadence task>", "cadence", "task_failed");
                    tracing::warn!(%error, "GPU telemetry periodic scrape task failed");
                }
                false
            }
        }
    }

    /// Offer the current live GPU table to the attached publisher, if any.
    fn publish_live(&self) {
        if let Some(live) = self.live.borrow_mut().as_mut() {
            live.maybe_publish(&self.accumulator.borrow(), self.clock.now_ns());
        }
    }

    async fn collect_periodic(&self, collector: &Rc<GpuTelemetryCollector>) -> bool {
        match collector.collect_continuous().await {
            Ok(Some(scrape)) => {
                GpuTelemetryCollector::ingest_scrape(&scrape, &mut self.accumulator.borrow_mut());
                self.emit_scrape(&scrape).await;
            }
            Ok(None) => {}
            Err(error) => {
                let detail = error.redacted_detail(collector.endpoint_url());
                self.record_failure(collector.endpoint_url(), "cadence", &detail);
                tracing::warn!(
                    source = %redact_endpoint_url(collector.endpoint_url()),
                    reason = error.reason_code(),
                    error = %detail,
                    terminal = error.is_terminal(),
                    "GPU telemetry cadence scrape failed"
                );
                if error.is_terminal() {
                    self.terminal_sources
                        .borrow_mut()
                        .insert(collector.collector_id().to_owned());
                    return false;
                }
                return true;
            }
        }
        true
    }

    async fn finish(self: &Rc<Self>) -> Result<()> {
        if self.finished.replace(true) {
            return Ok(());
        }
        // Grace bounds sample inclusion, not a phase-transition delay. Later
        // phase samples can contribute to the post-hoc energy window. The final
        // boundary runs before cadence stop, matching the direct-boundary bypass
        // of an unfinished periodic scrape.
        let collectors = self
            .active
            .borrow()
            .iter()
            .filter(|collector| {
                !self
                    .terminal_sources
                    .borrow()
                    .contains(collector.collector_id())
            })
            .cloned()
            .collect::<Vec<_>>();
        let mut end_snapshots = Vec::new();
        let mut closing_scrape_ns = None;
        for collector in collectors {
            match collector.collect_boundary().await {
                Ok((scrape, snapshot)) => {
                    closing_scrape_ns = Some(
                        closing_scrape_ns.map_or(scrape.timestamp_ns, |current: i64| {
                            current.max(scrape.timestamp_ns)
                        }),
                    );
                    GpuTelemetryCollector::ingest_scrape(
                        &scrape,
                        &mut self.accumulator.borrow_mut(),
                    );
                    self.emit_scrape(&scrape).await;
                    end_snapshots.push(snapshot);
                }
                Err(error) => {
                    let detail = error.redacted_detail(collector.endpoint_url());
                    self.record_failure(collector.endpoint_url(), "final", &detail);
                    tracing::warn!(
                        source = %redact_endpoint_url(collector.endpoint_url()),
                        reason = error.reason_code(),
                        terminal = error.is_terminal(),
                        error = %detail,
                        "GPU telemetry final scrape failed"
                    );
                    if error.is_terminal() {
                        self.terminal_sources
                            .borrow_mut()
                            .insert(collector.collector_id().to_owned());
                    }
                }
            }
        }

        self.stop_cadence().await;
        self.closing_scrape_ns.set(closing_scrape_ns);
        // Sources belong to the run and may serve another profiling phase.
        // Run shutdown closes them after all phase artifacts are finalized.

        let start_snapshots = self.start_snapshots.borrow();
        let start_ns = self
            .phase_start_ns
            .get()
            .context("GPU telemetry phase-start boundary was not recorded")?;
        let end_ns = self
            .phase_end_ns
            .get()
            .context("GPU telemetry phase-end boundary was not recorded")?;
        // The phase callbacks happened even with no collectors. Empty counter
        // snapshots preserve those measured boundaries, not synthetic scrapes.
        let start = combine_snapshots(&start_snapshots, start_ns);
        let end = combine_snapshots(&end_snapshots, end_ns);
        let mut boundary =
            GpuPhaseBoundary::new(start, end)?.with_energy_grace_ns(self.final_scrape_grace_ns)?;
        if let (Some(opening), Some(closing)) =
            (self.opening_scrape_ns.get(), self.closing_scrape_ns.get())
        {
            boundary = boundary.with_gauge_window(opening, closing);
        }
        self.accumulator
            .borrow_mut()
            .set_phase_boundary(boundary.clone());
        *self.boundary.borrow_mut() = Some(boundary);
        self.phase_boundaries
            .borrow_mut()
            .push(self.boundary.borrow().clone());
        Ok(())
    }

    /// The phase instance a failure at `stage` belongs to, `None` in a
    /// whole-run window or before any phase started. A baseline scrape runs
    /// before the phase it opens reports its start, so it cites the next
    /// ordinal.
    fn current_phase_index(&self, stage: &str) -> Option<usize> {
        if self.is_run_window.get() {
            return None;
        }
        let started = self.phases_started.get();
        if stage == "baseline" {
            Some(started)
        } else {
            started.checked_sub(1)
        }
    }

    fn record_failure(&self, endpoint: &str, stage: &str, reason: &str) {
        let failure = ReportGpuTelemetryFailure {
            endpoint: if endpoint == "<cadence task>" {
                endpoint.to_string()
            } else {
                redact_endpoint_url(endpoint)
            },
            stage: stage.to_string(),
            reason: reason.to_string(),
            count: 1,
            phase_index: self.current_phase_index(stage),
        };
        self.status.borrow_mut().record_failure(failure);
    }

    async fn stop_cadence(&self) {
        self.stopping.set(true);
        self.stop.notify_waiters();
        let tasks = std::mem::take(&mut *self.tasks.borrow_mut());
        for task in tasks {
            if let Err(_error) = task.await {
                self.record_failure("<cadence task>", "cadence", "task_failed");
                tracing::warn!(reason = "task_failed", "GPU telemetry cadence task failed");
            }
        }
    }

    async fn shutdown_sources(&self) {
        if self.sources_shutdown.replace(true) {
            return;
        }
        for collector in &self.candidates {
            if let Err(error) = collector.shutdown().await {
                let detail = error.redacted_detail(collector.endpoint_url());
                self.record_failure(collector.endpoint_url(), "shutdown", &detail);
                tracing::warn!(
                    source = %redact_endpoint_url(collector.endpoint_url()),
                    reason = error.reason_code(),
                    error = %detail,
                    "GPU telemetry source shutdown failed"
                );
            }
        }
    }

    async fn emit_scrape(&self, scrape: &GpuScrape) {
        let sender = self.jsonl_stream.borrow().as_ref().map(JsonlStream::sender);
        let Some(sender) = sender else {
            return;
        };
        let anchor = self.utc_anchor.get();
        let mut records = scrape.records.iter().collect::<Vec<_>>();
        records.sort_by(|left, right| {
            left.timestamp_ns
                .cmp(&right.timestamp_ns)
                .then_with(|| left.endpoint_url.cmp(&right.endpoint_url))
                .then_with(|| left.metadata.gpu_index.cmp(&right.metadata.gpu_index))
                .then_with(|| left.metadata.gpu_uuid.cmp(&right.metadata.gpu_uuid))
        });
        let rows = records
            .into_iter()
            .filter_map(|record| match serde_json::to_vec(&TelemetryRow::at(record, anchor)) {
                Ok(row) => Some(row),
                Err(error) => {
                    tracing::warn!(error = %error, "GPU telemetry JSONL row serialization failed");
                    None
                }
            })
            .collect();
        sender.send_rows(rows).await;
    }
}

fn native_unit(unit: GpuTelemetryUnitSpec) -> Unit {
    match unit {
        GpuTelemetryUnitSpec::Count => Unit::Count,
        GpuTelemetryUnitSpec::Kilobyte => Unit::Kilobyte,
        GpuTelemetryUnitSpec::Megabyte => Unit::Megabyte,
        GpuTelemetryUnitSpec::Gigabyte => Unit::Gigabyte,
        GpuTelemetryUnitSpec::Microsecond => Unit::Microsecond,
        GpuTelemetryUnitSpec::Millisecond => Unit::Millisecond,
        GpuTelemetryUnitSpec::Second => Unit::Second,
        GpuTelemetryUnitSpec::Percent => Unit::Percent,
        GpuTelemetryUnitSpec::Watt => Unit::Watt,
        GpuTelemetryUnitSpec::Joule => Unit::Joule,
        GpuTelemetryUnitSpec::Megajoule => Unit::Megajoule,
        GpuTelemetryUnitSpec::Megahertz => Unit::Megahertz,
        GpuTelemetryUnitSpec::Gigahertz => Unit::Gigahertz,
        GpuTelemetryUnitSpec::Celsius => Unit::Celsius,
    }
}

fn combine_snapshots(snapshots: &[GpuBoundarySnapshot], timestamp_ns: i64) -> GpuBoundarySnapshot {
    let mut counters = BTreeMap::new();
    for snapshot in snapshots {
        counters.extend(snapshot.counters.clone());
    }
    GpuBoundarySnapshot {
        timestamp_ns,
        counters,
    }
}

/// Writes one JSON line per record.
///
/// Errors abort the export rather than skipping the offending record: a
/// `TelemetryRow` cannot fail to serialize on its contents (see
/// `a_non_finite_metric_serializes_as_null_without_dropping_any_row`), so any
/// error surfacing here came from the writer and applies to the whole file.
fn write_telemetry_rows<'a, W: Write>(
    writer: &mut W,
    records: impl Iterator<Item = &'a GpuTelemetryRecord>,
    path: &Path,
    anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
) -> Result<()> {
    for record in records {
        serde_json::to_writer(&mut *writer, &TelemetryRow::at(record, anchor))
            .with_context(|| format!("serializing GPU telemetry export {}", path.display()))?;
        writer
            .write_all(b"\n")
            .with_context(|| format!("writing GPU telemetry export {}", path.display()))?;
    }
    Ok(())
}

#[derive(Serialize)]
struct TelemetryRow<'a> {
    gpu_index: i32,
    gpu_uuid: &'a str,
    gpu_model_name: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pci_bus_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    device: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hostname: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    namespace: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pod_name: Option<&'a str>,
    platform: &'a str,
    timestamp_ns: i64,
    telemetry_source_url: &'a str,
    telemetry_data: &'a BTreeMap<String, f64>,
}

impl<'a> TelemetryRow<'a> {
    /// The row with its run-clock timestamp projected onto UTC epoch
    /// nanoseconds through the run's anchor (the oracle's `time.time_ns()`).
    /// A virtual clock has no anchor, so its rows keep the run-clock reading.
    fn at(
        record: &'a GpuTelemetryRecord,
        anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    ) -> Self {
        let mut row = Self::from(record);
        if let Some(utc_ns) = anchor.and_then(|anchor| anchor.utc_ns_at(record.timestamp_ns).ok()) {
            row.timestamp_ns = utc_ns;
        }
        row
    }
}

impl<'a> From<&'a GpuTelemetryRecord> for TelemetryRow<'a> {
    fn from(record: &'a GpuTelemetryRecord) -> Self {
        Self {
            gpu_index: record.metadata.gpu_index,
            gpu_uuid: &record.metadata.gpu_uuid,
            gpu_model_name: &record.metadata.gpu_model_name,
            pci_bus_id: record.metadata.pci_bus_id.as_deref(),
            device: record.metadata.device.as_deref(),
            hostname: record.metadata.hostname.as_deref(),
            namespace: record.metadata.namespace.as_deref(),
            pod_name: record.metadata.pod_name.as_deref(),
            platform: &record.metadata.platform,
            timestamp_ns: record.timestamp_ns,
            telemetry_source_url: &record.endpoint_url,
            telemetry_data: &record.metrics,
        }
    }
}

/// Live `gpu_telemetry` producer for one run's GPU telemetry sidecar.
///
/// Publishes the whole GPU table at most once per live interval while the
/// run's [`LiveGpuTelemetry`] switch is on, and (like the oracle's realtime
/// publisher, `_report_realtime_metrics`) only
/// when some GPU's latest values changed. Each frame is bounded to the
/// protocol frame cap; GPUs beyond it are counted in `omitted_gpus`.
pub struct GpuLivePublisher {
    target: GpuLiveTarget,
    timeline: crate::capture::execute::live_presentation::LiveTimeline,
    interval_ns: i64,
    last_publish_ns: Option<i64>,
    /// Fingerprint of the last published (endpoint, GPU, metric, value) set.
    last_values: Option<u64>,
    revision: u64,
    /// Live statistics carried between ticks (only new samples cost work).
    cache: aiperf_results::gpu_telemetry::GpuLiveCache,
}

/// Where a [`GpuLivePublisher`] delivers its table.
pub enum GpuLiveTarget {
    /// The run's own stdout event stream, gated on the run's switch.
    Duplex {
        events: crate::kernel::event_writer::EventWriterHandle,
        sequencer: std::sync::Arc<crate::kernel::event_writer::Sequencer>,
        benchmark_id: String,
        switch: std::sync::Arc<crate::kernel::control_reader::LiveGpuTelemetry>,
    },
    /// A distributed worker group's live snapshot, merged and published by
    /// the controller. Attached only when the run publishes from the start.
    WorkerGroup(
        std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
    ),
}

impl GpuLivePublisher {
    /// A publisher writing under the run's shared event identity.
    pub fn new(
        inputs: &crate::capture::execute::live_publisher::LivePublisherInputs,
        benchmark_id: String,
        run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
        interval: std::time::Duration,
    ) -> Self {
        Self::with_target(
            GpuLiveTarget::Duplex {
                events: inputs.events.clone(),
                sequencer: inputs.sequencer.clone(),
                benchmark_id,
                switch: inputs.live_gpu_telemetry.clone(),
            },
            run_utc_anchor,
            interval,
        )
    }

    /// A publisher delivering to `target`.
    pub fn with_target(
        target: GpuLiveTarget,
        run_utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
        interval: std::time::Duration,
    ) -> Self {
        Self {
            target,
            timeline: crate::capture::execute::live_presentation::LiveTimeline::new(run_utc_anchor),
            interval_ns: i64::try_from(interval.as_nanos()).unwrap_or(i64::MAX),
            last_publish_ns: None,
            last_values: None,
            revision: 0,
            cache: aiperf_results::gpu_telemetry::GpuLiveCache::default(),
        }
    }

    fn is_enabled(&self) -> bool {
        match &self.target {
            GpuLiveTarget::Duplex { switch, .. } => switch.is_enabled(),
            GpuLiveTarget::WorkerGroup(_) => true,
        }
    }

    /// Publish the accumulator's live table at clock `now_ns` when enabled,
    /// due, and changed. Returns whether a frame was handed to the writer.
    pub fn maybe_publish(&mut self, accumulator: &GpuTelemetryAccumulator, now_ns: i64) -> bool {
        use {
            aiperf_core::protocol::runner_v2::event::GpuTelemetryGpuV2,
            aiperf_core::protocol::runner_v2::event::GpuTelemetryMetricV2,
            aiperf_core::protocol::runner_v2::event::GpuTelemetryV2,
        };
        if !self.is_enabled()
            || self
                .last_publish_ns
                .is_some_and(|last| now_ns.saturating_sub(last) < self.interval_ns)
        {
            return false;
        }
        let series = accumulator.live_series(&mut self.cache);
        if series.is_empty() {
            return false;
        }
        // Change detection hashes each value with its identity instead of
        // cloning every identity string per tick.
        let values = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            for gpu in &series {
                for metric in &gpu.metrics {
                    (&gpu.endpoint_url, &gpu.metadata.gpu_uuid, &metric.name).hash(&mut hasher);
                    metric.current.to_bits().hash(&mut hasher);
                }
            }
            hasher.finish()
        };
        if self.last_values == Some(values) {
            return false;
        }
        self.last_values = Some(values);
        self.last_publish_ns = Some(now_ns);
        let finite = |value: f64| value.is_finite().then_some(value);
        let gpus: Vec<GpuTelemetryGpuV2> = series
            .into_iter()
            .filter_map(|gpu| {
                // A negative index is not a GPU this table can name.
                let Ok(gpu_index) = u32::try_from(gpu.metadata.gpu_index) else {
                    tracing::debug!(
                        gpu_index = gpu.metadata.gpu_index,
                        "skipping GPU with an invalid index"
                    );
                    return None;
                };
                Some((gpu_index, gpu))
            })
            .map(|(gpu_index, gpu)| GpuTelemetryGpuV2 {
                endpoint: redact_endpoint_url(&gpu.endpoint_url),
                gpu_index,
                gpu_uuid: gpu.metadata.gpu_uuid,
                model: gpu.metadata.gpu_model_name,
                metrics: {
                    // Live rows follow the oracle's display order, like the console table.
                    let mut metrics = gpu.metrics;
                    metrics.sort_by_key(|metric| {
                        aiperf_results::gpu_telemetry::fields::display_rank(&metric.name)
                    });
                    metrics
                }
                .into_iter()
                .map(|metric| GpuTelemetryMetricV2 {
                    tag: metric.name,
                    name: metric.header,
                    unit: metric.unit.as_str().to_owned(),
                    current: finite(metric.current),
                    avg: finite(metric.avg),
                    min: finite(metric.min),
                    max: finite(metric.max),
                    p99: finite(metric.p99),
                    p90: finite(metric.p90),
                    p50: finite(metric.p50),
                    // `std` is already absent-or-finite from the accumulator;
                    // an overflowed variance must cross the wire as absent,
                    // never as a fabricated zero.
                    std: metric.std,
                })
                .collect(),
            })
            .collect();
        match &self.target {
            GpuLiveTarget::Duplex {
                events,
                sequencer,
                benchmark_id,
                ..
            } => {
                let mut event = GpuTelemetryV2 {
                    protocol_version: 2,
                    event: aiperf_core::protocol::runner_v2::RunEventKindV2::GpuTelemetry,
                    // Fitted at the widest sequence, stamped (no wider) at
                    // publication.
                    sequence: u64::MAX,
                    benchmark_id: benchmark_id.clone(),
                    revision: self.revision,
                    observed_at_ns: self.timeline.wall_ns(now_ns),
                    gpus,
                    omitted_gpus: 0,
                };
                event.fit_to_frame();
                self.revision += 1;
                events.publish_coalesced_with(sequencer, |sequence| GpuTelemetryV2 {
                    sequence,
                    ..event
                })
            }
            GpuLiveTarget::WorkerGroup(sink) => {
                sink.offer_gpu_telemetry(gpus);
                true
            }
        }
    }
}

#[cfg(test)]
mod tests;
