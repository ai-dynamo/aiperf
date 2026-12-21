// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase-bounded Prometheus collection with Clock-driven barrier snapshots.

#[cfg(feature = "kubernetes")]
pub mod discovery;
#[cfg(test)]
mod sim_driver;

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::rc::Rc;
#[cfg(test)]
use std::sync::Arc;

use aiperf_core::clock::Clock;
#[cfg(test)]
use aiperf_core::model::exchange::measure::RequestRecord;
#[cfg(test)]
use aiperf_core::model::metrics::MetricFamily;
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsCapturingBaseline;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsCollectorsStarted;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsDiscovered;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsFinalScrape;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsFlushWait;
use aiperf_core::model::report::oracle_log::telemetry::ServerMetricsStatus;
use aiperf_core::model::report::oracle_log::telemetry::UnreachableEndpoints;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use anyhow::{Context, Result, anyhow, ensure};
#[cfg(test)]
use async_trait::async_trait;
use serde::Serialize;
use serde_json::{Map, Value, json};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use {
    crate::kernel::telemetry_writer::FlushPolicy, crate::kernel::telemetry_writer::JsonlStream,
    crate::kernel::telemetry_writer::JsonlStreamReceipt,
};
use {
    aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    aiperf_core::model::distributed::WorkerGroupPartition,
};
use {
    aiperf_core::model::metrics::MetricSample, aiperf_core::model::metrics::ServerMetricsRecord,
    aiperf_results::server_metrics::HttpMetricsFetcher,
    aiperf_results::server_metrics::MetricsFetcher,
    aiperf_results::server_metrics::PrometheusHttpSource,
    aiperf_results::server_metrics::ServerMetricsAccumulator,
    aiperf_results::server_metrics::ServerMetricsError,
    aiperf_results::server_metrics::ServerMetricsHistoryError,
    aiperf_results::server_metrics::ServerMetricsPhaseBoundary,
    aiperf_results::server_metrics::ServerMetricsScrapeMode,
    aiperf_results::server_metrics::ServerMetricsScrapeOutcome,
    aiperf_results::server_metrics::ServerMetricsSource,
    aiperf_results::server_metrics::ServerMetricsSummary,
    aiperf_results::server_metrics::record_collection_error,
};

use aiperf_core::protocol::protocol_dto::ServerMetricsDiscoveryMode;
use aiperf_core::protocol::protocol_dto::ServerMetricsDiscoverySpec;
use aiperf_core::protocol::protocol_dto::ServerMetricsSpec;

/// Stable native type name for a scrape that outlived its deadline. The oracle
/// surfaces the same condition as its asyncio timeout exception; the native
/// scrape boundary is a clock deadline, so it names its own classification.
const SCRAPE_TIMEOUT_ERROR_TYPE: &str = "ServerMetricsScrapeTimeout";

/// Collection-failure type for a run that kept collecting in memory because
/// this build cannot honor its storage-backed history request. The
/// distributed controller's merge labels its own memory fallback with it too.
pub(crate) const STORAGE_UNAVAILABLE_ERROR_TYPE: &str = "server_metrics_storage_unavailable";

/// The oracle's `ErrorDetails._safe_repr` message bound. The 100-shape cap
/// bounds the row count, not the bytes; one hostile response that echoes its
/// own body into a transport error must not bloat the artifact.
const MAX_ERROR_MESSAGE_CHARS: usize = 4096;

/// Truncate a diagnostic to [`MAX_ERROR_MESSAGE_CHARS`], marking the cut the
/// way the oracle's `_safe_repr` does.
fn bounded_message(message: String) -> String {
    if message.chars().count() <= MAX_ERROR_MESSAGE_CHARS {
        return message;
    }
    let mut bounded: String = message.chars().take(MAX_ERROR_MESSAGE_CHARS).collect();
    bounded.push('…');
    bounded
}

/// Run-scoped server-metrics collection failures.
///
/// The oracle's `_ErrorState` keys by `(code, type, message)` and counts
/// repeats, so one flapping endpoint contributes one row with its count rather
/// than one row per scrape. Insertion order is first-seen order, which is the
/// order the summary JSON emits.
#[derive(Default)]
struct CollectionErrorState {
    errors: Vec<ReportError>,
}

impl CollectionErrorState {
    fn record(&mut self, error: ReportError) {
        record_collection_error(&mut self.errors, error);
    }

    /// The accumulated summary in first-seen order.
    fn summary(&self) -> Vec<ReportError> {
        self.errors.clone()
    }
}

/// One scrape failure as the summary's `error_details` row.
///
/// The message is the error's own `Display`, which may quote a transport's
/// response fragment, so it takes the same redaction pass every other emitted
/// diagnostic does. `endpoint` is already credential-free by construction.
fn collection_error(endpoint: &str, error: &ServerMetricsError) -> ReportError {
    let (code, error_type) = match error {
        ServerMetricsError::HttpStatus(status) => (Some(*status), "ServerMetricsHttpStatusError"),
        ServerMetricsError::Transport(_) => (None, "ServerMetricsTransportError"),
        ServerMetricsError::MissingBody => (None, "ServerMetricsMissingBody"),
        ServerMetricsError::Incompatible(_) => (None, "ServerMetricsIncompatibleEndpoint"),
        ServerMetricsError::Parse { .. } => (None, "ServerMetricsParseError"),
    };
    ReportError {
        code,
        error_type: error_type.to_owned(),
        message: bounded_message(aiperf_core::model::exchange::redact::redact_diagnostic(
            format!("{endpoint}: {error}"),
        )),
        cause: None,
        cause_chain: None,
        count: 1,
        projection_parts: Vec::new(),
    }
}

/// One scrape that outlived its configured whole-request deadline.
fn scrape_timeout_error(endpoint: &str, timeout_ns: i64) -> ReportError {
    ReportError {
        code: None,
        error_type: SCRAPE_TIMEOUT_ERROR_TYPE.to_owned(),
        message: bounded_message(aiperf_core::model::exchange::redact::redact_diagnostic(
            format!(
                "{endpoint}: server metrics scrape exceeded {}s",
                timeout_ns as f64 / 1_000_000_000.0
            ),
        )),
        cause: None,
        cause_chain: None,
        count: 1,
        projection_parts: Vec::new(),
    }
}

fn owned_server_metric_urls(urls: &[String], partition: ModuloWorkerGroupPartition) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    urls.iter()
        .filter(|url| seen.insert((*url).clone()))
        .enumerate()
        .filter(|(index, _)| partition.owns(*index as u64))
        .map(|(_, url)| url.clone())
        .collect()
}

/// Whole server-metrics scrape deadline.
///
/// @env type: float seconds (0.1..=600.0)
/// @env default: const
/// @env description: Whole-request deadline for every server-metrics scrape, including baseline, cadence and phase boundaries. Also scales cadence drain and the derived warmup barrier budget. Progressing response chunks do not extend it. Invalid values fail configuration.
const SCRAPE_TIMEOUT_ENV: &str = "AIPERF_SERVER_METRICS_SCRAPE_TIMEOUT";
const DEFAULT_SERVER_METRICS_SCRAPE_TIMEOUT_SECONDS: f64 = 30.0;

/// Initial server-metrics reachability deadline.
///
/// @env type: integer seconds (1..=300)
/// @env default: const
/// @env description: Connection and whole activation-request deadline for server-metrics reachability. Native activation includes the baseline body, bounded by the lesser of this value and the scrape deadline. Does not shorten subsequent scrape bodies. Invalid values fail configuration.
const REACHABILITY_TIMEOUT_ENV: &str = "AIPERF_SERVER_METRICS_REACHABILITY_TIMEOUT";
const DEFAULT_SERVER_METRICS_REACHABILITY_TIMEOUT_SECONDS: u32 = 10;

#[derive(Clone, Copy)]
struct ServerMetricsTimeouts {
    scrape_ns: i64,
    reachability_ns: i64,
}

impl Default for ServerMetricsTimeouts {
    fn default() -> Self {
        Self {
            scrape_ns: SCRAPE_TIMEOUT_NS,
            reachability_ns: i64::from(DEFAULT_SERVER_METRICS_REACHABILITY_TIMEOUT_SECONDS)
                * 1_000_000_000,
        }
    }
}

impl ServerMetricsTimeouts {
    fn from_env(reachability_default_ns: i64) -> Result<Self> {
        Self::read(reachability_default_ns, aiperf_core::env::read_raw)
    }

    fn read(
        reachability_default_ns: i64,
        mut read: impl FnMut(&'static str) -> Result<Option<String>, aiperf_core::env::EnvError>,
    ) -> Result<Self> {
        let scrape_seconds = aiperf_core::env::parse_bounded_f64(
            read(SCRAPE_TIMEOUT_ENV)?.as_deref(),
            SCRAPE_TIMEOUT_ENV,
            DEFAULT_SERVER_METRICS_SCRAPE_TIMEOUT_SECONDS,
            0.1,
            600.0,
        )?;
        let reachability_ns = match read(REACHABILITY_TIMEOUT_ENV)? {
            Some(raw) => {
                i64::from(aiperf_core::env::parse_bounded_u32(
                    Some(&raw),
                    REACHABILITY_TIMEOUT_ENV,
                    DEFAULT_SERVER_METRICS_REACHABILITY_TIMEOUT_SECONDS,
                    1,
                    300,
                )?) * 1_000_000_000
            }
            None => reachability_default_ns,
        };
        Ok(Self {
            scrape_ns: (scrape_seconds * 1_000_000_000.0).round() as i64,
            reachability_ns,
        })
    }

    fn budget(self, mode: ServerMetricsScrapeMode) -> i64 {
        if mode == ServerMetricsScrapeMode::Activation {
            self.scrape_ns.min(self.reachability_ns)
        } else {
            self.scrape_ns
        }
    }
}

/// Build the actual scrape client policy shared by production and its native
/// integration witnesses. The head and body-idle bounds are independent of the
/// whole-scrape manager deadline.
fn server_metrics_client_config(reachability_timeout_ns: i64) -> Result<ClientConfig> {
    let scrape_read_timeout_ns =
        aiperf_core::transport_http_wire::config::defaults::metrics_scrape_read_timeout_from_env()?;
    Ok(ClientConfig {
        connect_timeout_ns: Some(reachability_timeout_ns),
        request_timeout_ns: None,
        response_head_timeout_ns: None,
        head_idle_timeout_ns: Some(scrape_read_timeout_ns),
        total_timeout_ns: None,
        read_idle_timeout_ns: Some(scrape_read_timeout_ns),
        // The oracle's server-metrics session is built with
        // `trust_env=AioHttpDefaults.TRUST_ENV` (`base_metrics_collector_mixin.py`),
        // so `AIPERF_HTTP_TRUST_ENV=true` routes each scrape through the
        // ambient proxy (loopback excluded). The default stays direct.
        proxy_from_env: aiperf_core::env::http_trust_env(),
        ..ClientConfig::default()
    }
    .with_environment()?)
}

/// Append in-cluster pod-discovered scrape URLs to the configured ones.
#[cfg(feature = "kubernetes")]
async fn merge_discovered_endpoints(
    authored: &ServerMetricsDiscoverySpec,
    urls: &mut Vec<String>,
    clock: Rc<dyn Clock>,
) -> Result<()> {
    let mode = match authored.mode {
        ServerMetricsDiscoveryMode::Auto => discovery::DiscoveryMode::Auto,
        ServerMetricsDiscoveryMode::Kubernetes => discovery::DiscoveryMode::Kubernetes,
        ServerMetricsDiscoveryMode::Disabled => discovery::DiscoveryMode::Disabled,
    };
    let policy = discovery::DiscoveryPolicy {
        mode,
        namespace: authored.namespace.clone(),
        label_selector: authored.label_selector.clone(),
    };
    let environment = discovery::DiscoveryEnvironment::from_process();
    let discovered = discovery::discover_endpoints(&policy, &environment, clock).await;
    let added = discovery::merge_discovered_urls(urls, discovered);
    if added > 0 {
        tracing::info!("Server Metrics: Auto-discovery added {added} endpoint(s)");
    }
    Ok(())
}

/// Refuse a discovery policy this build cannot honor.
///
/// Without the `kubernetes` feature there is no pod-listing client, so a
/// policy that would discover pods fails the run instead of silently scraping
/// a smaller target set. `auto` outside a cluster discovers nothing in either
/// build, so it proceeds unchanged.
#[cfg(not(feature = "kubernetes"))]
async fn merge_discovered_endpoints(
    authored: &ServerMetricsDiscoverySpec,
    _urls: &mut Vec<String>,
    _clock: Rc<dyn Clock>,
) -> Result<()> {
    // The same truthiness gate the discovery module applies to
    // `KUBERNETES_SERVICE_HOST`.
    let in_cluster = aiperf_core::env::read_raw_os("KUBERNETES_SERVICE_HOST")
        .is_some_and(|value| !value.is_empty());
    discovery_unavailable(authored.mode, in_cluster)
}

/// The decision behind the featureless [`merge_discovered_endpoints`].
#[cfg(not(feature = "kubernetes"))]
fn discovery_unavailable(mode: ServerMetricsDiscoveryMode, in_cluster: bool) -> Result<()> {
    let requested = match mode {
        ServerMetricsDiscoveryMode::Disabled => return Ok(()),
        ServerMetricsDiscoveryMode::Auto if !in_cluster => return Ok(()),
        ServerMetricsDiscoveryMode::Auto => "auto (running in a Kubernetes cluster)",
        ServerMetricsDiscoveryMode::Kubernetes => "kubernetes",
    };
    Err(anyhow!(
        "server_metrics.discovery.mode is {requested}, but this aiperf build has no in-cluster \
         pod discovery: rebuild with the `kubernetes` feature of aiperf-engine-capture, or set \
         server_metrics.discovery.mode to disabled and list the scrape URLs explicitly"
    ))
}

/// Run-owned server telemetry shared by phase-specific lifecycle adapters.
pub struct ServerMetricsRun {
    state: Rc<ServerMetricsState>,
}

impl ServerMetricsRun {
    /// Resolve in-cluster pod discovery, then build the configured sources.
    ///
    /// Mirrors the oracle's `ServerMetricsManager._merge_discovered_endpoints`:
    /// discovered URLs are appended to the configured ones without duplicates,
    /// and discovery is best-effort — a run whose only scrape targets would
    /// have come from discovery lowers no collector when discovery finds
    /// nothing, instead of failing the benchmark.
    pub async fn prepare(
        spec: &ServerMetricsSpec,
        clock: Rc<dyn Clock>,
        endpoint: Option<&aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2>,
        utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    ) -> Result<Option<Self>> {
        let mut resolved = spec.clone();
        if let Some(authored) = &spec.discovery {
            merge_discovered_endpoints(authored, &mut resolved.urls, clock.clone()).await?;
        }
        if resolved.urls.is_empty() {
            tracing::warn!(
                "Server Metrics: no endpoint is configured or discoverable; server metrics \
                 collection is disabled for this run"
            );
            return Ok(None);
        }
        Self::new(&resolved, clock, endpoint, utc_anchor).map(Some)
    }

    /// Build configured sources over policy-selected Clock-injected native transports.
    ///
    /// `utc_anchor` maps the run clock onto wall-clock epoch nanoseconds, the
    /// time base every server-metrics timestamp is recorded and exported in
    /// (the oracle stamps scrapes and phase windows with `time.time_ns()`).
    /// Without one (a virtual clock) timestamps stay on the run clock.
    pub fn new(
        spec: &ServerMetricsSpec,
        clock: Rc<dyn Clock>,
        endpoint: Option<&aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2>,
        utc_anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
    ) -> Result<Self> {
        ensure!(
            spec.collection_interval_ns > 0,
            "server metrics collection_interval_ns must be positive"
        );
        ensure!(
            spec.reachability_timeout_ns > 0,
            "server metrics reachability_timeout_ns must be positive"
        );
        ensure!(
            (0..=30_000_000_000).contains(&spec.collection_flush_period_ns),
            "server metrics collection_flush_period_ns must be between 0 and 30000000000"
        );
        ensure!(
            (0..=3_600_000_000_000).contains(&spec.warmup_boundary_timeout_ns),
            "server metrics warmup_boundary_timeout_ns must be between 0 and 3600000000000"
        );
        ensure!(
            spec.max_series.is_none_or(|max_series| max_series >= 1),
            "server metrics max_series must be at least 1"
        );
        ensure!(
            spec.storage_max_bytes.is_none_or(|max_bytes| max_bytes
                >= aiperf_core::protocol::sidecar_input::MIN_STORAGE_MAX_BYTES),
            "server metrics storage_max_bytes must be at least 1048576"
        );
        ensure!(
            spec.storage_flush_bytes
                .is_none_or(|flush_bytes| flush_bytes
                    >= aiperf_core::protocol::sidecar_input::MIN_STORAGE_FLUSH_BYTES),
            "server metrics storage_flush_bytes must be at least 4096"
        );
        ensure!(
            !spec.urls.is_empty(),
            "server metrics requires at least one endpoint URL"
        );
        ensure!(
            spec.tls_urls.iter().all(|url| spec.urls.contains(url)),
            "server metrics tls_urls must be a subset of urls"
        );
        let timeouts = ServerMetricsTimeouts::from_env(spec.reachability_timeout_ns)?;
        let base_client = server_metrics_client_config(timeouts.reachability_ns)?;
        let default_fetcher: Rc<dyn MetricsFetcher> = Rc::new(HttpMetricsFetcher::new(Rc::new(
            HttpTransport::new(clock.clone(), base_client.clone()),
        )));
        // Only exact normalized default-endpoint scrape targets inherit its
        // already validated TLS/UDS policy. Do not copy headers, signing,
        // timeouts or proxy policy. Foreign explicit targets retain native-root TLS/TCP.
        // Prepared resources remain local; there are no new wire fields.
        let endpoint_urls: std::collections::BTreeSet<String> = endpoint
            .into_iter()
            .flat_map(|profile| &profile.config.urls)
            .map(|url| aiperf_results::server_metrics::source::normalize_metrics_url(url))
            .collect();
        let endpoint_fetcher: Option<Rc<dyn MetricsFetcher>> = endpoint.map(|profile| {
            Rc::new(HttpMetricsFetcher::new(Rc::new(HttpTransport::new(
                clock.clone(),
                ClientConfig {
                    ssl_verify: profile.client.ssl_verify,
                    uds_path: profile.client.uds_path.clone(),
                    prepared_tls: profile.client.prepared_tls.clone(),
                    ..base_client.clone()
                },
            )))) as Rc<dyn MetricsFetcher>
        });
        // Retain strict decoded-sidecar TLS validation and scoped fallback for
        // wire-authored TLS targets even when no prepared endpoint is supplied.
        let tls_fetcher: Option<Rc<dyn MetricsFetcher>> = match &spec.tls {
            Some(tls) if !spec.tls_urls.is_empty() => {
                let prepared_tls =
                    aiperf_core::endpoints::endpoint_tls::resolve_authored_endpoint_tls(
                        "server metrics",
                        tls.ssl_ca_bundle_path.as_deref(),
                        tls.ssl_client_cert_path.as_deref(),
                        tls.ssl_client_key_path.as_deref(),
                    )?;
                Some(Rc::new(HttpMetricsFetcher::new(Rc::new(
                    HttpTransport::new(
                        clock.clone(),
                        ClientConfig {
                            prepared_tls,
                            ..base_client
                        },
                    ),
                ))))
            }
            _ => None,
        };
        let tls_urls: std::collections::BTreeSet<&str> =
            spec.tls_urls.iter().map(String::as_str).collect();
        let owned_urls = owned_server_metric_urls(
            &spec.urls,
            ModuloWorkerGroupPartition::from_env().unwrap_or_default(),
        );
        let candidates: Vec<Rc<dyn ServerMetricsSource>> = owned_urls
            .iter()
            .map(|url| {
                let fetcher = if endpoint_urls
                    .contains(&aiperf_results::server_metrics::source::normalize_metrics_url(url))
                {
                    endpoint_fetcher
                        .as_ref()
                        .unwrap_or(&default_fetcher)
                        .clone()
                } else if tls_urls.contains(url.as_str()) {
                    tls_fetcher.as_ref().unwrap_or(&default_fetcher).clone()
                } else {
                    default_fetcher.clone()
                };
                Rc::new(PrometheusHttpSource::new(
                    clock.clone(),
                    fetcher,
                    url.clone(),
                )) as Rc<dyn ServerMetricsSource>
            })
            .collect();
        let configured_urls: Vec<String> = candidates
            .iter()
            .map(|source| source.endpoint_url())
            .collect();
        // The oracle manager's discovery line (`__init__`) names only the
        // targets derived from the inference
        // endpoint URLs; explicitly authored `server_metrics.urls` join the
        // collector set afterwards without changing it. Credential-free
        // display URLs; a partition owning no URLs stays quiet.
        if !configured_urls.is_empty() {
            let discovered: Vec<String> = owned_urls
                .iter()
                .zip(&configured_urls)
                .filter(|(url, _)| {
                    endpoint.is_none()
                        || endpoint_urls.contains(
                            &aiperf_results::server_metrics::source::normalize_metrics_url(url),
                        )
                })
                .map(|(_, display)| display.clone())
                .collect();
            aiperf_core::oracle_log!(ServerMetricsDiscovered {
                endpoints: &discovered,
            });
        }
        Ok(Self {
            state: Rc::new(ServerMetricsState::new(
                clock,
                WallClock(utc_anchor),
                timeouts,
                spec.collection_interval_ns,
                spec.collection_flush_period_ns,
                spec.warmup_boundary_timeout_ns,
                spec.urls.len(),
                configured_urls,
                candidates,
                spec.max_series
                    .unwrap_or(aiperf_results::server_metrics::DEFAULT_MAX_SERIES),
                Some((
                    spec.storage_max_bytes
                        .unwrap_or(aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES),
                    spec.storage_flush_bytes.unwrap_or(
                        aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_FLUSH_BYTES,
                    ),
                )),
            )),
        })
    }

    /// Bind the shared collector to one authoritative benchmark phase.
    /// `identity` is the concrete authored phase this sidecar's scrapes belong
    /// to, so every record it retains and exports carries the same
    /// `phase_index`/`profiling_index`/`phase_name`/`phase_kind` the oracle
    /// stamps on its `SlimRecord`. `is_final_phase` marks the run's last
    /// configured phase, which ends the run's cadence and, when it is a
    /// profiling phase, takes the post-finish final scrape.
    pub fn sidecar(
        &self,
        identity: PhaseIdentity,
        is_final_phase: bool,
    ) -> Rc<dyn ScheduledPhaseSidecar> {
        Rc::new(ServerMetricsPhaseSidecar::new(
            self.state.clone(),
            metrics_phase(identity.phase_kind),
            Some(Rc::new(identity)),
            is_final_phase,
        ))
    }

    /// Acknowledge one distributed warmup after every local sidecar succeeds.
    /// START shares this group's budget on a distinct gate. The controller
    /// starts the common post-END grace after every non-excused group reports
    /// END, avoiding both cross-process timestamp comparisons and retractable
    /// local timeouts.
    pub fn distributed_warmup_boundary_sidecar(
        &self,
        phase_name: String,
    ) -> Rc<dyn ScheduledPhaseSidecar> {
        Rc::new(DistributedWarmupBoundarySidecar {
            state: self.state.clone(),
            phase_name,
            shared_budget_ns: Rc::new(Cell::new(None)),
        })
    }

    /// Compute native server metric series for one phase.
    pub fn summarize(&self, phase: Phase, slice_duration_ns: Option<i64>) -> ServerMetricsSummary {
        let accumulator = self.state.accumulator.borrow();
        let summary = if phase == Phase::Profiling {
            let now_ns = self.state.wall_clock.ns(self.state.clock.now_ns());
            let fallback_start_ns = self.state.has_warmup_started.get().then(|| {
                self.state
                    .warmup_credit_end_ns
                    .get()
                    .filter(|end_ns| *end_ns != 0)
                    .unwrap_or(now_ns)
            });
            accumulator.summarize_profiling(slice_duration_ns, now_ns, fallback_start_ns)
        } else {
            accumulator.summarize_phase(phase, slice_duration_ns)
        };
        if let Some(error) = summary.storage_failure() {
            self.state.stop_after_history_failure(error.clone());
        }
        summary
    }

    /// One phase's own summary and phase-scoped report metadata for its
    /// `phases/<name>/server_metrics.json`, or `None` when the phase has no
    /// boundary or no series (the oracle writes no file then).
    pub fn phase_export(
        &self,
        phase: Phase,
        slice_duration_ns: Option<i64>,
    ) -> Result<Option<(ServerMetricsSummary, ReportServerMetricsMetadata)>> {
        let summary = self
            .state
            .accumulator
            .borrow()
            .summarize_phase(phase, slice_duration_ns);
        if let Some(error) = summary.storage_failure() {
            self.state.stop_after_history_failure(error.clone());
        }
        if summary.boundary().is_none() || summary.sidecar_metrics().is_empty() {
            return Ok(None);
        }
        let metadata = match self
            .state
            .accumulator
            .borrow()
            .phase_report_metadata(self.configured_urls(), &summary)
        {
            Ok(metadata) => metadata,
            Err(error) => {
                self.state.stop_after_history_failure(error);
                ReportServerMetricsMetadata::default()
            }
        };
        Ok(Some((summary, metadata)))
    }

    /// Configured endpoint URLs in stable Config-v2 order.
    pub fn configured_urls(&self) -> &[String] {
        &self.state.configured_urls
    }

    /// Whether collection stopped after a series, byte-budget, storage-I/O, or
    /// history read/decode failure.
    ///
    /// The oracle records `SERVER_METRICS_COLLECTION_STOPPED` as a run-level
    /// exit error, so the run exits non-zero even though inference and export
    /// complete. The coordinator reads this to reproduce that verdict.
    pub fn collection_stopped(&self) -> bool {
        self.state.history_failure.borrow().is_some()
    }

    /// Server-metrics collection failures in first-seen order, independent of
    /// inference request errors. Empty when collection reported no failure.
    ///
    /// The oracle publishes the same list on `ServerMetricsResults.error_summary`
    /// and the summary JSON renders it as `server_metrics_error_summary`. It is
    /// independent of [`Self::report_metadata`]: a run whose every reachable
    /// endpoint failed its baseline capture produces no telemetry metadata but
    /// still reports those failures.
    pub fn error_summary(&self) -> Vec<ReportError> {
        self.state.errors.borrow().summary()
    }

    /// Build additive native-v2 metadata used by compatibility renderers.
    pub fn report_metadata(
        &self,
        profiling: &ServerMetricsSummary,
        warmup: Option<&ServerMetricsSummary>,
    ) -> Result<ReportServerMetricsMetadata> {
        match self.state.accumulator.borrow().report_metadata(
            self.configured_urls(),
            profiling,
            warmup,
        ) {
            Ok(metadata) => Ok(metadata),
            Err(error) => {
                self.state.stop_after_history_failure(error);
                Ok(ReportServerMetricsMetadata::default())
            }
        }
    }

    /// Raw worker-local state carried to the distributed controller.
    #[cfg(feature = "distributed")]
    pub fn wire_state(
        &self,
        stream_history: bool,
    ) -> Result<aiperf_results::server_metrics::ServerMetricsWireState> {
        let mut wire = match self.state.accumulator.borrow().wire_state(stream_history) {
            Ok(wire) => wire,
            Err(error) => {
                self.state.stop_after_history_failure(error);
                aiperf_results::server_metrics::ServerMetricsWireState::default()
            }
        };
        // Collection failures live beside the accumulator, not in it, so they
        // are attached here: without them a distributed run's merged report has
        // no way to say the server metrics were never collected.
        wire.attach_errors(self.error_summary());
        wire.set_history_transport(!self.state.configured_urls.is_empty(), stream_history);
        if stream_history {
            let receipt = self
                .state
                .jsonl_stream
                .borrow()
                .as_ref()
                .map(JsonlStream::status)
                .map(|status| status.receipt())
                .or_else(|| self.state.history_receipt.borrow().clone());
            if let Some(receipt) = receipt {
                wire.set_history_receipt(receipt.row_count, receipt.byte_length, receipt.failure);
            }
        }
        Ok(wire)
    }

    /// Write slim scrape records.
    pub fn write_slim_jsonl(&self, path: &Path) -> Result<()> {
        let accumulator = self.state.accumulator.borrow();
        let records = match accumulator.records() {
            Ok(records) => records,
            Err(error) => {
                self.state.stop_after_history_failure(error);
                return Ok(());
            }
        };
        if let Err(error) = write_history_jsonl(path, records, true) {
            self.state.stop_after_export_failure(error);
        }
        Ok(())
    }

    /// Write full records for Parquet rendering.
    pub fn write_parquet_wire_jsonl(&self, path: &Path) -> Result<()> {
        let accumulator = self.state.accumulator.borrow();
        let records = match accumulator.records() {
            Ok(records) => records,
            Err(error) => {
                self.state.stop_after_history_failure(error);
                return Ok(());
            }
        };
        if let Err(error) = write_history_jsonl(path, records, false) {
            self.state.stop_after_export_failure(error);
        }
        Ok(())
    }

    /// Select bounded disk history after the exclusive artifact root exists.
    pub fn activate_storage(&self, artifact_dir: &Path) -> Result<()> {
        self.state.activate_storage(artifact_dir)
    }

    /// Drive one retained record through the real private-stream producer.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn ingest_record_for_test(&self, record: ServerMetricsRecord) -> bool {
        self.state.ingest_record(record).await
    }

    /// Start collection-time slim JSONL durability after the artifact root exists.
    pub fn activate_jsonl_stream(&self, path: &Path) {
        if self.state.jsonl_stream.borrow().is_some() {
            return;
        }
        *self.state.jsonl_stream.borrow_mut() = Some(JsonlStream::spawn(
            path.to_path_buf(),
            self.state.clock.clone(),
            FlushPolicy::for_collection_interval(self.state.collection_interval_ns),
        ));
    }

    /// Preserve the rejected-scrape diagnostic stream independently of the
    /// controller's retained-history stream.
    pub fn activate_public_jsonl_stream(&self, path: &Path) {
        if self.state.public_jsonl_stream.borrow().is_some() {
            return;
        }
        *self.state.public_jsonl_stream.borrow_mut() = Some(JsonlStream::spawn(
            path.to_path_buf(),
            self.state.clock.clone(),
            FlushPolicy::for_collection_interval(self.state.collection_interval_ns),
        ));
    }

    /// Observe the run's cancellation source: a run cancelled before its
    /// final profiling phase finishes takes no final scrape.
    pub fn observe_cancellation(
        &self,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) {
        *self.state.cancellation.borrow_mut() = Some(cancellation);
    }

    /// Stop the cadence (a run that ended before its final phase finished
    /// still owns it), then flush and close the collection-time writer
    /// before canonical final export.
    pub async fn finish_jsonl_stream(&self) {
        // Stop and join producers before closing the command queue so no
        // delayed scrape can be rejected merely because shutdown began.
        self.state.cadence.stop().await;
        self.state.ingest_finished.set(true);
        self.state.ingest_tx.borrow_mut().take();
        let ingest_task = self.state.ingest_task.borrow_mut().take();
        if let Some(task) = ingest_task {
            let _ = task.await;
        }
        let mut history_stream = self.state.jsonl_stream.borrow_mut().take();
        if let Some(stream) = history_stream.as_mut() {
            stream.finish().await;
            *self.state.history_receipt.borrow_mut() = Some(stream.status().receipt());
        }
        let mut public_stream = self.state.public_jsonl_stream.borrow_mut().take();
        if let Some(stream) = public_stream.as_mut() {
            stream.finish().await;
        }
    }
}

/// Maps run-clock nanoseconds onto wall-clock epoch nanoseconds.
#[derive(Clone, Copy, Default)]
struct WallClock(Option<aiperf_core::clock::UtcMonotonicAnchor>);

impl WallClock {
    fn ns(self, clock_ns: i64) -> i64 {
        self.0
            .and_then(|anchor| anchor.utc_ns_at(clock_ns).ok())
            .unwrap_or(clock_ns)
    }

    fn stamp(self, record: &mut ServerMetricsRecord) {
        record.timestamp_ns = self.ns(record.timestamp_ns);
        record.request_sent_ns = record.request_sent_ns.map(|ns| self.ns(ns));
        record.first_byte_ns = record.first_byte_ns.map(|ns| self.ns(ns));
    }
}

/// The phase attribution carried by one scrape: the binary warmup/profiling
/// role plus, for a concrete authored phase, its full identity.
///
/// Coordinator-owned sidecars stamp the concrete phase even when worker-thread
/// proxies drive their lifecycle; the full identity distinguishes overlapping
/// phases with the same binary role.
#[derive(Clone)]
struct ScrapePhase {
    phase: Phase,
    identity: Option<Rc<PhaseIdentity>>,
}

impl ScrapePhase {
    /// This phase's attribution as one scrape carries it.
    fn new(phase: Phase, identity: Option<Rc<PhaseIdentity>>) -> Self {
        Self { phase, identity }
    }
}

/// Stamp a scrape with the concrete phase coordinates the oracle's
/// `SlimRecord` carries: `benchmark_phase`, `phase_kind`, `phase_index`,
/// `profiling_index`, and `phase_name`.
fn stamp_scrape_phase(record: &mut ServerMetricsRecord, phase: &ScrapePhase) {
    record.benchmark_phase = Some(phase.phase);
    record.phase_kind = Some(phase.phase);
    if let Some(identity) = phase.identity.as_deref() {
        record.phase_index = identity.authored_phase_index;
        record.profiling_index = identity.profiling_index;
        record.phase_name = Some(identity.phase_name.clone());
    }
}

/// The metrics-model role of one scheduling phase kind.
fn metrics_phase(kind: aiperf_workloads::timing::PhaseKind) -> Phase {
    match kind {
        aiperf_workloads::timing::PhaseKind::Warmup => Phase::Warmup,
        aiperf_workloads::timing::PhaseKind::Profiling => Phase::Profiling,
    }
}

enum IngestCommand {
    Record(
        ServerMetricsRecord,
        tokio::sync::oneshot::Sender<
            Result<bool, aiperf_results::server_metrics::ServerMetricsHistoryError>,
        >,
    ),
    Boundary(
        ServerMetricsPhaseBoundary,
        tokio::sync::oneshot::Sender<
            Result<(), aiperf_results::server_metrics::ServerMetricsHistoryError>,
        >,
    ),
}

/// Dropping a cancelled cadence loop also aborts its nested scrape task.
struct AbortInFlight(Option<JoinHandle<()>>);

impl Drop for AbortInFlight {
    fn drop(&mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }
}

impl std::ops::Deref for AbortInFlight {
    type Target = Option<JoinHandle<()>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for AbortInFlight {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ServerMetricsState {
    fn drop(&mut self) {
        self.ingest_tx.get_mut().take();
        if let Some(task) = self.ingest_task.get_mut().take() {
            task.abort();
        }
    }
}

struct ServerMetricsState {
    clock: Rc<dyn Clock>,
    wall_clock: WallClock,
    timeouts: ServerMetricsTimeouts,
    collection_interval_ns: i64,
    collection_flush_period_ns: i64,
    warmup_boundary_timeout_ns: i64,
    configured_collector_count: usize,
    configured_urls: Vec<String>,
    candidates: Vec<Rc<dyn ServerMetricsSource>>,
    active: RefCell<Vec<Rc<dyn ServerMetricsSource>>>,
    accumulator: RefCell<ServerMetricsAccumulator>,
    ingest_tx: RefCell<Option<tokio::sync::mpsc::Sender<IngestCommand>>>,
    ingest_task: RefCell<Option<JoinHandle<()>>>,
    ingest_finished: Cell<bool>,
    storage_budget: Option<(u64, u64)>,
    storage_active: Cell<bool>,
    activated: Cell<bool>,
    /// The phase cadence scrapes are attributed to, like the oracle
    /// manager's `_active_phase`: set when a phase starts, cleared when it
    /// finishes. Carries the concrete authored identity, not only the binary
    /// warmup/profiling role, so a cadence scrape records which named phase it
    /// observed.
    active_phase: RefCell<Option<ScrapePhase>>,
    /// Credit lifecycle bounds, distinct from scrape-widened phase boundaries.
    has_warmup_started: Cell<bool>,
    warmup_credit_end_ns: Cell<Option<i64>>,
    cadence: ScrapeCadence,
    jsonl_stream: RefCell<Option<JsonlStream>>,
    public_jsonl_stream: RefCell<Option<JsonlStream>>,
    /// Terminal private-history receipt retained after the stream is closed.
    history_receipt: RefCell<Option<JsonlStreamReceipt>>,
    /// The run's cancellation source; a cancelled run takes no final
    /// scrape, as the oracle's `PROFILE_CANCEL` stops its collectors first.
    cancellation: RefCell<Option<aiperf_core::clock::cancellation::RunCancellation>>,
    /// Set once the retained-history budget is exceeded: collection has
    /// stopped and no further scrape is ingested, while the rest of the run
    /// (inference requests and export) continues.
    history_failure: RefCell<Option<aiperf_results::server_metrics::ServerMetricsHistoryError>>,
    /// Run-scoped collection failures, independent of inference request errors.
    errors: RefCell<CollectionErrorState>,
    #[cfg(test)]
    ingest_test_gate: RefCell<Option<(Arc<Notify>, Arc<Notify>)>>,
}

/// Hard whole-scrape bound on the injected clock. The oracle bounds every
/// manager-initiated scrape (baseline, boundaries, final) with
/// `SERVER_METRICS.SCRAPE_TIMEOUT` and independently bounds every response-head
/// and inter-chunk read gap with `HTTP.METRICS_SCRAPE_READ_TIMEOUT`
/// (`_collect_and_process_metrics_for_phase`, `_initialize_http_client`).
/// The native transport enforces those as separate deadlines: progressing
/// chunks reset the read bound without extending this manager deadline.
const SCRAPE_TIMEOUT_NS: i64 =
    (DEFAULT_SERVER_METRICS_SCRAPE_TIMEOUT_SECONDS * 1_000_000_000.0) as i64;

/// One bounded scrape's result.
enum BoundedScrape {
    Done(std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError>),
    TimedOut,
}

/// Timing-free construction and observation of the production bounded-scrape owner.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub struct ServerMetricsScrapeProbe {
    state: Rc<ServerMetricsState>,
}

#[cfg(feature = "test-util")]
impl ServerMetricsScrapeProbe {
    /// Build the exact production scrape client policy for a native witness.
    pub fn client_config(reachability_timeout_ns: i64) -> Result<ClientConfig> {
        server_metrics_client_config(
            ServerMetricsTimeouts::from_env(reachability_timeout_ns)?.reachability_ns,
        )
    }

    /// The actual deadline budget enforced by the owning scrape implementation.
    pub const TIMEOUT_NS: i64 = SCRAPE_TIMEOUT_NS;

    /// Retain the supplied clock and source inventory in the production run state.
    pub fn new(
        clock: Rc<dyn Clock>,
        collection_interval_ns: i64,
        sources: Vec<Rc<dyn ServerMetricsSource>>,
    ) -> Result<Self> {
        Ok(Self {
            state: Rc::new(ServerMetricsState::new(
                clock,
                WallClock::default(),
                ServerMetricsTimeouts::from_env(
                    ServerMetricsTimeouts::default().reachability_ns,
                )?,
                collection_interval_ns,
                aiperf_core::protocol::sidecar_input::DEFAULT_SERVER_METRICS_COLLECTION_FLUSH_PERIOD_NS,
                aiperf_core::protocol::sidecar_input::DEFAULT_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_NS,
                sources.len(),
                sources.iter().map(|source| source.endpoint_url()).collect(),
                sources,
                aiperf_results::server_metrics::DEFAULT_MAX_SERIES,
                None,
            )),
        })
    }

    /// Derived budget used by the production warmup barrier.
    pub fn warmup_barrier_budget_ns(&self) -> i64 {
        self.state.warmup_barrier_ceiling_ns()
    }

    /// Await the actual bounded scrape; `None` identifies its deadline outcome.
    pub async fn bounded_scrape(
        &self,
        source: &Rc<dyn ServerMetricsSource>,
        mode: ServerMetricsScrapeMode,
    ) -> Option<std::result::Result<ServerMetricsScrapeOutcome, ServerMetricsError>> {
        match self.state.bounded_scrape(source, mode).await {
            BoundedScrape::Done(result) => Some(result),
            BoundedScrape::TimedOut => None,
        }
    }
}

/// Cancel owned in-flight tasks on drop.
#[derive(Default)]
struct AbortTasks(Vec<JoinHandle<()>>);

impl Drop for AbortTasks {
    fn drop(&mut self) {
        for task in &self.0 {
            task.abort();
        }
    }
}

/// The run's continuous scrape cadence: one tick loop per active source, as
/// each oracle collector runs its own `_collect_metrics_loop`. A source skips
/// a tick while its previous periodic scrape is unfinished, so it is
/// single-flight and never delays another source. Started with the first phase,
/// it suspends and drains at an active warmup boundary, restarts with the
/// successor, and stops after the final profiling scrape or at run shutdown.
/// Ordinary stopping joins the bounded in-flight scrape so accepted ingestion
/// and its private stream share one lifecycle.
#[derive(Default)]
struct ScrapeCadence {
    stopping: Cell<bool>,
    drain_on_stop: Cell<bool>,
    stop: Notify,
    loops: RefCell<Vec<JoinHandle<()>>>,
}

impl ScrapeCadence {
    fn start(&self, state: &Rc<ServerMetricsState>) {
        if !self.loops.borrow().is_empty() {
            return;
        }
        self.stopping.set(false);
        self.drain_on_stop.set(false);
        let sources = state.active.borrow().clone();
        let loops = sources
            .into_iter()
            .map(|source| {
                let state = state.clone();
                tokio::task::spawn_local(async move { state.source_cadence(source).await })
            })
            .collect();
        *self.loops.borrow_mut() = loops;
    }

    #[cfg(test)]
    fn is_running(&self) -> bool {
        !self.loops.borrow().is_empty()
    }

    /// Signal every cadence loop to stop without awaiting them.
    ///
    /// A budget failure is observed from inside a cadence task, so it cannot
    /// await [`Self::stop`] (which awaits the loops, including the caller).
    /// Setting the flag and waking the loops lets each exit at its next tick.
    fn request_stop(&self) {
        self.stopping.set(true);
        self.stop.notify_waiters();
    }

    async fn stop(&self) {
        self.stop_inner(false).await;
    }

    /// Suspend launches, drain already-started scrapes for one scrape timeout,
    /// then cancel periodic stragglers and bound their cancellation by a second.
    async fn stop_and_drain(&self) {
        self.stop_inner(true).await;
    }

    async fn stop_inner(&self, drain: bool) {
        let mut loops = AbortTasks(std::mem::take(&mut *self.loops.borrow_mut()));
        if loops.0.is_empty() {
            return;
        }
        self.drain_on_stop.set(drain);
        self.request_stop();
        for task in &mut loops.0 {
            if let Err(error) = task.await {
                tracing::warn!(error = %error, "server metrics cadence task failed");
            }
        }
        self.drain_on_stop.set(false);
    }
}

/// What capture does when its storage-backed history cannot be opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageActivation {
    /// The SQLite history opened; use it.
    Opened,
    /// This build cannot honor the storage request. Keep the in-memory history
    /// so collection continues, and label the degradation.
    MemoryFallback,
    /// Storage is compiled in but failed to open; stop collection.
    Stop,
}

/// Classify a storage-open outcome.
///
/// `StorageUnavailable` is the compile-time refusal of a build without
/// `server-metrics-storage`. Capture keeps collecting into its in-memory
/// history instead of losing every scrape; the library's storage-backed
/// history still fails closed for a direct caller. Every other failure is a
/// real backing-store failure, which keeps the existing fail-closed stop.
fn storage_activation(open: Result<(), &ServerMetricsHistoryError>) -> StorageActivation {
    match open {
        Ok(()) => StorageActivation::Opened,
        Err(ServerMetricsHistoryError::StorageUnavailable { .. }) => {
            StorageActivation::MemoryFallback
        }
        // A compiled-in store that failed to open keeps the fail-closed stop.
        Err(
            ServerMetricsHistoryError::StorageIo { .. }
            | ServerMetricsHistoryError::ByteLimitExceeded { .. },
        ) => StorageActivation::Stop,
        // Not an open outcome; treated as a real failure if it ever appears.
        Err(ServerMetricsHistoryError::SeriesLimitExceeded { .. }) => StorageActivation::Stop,
    }
}

impl ServerMetricsState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        clock: Rc<dyn Clock>,
        wall_clock: WallClock,
        timeouts: ServerMetricsTimeouts,
        collection_interval_ns: i64,
        collection_flush_period_ns: i64,
        warmup_boundary_timeout_ns: i64,
        configured_collector_count: usize,
        configured_urls: Vec<String>,
        candidates: Vec<Rc<dyn ServerMetricsSource>>,
        max_series: usize,
        storage_budget: Option<(u64, u64)>,
    ) -> Self {
        Self {
            clock,
            wall_clock,
            timeouts,
            collection_interval_ns,
            collection_flush_period_ns,
            warmup_boundary_timeout_ns,
            configured_collector_count,
            configured_urls,
            candidates,
            active: RefCell::new(Vec::new()),
            accumulator: RefCell::new(ServerMetricsAccumulator::with_max_series(max_series)),
            ingest_tx: RefCell::new(None),
            ingest_task: RefCell::new(None),
            ingest_finished: Cell::new(false),
            storage_budget,
            storage_active: Cell::new(false),
            activated: Cell::new(false),
            active_phase: RefCell::new(None),
            has_warmup_started: Cell::new(false),
            warmup_credit_end_ns: Cell::new(None),
            cadence: ScrapeCadence::default(),
            jsonl_stream: RefCell::new(None),
            public_jsonl_stream: RefCell::new(None),
            history_receipt: RefCell::new(None),
            cancellation: RefCell::new(None),
            history_failure: RefCell::new(None),
            errors: RefCell::new(CollectionErrorState::default()),
            #[cfg(test)]
            ingest_test_gate: RefCell::new(None),
        }
    }

    /// The ingest driver's command sender, starting the driver on first use.
    /// `None` once ingestion has finished.
    fn ensure_ingest_driver(self: &Rc<Self>) -> Option<tokio::sync::mpsc::Sender<IngestCommand>> {
        if self.ingest_finished.get() {
            return None;
        }
        let mut slot = self.ingest_tx.borrow_mut();
        if let Some(sender) = slot.as_ref() {
            return Some(sender.clone());
        }
        let (sender, receiver) = tokio::sync::mpsc::channel(64);
        *slot = Some(sender.clone());
        let task = tokio::task::spawn_local(run_ingest_driver(Rc::downgrade(self), receiver));
        *self.ingest_task.borrow_mut() = Some(task);
        Some(sender)
    }

    fn activate_storage(&self, artifact_dir: &Path) -> Result<()> {
        if self.storage_active.replace(true) {
            return Ok(());
        }
        let Some((max_bytes, flush_bytes)) = self.storage_budget else {
            return Ok(());
        };
        let mut accumulator = self.accumulator.borrow_mut();
        if accumulator.records()?.next().is_some() {
            tracing::warn!(
                "server metrics storage activated after ingestion; retaining the existing history"
            );
            return Ok(());
        }
        let mut storage = ServerMetricsAccumulator::with_storage(
            accumulator.max_series(),
            artifact_dir,
            max_bytes,
            flush_bytes,
        );
        let opened = storage.ensure_history_open();
        self.apply_storage_activation(&mut accumulator, storage, opened);
        Ok(())
    }

    /// Apply an open outcome to the run's history: adopt the SQLite store, keep
    /// the existing in-memory history with a labelled degradation, or stop
    /// collection after a real backing-store failure.
    fn apply_storage_activation(
        &self,
        accumulator: &mut ServerMetricsAccumulator,
        storage: ServerMetricsAccumulator,
        opened: Result<(), ServerMetricsHistoryError>,
    ) {
        match storage_activation(opened.as_ref().copied()) {
            StorageActivation::Opened => *accumulator = storage,
            StorageActivation::MemoryFallback => {
                // A build without `server-metrics-storage` can never open this
                // store. Leave the existing in-memory history in place so
                // collection continues, and label the degradation rather than
                // dropping every later scrape.
                if let Some(ServerMetricsHistoryError::StorageUnavailable { max_bytes }) =
                    opened.as_ref().err()
                {
                    self.record_storage_fallback(*max_bytes);
                }
            }
            StorageActivation::Stop => {
                if let Err(error) = opened {
                    self.stop_after_history_failure(error);
                }
            }
        }
    }

    /// Record the labelled degradation for a run that kept collecting in
    /// memory because this build cannot honor its storage-backed history.
    fn record_storage_fallback(&self, max_bytes: u64) {
        tracing::warn!(
            max_bytes,
            "server metrics history storage is unavailable in this build; continuing with \
             the in-memory history and labelling the run as degraded"
        );
        self.record_collection_error(ReportError {
            code: None,
            error_type: STORAGE_UNAVAILABLE_ERROR_TYPE.to_owned(),
            message: format!(
                "Server metrics history storage is unavailable: this build was compiled \
                 without the `server-metrics-storage` feature. Collection continued with an \
                 unbounded in-memory history, so server metrics are retained but not bounded \
                 by the {max_bytes}-byte storage budget."
            ),
            cause: None,
            cause_chain: None,
            count: 1,
            projection_parts: Vec::new(),
        });
    }

    fn cancellation_token(&self) -> Option<aiperf_core::clock::cancellation::RunCancellation> {
        self.cancellation.borrow().clone()
    }

    /// Count one collection failure for the run's summary.
    fn record_collection_error(&self, error: ReportError) {
        self.errors.borrow_mut().record(error);
    }

    /// One source's cadence: offer a scrape now, then one every collection
    /// interval measured from the previous tick. A busy source skips its tick,
    /// matching the oracle's single `_collection_task` guard. Each scrape is
    /// attributed to the phase active when it starts, as the oracle captures
    /// its phase identity before awaiting the collection.
    async fn source_cadence(self: Rc<Self>, source: Rc<dyn ServerMetricsSource>) {
        let mut in_flight = AbortInFlight(None);
        let mut next_tick_ns = self.clock.now_ns();
        loop {
            // Register for the stop signal before checking the flag, so a
            // stop issued between ticks is never missed until the next tick.
            let stopped = self.cadence.stop.notified();
            tokio::pin!(stopped);
            stopped.as_mut().enable();
            if self.cadence.stopping.get() || !self.is_active(&source) {
                break;
            }
            if in_flight.as_ref().is_some_and(|task| task.is_finished())
                && let Some(task) = in_flight.take()
            {
                let _ = task.await;
            }
            let tick_ns = next_tick_ns;
            if in_flight.is_none() {
                let phase = self.active_phase.borrow().clone();
                let state = self.clone();
                let scraped = source.clone();
                *in_flight = Some(tokio::task::spawn_local(async move {
                    state.cadence_scrape(&scraped, phase).await;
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
        if self.cadence.drain_on_stop.get() {
            if let Some(mut task) = in_flight.take() {
                let timeout = self.clock.clone().sleep(self.timeouts.scrape_ns);
                tokio::pin!(timeout);
                tokio::select! {
                    biased;
                    result = &mut task => {
                        let _ = result;
                    }
                    () = &mut timeout => {
                        if !task.is_finished() {
                            task.abort();
                        }
                        let _ = task.await;
                    }
                }
            }
        } else if let Some(task) = in_flight.take() {
            // Ordinary stop joins the bounded scrape and its ingestion reply.
            let _ = task.await;
        }
    }

    /// One cadence scrape of `source`, ingested under the phase captured at
    /// its start.
    async fn cadence_scrape(
        self: &Rc<Self>,
        source: &Rc<dyn ServerMetricsSource>,
        phase: Option<ScrapePhase>,
    ) {
        match self
            .bounded_scrape(source, ServerMetricsScrapeMode::Continuous)
            .await
        {
            BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Record(mut record))) => {
                if let Some(phase) = phase.as_ref() {
                    stamp_scrape_phase(&mut record, phase);
                }
                let _ = self.ingest_record(record).await;
            }
            BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Empty)) => {}
            BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Disabled)) => {
                self.remove_source(source)
            }
            BoundedScrape::Done(Err(error)) => {
                tracing::warn!(
                    source = %source.endpoint_url(),
                    error = %error,
                    "server metrics cadence scrape failed"
                );
                self.record_collection_error(collection_error(&source.endpoint_url(), &error));
                if error.is_incompatible() {
                    self.remove_source(source);
                }
            }
            BoundedScrape::TimedOut => {
                tracing::warn!(
                    source = %source.endpoint_url(),
                    timeout_s = self.timeouts.scrape_ns as f64 / 1_000_000_000.0,
                    "server metrics cadence scrape timed out"
                );
                self.record_collection_error(scrape_timeout_error(
                    &source.endpoint_url(),
                    self.timeouts.scrape_ns,
                ));
            }
        }
    }

    /// Run one scrape under its whole-request deadline, including activation reachability.
    async fn bounded_scrape(
        &self,
        source: &Rc<dyn ServerMetricsSource>,
        mode: ServerMetricsScrapeMode,
    ) -> BoundedScrape {
        let deadline = self.clock.clone().sleep(self.timeouts.budget(mode));
        let scrape = source.scrape(mode);
        tokio::pin!(deadline);
        tokio::pin!(scrape);
        tokio::select! {
            biased;
            result = &mut scrape => BoundedScrape::Done(result),
            () = &mut deadline => BoundedScrape::TimedOut,
        }
    }

    /// Scrape every active source once as a forced boundary snapshot for
    /// `phase` and return the records by endpoint. A failed or timed-out
    /// scrape keeps the source, as the oracle keeps its collector; only an
    /// incompatible endpoint is dropped.
    async fn scrape_boundary(
        self: &Rc<Self>,
        phase: &ScrapePhase,
        which: &'static str,
    ) -> BTreeMap<String, ServerMetricsRecord> {
        // A run whose retained-history budget is exhausted has stopped
        // collecting; a later barrier must not smuggle in series the local
        // history rejected.
        if self.history_failure.borrow().is_some() {
            return BTreeMap::new();
        }
        let sources = self.active.borrow().clone();
        let mut records = BTreeMap::new();
        for source in sources {
            if self.history_failure.borrow().is_some() {
                break;
            }
            match self
                .bounded_scrape(&source, ServerMetricsScrapeMode::Boundary)
                .await
            {
                BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Record(mut record))) => {
                    stamp_scrape_phase(&mut record, phase);
                    // Boundary windows and stored samples must use the same
                    // epoch coordinate; ingestion stamps its own copy below.
                    let mut boundary_record = record.clone();
                    self.wall_clock.stamp(&mut boundary_record);
                    // Only a retained scrape becomes a boundary snapshot: a
                    // rejected scrape must not reach the phase summary through
                    // the boundary path, which bypasses the history Vec.
                    if self.ingest_record(record).await {
                        records.insert(boundary_record.endpoint_url.clone(), boundary_record);
                    } else if self.history_failure.borrow().is_some() {
                        break;
                    }
                }
                BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Empty)) => {}
                BoundedScrape::Done(Ok(ServerMetricsScrapeOutcome::Disabled)) => {
                    self.remove_source(&source)
                }
                BoundedScrape::Done(Err(error)) => {
                    tracing::warn!(
                        source = %source.endpoint_url(),
                        error = %error,
                        boundary = which,
                        "server metrics boundary scrape failed"
                    );
                    self.record_collection_error(collection_error(&source.endpoint_url(), &error));
                    if error.is_incompatible() {
                        self.remove_source(&source);
                    }
                }
                BoundedScrape::TimedOut => {
                    tracing::warn!(
                        source = %source.endpoint_url(),
                        boundary = which,
                        timeout_s = self.timeouts.scrape_ns as f64 / 1_000_000_000.0,
                        "server metrics boundary scrape timed out"
                    );
                    self.record_collection_error(scrape_timeout_error(
                        &source.endpoint_url(),
                        self.timeouts.scrape_ns,
                    ));
                }
            }
        }
        records
    }

    fn is_active(&self, source: &Rc<dyn ServerMetricsSource>) -> bool {
        self.active
            .borrow()
            .iter()
            .any(|active| Rc::ptr_eq(active, source))
    }

    fn has_active_sources(&self) -> bool {
        !self.active.borrow().is_empty()
    }

    fn warmup_barrier_budget_ns(&self) -> i64 {
        self.warmup_barrier_budget_for_collectors(self.active.borrow().len())
    }

    /// Fallback for direct sidecar tests that drive finish without START.
    /// Production reconciliation uses the all-group maximum published through
    /// the START phaser, which also covers independently discovered endpoints.
    fn warmup_barrier_ceiling_ns(&self) -> i64 {
        self.warmup_barrier_budget_for_collectors(self.configured_collector_count)
    }

    fn warmup_barrier_budget_for_collectors(&self, collector_count: usize) -> i64 {
        if self.warmup_boundary_timeout_ns > 0 {
            return self.warmup_boundary_timeout_ns;
        }
        let collectors = collector_count.max(1) as i64;
        self.collection_flush_period_ns.saturating_add(
            self.timeouts
                .scrape_ns
                .saturating_mul(collectors.saturating_add(2))
                .saturating_add(5_000_000_000),
        )
    }

    fn remove_source(&self, removed: &Rc<dyn ServerMetricsSource>) {
        self.active
            .borrow_mut()
            .retain(|source| !Rc::ptr_eq(source, removed));
    }

    /// Ingest one scrape, returning whether the retained history kept it.
    ///
    /// The collection-time JSONL stream receives the scrape that trips the
    /// budget, as the oracle's processors run independently of its history
    /// store; this preserves the live prefix if the process dies before
    /// finalization. The canonical final `server_metrics_export.jsonl` is
    /// rewritten from the retained records and so omits that one scrape (a
    /// recorded one-scrape divergence on the budget-failure path).
    async fn ingest_record(self: &Rc<Self>, mut record: ServerMetricsRecord) -> bool {
        // Once the retained-history budget is exceeded, collection has stopped
        // and no later scrape is charged to the incomplete history.
        if self.history_failure.borrow().is_some() {
            return false;
        }
        if self.ingest_finished.get() {
            return false;
        }
        let Some(sender) = self.ensure_ingest_driver() else {
            return false;
        };
        self.wall_clock.stamp(&mut record);
        let (reply, response) = tokio::sync::oneshot::channel();
        if sender
            .send(IngestCommand::Record(record.clone(), reply))
            .await
            .is_err()
        {
            self.stop_after_export_failure(anyhow::anyhow!("ingest driver closed"));
            return false;
        }
        match response.await {
            Ok(Ok(retained)) => retained,
            Ok(Err(error)) => {
                self.stop_after_history_failure(error);
                false
            }
            Err(_) => {
                self.stop_after_export_failure(anyhow::anyhow!("ingest driver closed"));
                false
            }
        }
    }

    /// Stream ingestion evidence independently of waiter survival. Private
    /// history is retention-gated; the public diagnostic stream also receives
    /// the scrape that trips a storage or series budget.
    async fn stream_ingested_record(&self, record: &ServerMetricsRecord, retained: bool) {
        // Base64-delimited MessagePack preserves every f64 and Option field,
        // including NaN, infinities and signed zero. Only a retained scrape may
        // cross this boundary; duplicates remain visible.
        let row = retained
            .then(|| {
                rmp_serde::to_vec(record).map(|payload| {
                    use base64::Engine as _;
                    base64::engine::general_purpose::STANDARD
                        .encode(payload)
                        .into_bytes()
                })
            })
            .transpose();
        // Duplicate suppression applies to retained public history. A rejected
        // scrape is diagnostic evidence and must be streamed even when its
        // exposition repeats the previous accepted row.
        let public_row = (!retained || !record.is_duplicate)
            .then(|| serde_json::to_vec(&SlimRecordRow::new(record)))
            .transpose();
        let sender = self.jsonl_stream.borrow().as_ref().map(JsonlStream::sender);
        let public_sender = self
            .public_jsonl_stream
            .borrow()
            .as_ref()
            .map(JsonlStream::sender);
        if let Some(sender) = sender {
            match row {
                Ok(Some(row)) => sender.send_rows(vec![row]).await,
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(error = %error, "server metrics private history row serialization failed")
                }
            }
        }
        if let Some(sender) = public_sender {
            match public_row {
                Ok(Some(row)) => sender.send_rows(vec![row]).await,
                Ok(None) => {}
                Err(error) => {
                    tracing::warn!(error = %error, "server metrics public JSONL row serialization failed")
                }
            }
        }
        let writer_failure = self
            .jsonl_stream
            .borrow()
            .as_ref()
            .map(JsonlStream::status)
            .and_then(|status| status.receipt().failure);
        if let Some(detail) = writer_failure {
            self.stop_after_history_failure(
                aiperf_results::server_metrics::ServerMetricsHistoryError::StorageIo {
                    max_bytes: self.storage_budget.map_or(
                        aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                        |(max, _)| max,
                    ),
                    detail: format!("private server-metrics history writer: {detail}"),
                },
            );
        }
    }

    async fn enqueue_boundary(
        self: &Rc<Self>,
        boundary: ServerMetricsPhaseBoundary,
    ) -> Result<(), aiperf_results::server_metrics::ServerMetricsHistoryError> {
        let closed = || aiperf_results::server_metrics::ServerMetricsHistoryError::StorageIo {
            max_bytes: self.storage_budget.map_or(
                aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                |(max, _)| max,
            ),
            detail: "ingest driver is closed".to_owned(),
        };
        if self.ingest_finished.get() {
            return Err(closed());
        }
        let sender = self.ensure_ingest_driver().ok_or_else(closed)?;
        let (reply, response) = tokio::sync::oneshot::channel();
        sender
            .send(IngestCommand::Boundary(boundary, reply))
            .await
            .map_err(
                |_| aiperf_results::server_metrics::ServerMetricsHistoryError::StorageIo {
                    max_bytes: self.storage_budget.map_or(
                        aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                        |(max, _)| max,
                    ),
                    detail: "ingest driver closed".to_owned(),
                },
            )?;
        response.await.map_err(|_| {
            aiperf_results::server_metrics::ServerMetricsHistoryError::StorageIo {
                max_bytes: self.storage_budget.map_or(
                    aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                    |(max, _)| max,
                ),
                detail: "ingest driver closed".to_owned(),
            }
        })?
    }

    /// Preserve a typed history-read failure and classify export I/O or
    /// serialization failures with the same configured resource budget.
    fn stop_after_export_failure(&self, error: anyhow::Error) {
        let error = match error
            .downcast::<aiperf_results::server_metrics::ServerMetricsHistoryError>()
        {
            Ok(error) => error,
            Err(error) => aiperf_results::server_metrics::ServerMetricsHistoryError::StorageIo {
                max_bytes: self.storage_budget.map_or(
                    aiperf_core::protocol::sidecar_input::DEFAULT_STORAGE_MAX_BYTES,
                    |(max, _)| max,
                ),
                detail: format!("export retained server-metrics history: {error:#}"),
            },
        };
        self.stop_after_history_failure(error);
    }

    /// Stop collection after the retained-history budget is exceeded, as the
    /// oracle's manager does on `ServerMetricsStorageError`: warn once, drop
    /// every collector, and leave inference requests and export running.
    fn stop_after_history_failure(
        &self,
        error: aiperf_results::server_metrics::ServerMetricsHistoryError,
    ) {
        let mut failure = self.history_failure.borrow_mut();
        if failure.is_some() {
            return;
        }
        tracing::warn!(
            error = %error,
            "Server metrics collection stopped after a resource failure. \
             Inference request processing and export continue; server metrics \
             are incomplete."
        );
        self.errors.borrow_mut().record(ReportError {
            code: None,
            error_type: "server_metrics_collection_stopped".to_owned(),
            message: format!(
                "Server metrics collection stopped after a resource failure: {error}. Inference request processing and export continue; server metrics are incomplete."
            ),
            cause: None,
            cause_chain: None,
            count: 1,
            projection_parts: Vec::new(),
        });
        *failure = Some(error);
        drop(failure);
        self.active.borrow_mut().clear();
        self.cadence.request_stop();
    }
}

async fn run_ingest_driver(
    state: std::rc::Weak<ServerMetricsState>,
    mut receiver: tokio::sync::mpsc::Receiver<IngestCommand>,
) {
    while let Some(command) = receiver.recv().await {
        let Some(state) = state.upgrade() else {
            break;
        };
        match command {
            IngestCommand::Record(record, reply) => {
                #[cfg(test)]
                let test_gate = state.ingest_test_gate.borrow_mut().take();
                #[cfg(test)]
                if let Some((entered, release)) = test_gate {
                    entered.notify_one();
                    release.notified().await;
                }
                let already_failed = state.history_failure.borrow().is_some();
                let result = if already_failed {
                    Ok(false)
                } else if state.accumulator.borrow().has_pending_history() {
                    state
                        .accumulator
                        .borrow_mut()
                        .ingest_record(record.clone())
                        .map(|()| true)
                } else if state.accumulator.borrow().has_storage_history() {
                    let prepared = state
                        .accumulator
                        .borrow_mut()
                        .prepare_shared_ingest(record.clone());
                    match prepared {
                        Ok(operation) => {
                            let outcome = operation.execute().await;
                            state
                                .accumulator
                                .borrow_mut()
                                .complete_shared_ingest(outcome)
                                .map(|()| true)
                        }
                        Err(error) => Err(error),
                    }
                } else {
                    state
                        .accumulator
                        .borrow_mut()
                        .ingest_record(record.clone())
                        .map(|()| true)
                };
                if let Err(error) = &result {
                    state.stop_after_history_failure(error.clone());
                }
                if !already_failed {
                    state
                        .stream_ingested_record(&record, matches!(result, Ok(true)))
                        .await;
                }
                // A cancelled waiter does not change the accepted write or its
                // durability evidence, and is not a storage failure.
                let _ = reply.send(result);
            }
            IngestCommand::Boundary(boundary, reply) => {
                let operation = state
                    .accumulator
                    .borrow()
                    .prepare_shared_phase_boundary(&boundary);
                let result = operation.execute().await;
                if result.is_ok() {
                    state
                        .accumulator
                        .borrow_mut()
                        .complete_phase_boundary(boundary);
                } else if let Err(error) = &result {
                    state.stop_after_history_failure(error.clone());
                }
                let _ = reply.send(result);
            }
        }
    }
}

/// One phase's view of the run's collector: its boundary scrapes and, for
/// the run's final phase, the end-of-run sequence.
#[derive(Clone)]
struct ServerMetricsPhaseSidecar {
    state: Rc<ServerMetricsState>,
    phase: Phase,
    /// The concrete authored identity this sidecar's scrapes belong to.
    identity: Option<Rc<PhaseIdentity>>,
    is_final_phase: bool,
    start_records: Rc<RefCell<BTreeMap<String, ServerMetricsRecord>>>,
    started: Rc<Cell<bool>>,
    finished: Rc<Cell<bool>>,
    phase_start_ns: Rc<Cell<Option<i64>>>,
    phase_end_ns: Rc<Cell<Option<i64>>>,
    phase_end_run_ns: Rc<Cell<Option<i64>>>,
}

impl ServerMetricsPhaseSidecar {
    fn new(
        state: Rc<ServerMetricsState>,
        phase: Phase,
        identity: Option<Rc<PhaseIdentity>>,
        is_final_phase: bool,
    ) -> Self {
        Self {
            state,
            phase,
            identity,
            is_final_phase,
            start_records: Rc::new(RefCell::new(BTreeMap::new())),
            started: Rc::new(Cell::new(false)),
            finished: Rc::new(Cell::new(false)),
            phase_start_ns: Rc::new(Cell::new(None)),
            phase_end_ns: Rc::new(Cell::new(None)),
            phase_end_run_ns: Rc::new(Cell::new(None)),
        }
    }

    /// This sidecar's scrape attribution.
    fn scrape_phase(&self) -> ScrapePhase {
        ScrapePhase::new(self.phase, self.identity.clone())
    }

    /// The oracle's scrape schedule around one phase start: the first phase
    /// activates the collector (`PROFILE_CONFIGURE`'s reachability probe and
    /// baseline scrape), every phase takes its
    /// START boundary scrape (`BaselineKind.START`),
    /// and the first phase starts the run's one cadence (`PROFILE_START`'s
    /// `collector.start()`), which later phases restart after warmup suspension.
    async fn start_inner(&self) -> Result<()> {
        if self.started.replace(true) {
            return Ok(());
        }
        if self.state.history_failure.borrow().is_some() {
            return Ok(());
        }
        if !self.state.activated.replace(true) {
            self.activate().await;
        }
        if !self.state.has_active_sources() {
            return Ok(());
        }
        *self.state.active_phase.borrow_mut() = Some(self.scrape_phase());
        *self.start_records.borrow_mut() = self
            .state
            .scrape_boundary(&self.scrape_phase(), "start")
            .await;
        self.state.cadence.start(&self.state);
        Ok(())
    }

    /// Probe every candidate with its first scrape (which doubles as the
    /// oracle's configure-time baseline) and keep the sources that answer.
    async fn activate(&self) {
        let sources = self.state.candidates.clone();
        let configured = sources.len();
        let mut successful = Vec::new();
        let mut unreachable = Vec::new();
        // Reachable sources whose baseline capture failed, warned after the
        // baseline notice as the oracle orders them.
        let mut baseline_failures = Vec::new();
        // The oracle's probe is a GET answered only by exactly 200
        // (`status == 200`).
        for source in sources {
            if self.state.history_failure.borrow().is_some() {
                break;
            }
            let result = match self
                .state
                .bounded_scrape(&source, ServerMetricsScrapeMode::Activation)
                .await
            {
                BoundedScrape::Done(result) => result,
                // A probe that stalls past the deadline is unreachable.
                BoundedScrape::TimedOut => {
                    unreachable.push(source.endpoint_url());
                    tracing::debug!(
                        source = %source.endpoint_url(),
                        "server metrics skipped unreachable source: probe timed out"
                    );
                    continue;
                }
            };
            match result {
                Ok(ServerMetricsScrapeOutcome::Record(mut record)) => {
                    stamp_scrape_phase(&mut record, &self.scrape_phase());
                    if self.state.ingest_record(record).await {
                        successful.push(source);
                    }
                    // The budget is exhausted: stop probing the rest, as the
                    // oracle disables every collector on a storage failure.
                    if self.state.history_failure.borrow().is_some() {
                        break;
                    }
                }
                Ok(ServerMetricsScrapeOutcome::Empty) => successful.push(source),
                Ok(ServerMetricsScrapeOutcome::Disabled) => {}
                // Oracle log levels: an
                // unreachable endpoint probes at DEBUG — a mistyped or absent
                // endpoint is configuration hygiene, not a run defect — while
                // a reachable endpoint whose baseline capture fails (non
                // Prometheus content, malformed exposition) WARNs.
                Err(error) => {
                    if error.is_incompatible() || matches!(error, ServerMetricsError::Parse { .. })
                    {
                        baseline_failures.push((source.endpoint_url(), error));
                    } else {
                        unreachable.push(source.endpoint_url());
                        tracing::debug!(
                            source = %source.endpoint_url(),
                            error = %error,
                            "server metrics skipped unreachable source"
                        );
                    }
                }
            }
        }
        // The oracle probes every endpoint first and announces the baseline
        // capture only once at least one answered (`_profile_configure_command`);
        // a run with no reachable `/metrics`
        // never prints it. The native probe doubles as the baseline, so the
        // notice follows the probes, ahead of the baseline-failure warnings.
        if !successful.is_empty() || !baseline_failures.is_empty() {
            aiperf_core::oracle_log!(ServerMetricsCapturingBaseline);
        }
        for (source, error) in baseline_failures {
            tracing::warn!(
                source = %source,
                error = %error,
                "server metrics failed to capture baseline from reachable source"
            );
            self.state
                .record_collection_error(collection_error(&source, &error));
        }
        // A budget failure during the probe has already stopped collection and
        // emitted the budget warning. Announce no collector set (which would
        // contradict that warning) and leave `active` empty so no cadence or
        // barrier scrape runs.
        if self.state.history_failure.borrow().is_some() {
            return;
        }
        // The oracle's controller-level summary: the
        // per-endpoint DEBUG detail above, then the summary at default
        // verbosity. Display URLs are credential-free by construction
        // (aiperf_core::model::exchange::redact::redact_url). A partition owning no URLs (more
        // worker groups than endpoints) stays quiet.
        if configured > 0 {
            if successful.is_empty() {
                aiperf_core::oracle_log!(ServerMetricsStatus::Disabled {
                    reason: Some("no Prometheus endpoints reachable"),
                });
            } else {
                aiperf_core::oracle_log!(ServerMetricsStatus::Enabled {
                    reachable: successful.len(),
                    configured,
                });
                if !unreachable.is_empty() {
                    aiperf_core::oracle_log!(UnreachableEndpoints {
                        endpoints: &unreachable,
                    });
                }
                aiperf_core::oracle_log!(ServerMetricsCollectorsStarted {
                    count: successful.len(),
                });
            }
        }
        *self.state.active.borrow_mut() = successful;
    }

    /// Whether this phase's completion takes the post-finish final scrape,
    /// the oracle's `PROFILE_COMPLETE` scrape
    /// (`_capture_profile_complete_scrape`): only the final configured phase,
    /// and only when it is a profiling phase, so a later phase's traffic can
    /// never land in it; a run already cancelled takes none, as the oracle's
    /// `PROFILE_CANCEL` stops its collectors first.
    fn takes_final_scrape(&self) -> bool {
        self.phase == Phase::Profiling && self.is_final_phase && !self.is_cancelled()
    }

    fn is_cancelled(&self) -> bool {
        self.state
            .cancellation
            .borrow()
            .as_ref()
            .is_some_and(aiperf_core::clock::cancellation::RunCancellation::is_cancelled)
    }

    /// Wait out only the unelapsed portion of the configured settling window.
    /// Returns false when run cancellation skips the wait.
    async fn wait_for_flush(&self) -> bool {
        if self.is_cancelled() {
            return false;
        }
        let flush_ns = self.state.collection_flush_period_ns;
        if flush_ns == 0 {
            return true;
        }
        let end_ns = self
            .phase_end_run_ns
            .get()
            .unwrap_or_else(|| self.state.clock.now_ns());
        let deadline_ns = end_ns.saturating_add(flush_ns);
        let remaining_ns = deadline_ns.saturating_sub(self.state.clock.now_ns());
        if remaining_ns <= 0 {
            return true;
        }
        aiperf_core::oracle_log!(ServerMetricsFlushWait {
            seconds: remaining_ns as f64 / 1_000_000_000.0,
            reason: match self.phase {
                Phase::Warmup => "warmup phase complete",
                _ => "profiling complete",
            },
        });
        let sleep = self.state.clock.clone().sleep_until(deadline_ns);
        let cancelled = async {
            match self.state.cancellation_token() {
                Some(cancellation) => cancellation.cancelled().await,
                None => std::future::pending().await,
            }
        };
        tokio::pin!(sleep);
        tokio::pin!(cancelled);
        tokio::select! {
            biased;
            () = &mut cancelled => false,
            () = &mut sleep => !self.is_cancelled(),
        }
    }

    /// Flush before the END baseline. Cancellation can shorten only the flush
    /// wait: once the END scrape begins, this one future owns it to completion
    /// so no endpoint can be scraped or ingested twice. As in the oracle, the
    /// acknowledgement budget starts after this baseline, before drain and
    /// final scrapes.
    async fn prepare_active_warmup(&self) -> BTreeMap<String, ServerMetricsRecord> {
        self.wait_for_flush().await;
        self.state
            .scrape_boundary(&self.scrape_phase(), "end")
            .await
    }

    /// Suspend new periodic scrapes, drain those already started, and take the
    /// final warmup-tagged scrape. The next phase's START restarts cadence only
    /// after its identity is installed.
    async fn finish_active_warmup(
        &self,
        end_records: &mut BTreeMap<String, ServerMetricsRecord>,
    ) -> Result<()> {
        self.state.cadence.stop_and_drain().await;
        aiperf_core::oracle_log!(ServerMetricsFinalScrape::Warmup);
        end_records.extend(
            self.state
                .scrape_boundary(&self.scrape_phase(), "warmup complete")
                .await,
        );
        self.complete_finish(std::mem::take(end_records)).await
    }

    async fn finish_regular(&self) -> Result<()> {
        if self.phase == Phase::Warmup && self.is_cancelled() {
            let end_records = self
                .state
                .scrape_boundary(&self.scrape_phase(), "end")
                .await;
            self.state.cadence.stop().await;
            return self.complete_finish(end_records).await;
        }
        let mut end_records = self
            .state
            .scrape_boundary(&self.scrape_phase(), "end")
            .await;
        if self.takes_final_scrape()
            && self.state.has_active_sources()
            && self.wait_for_flush().await
            && self.takes_final_scrape()
        {
            aiperf_core::oracle_log!(ServerMetricsFinalScrape::Profiling);
            end_records.extend(
                self.state
                    .scrape_boundary(&self.scrape_phase(), "final")
                    .await,
            );
        }
        if self.is_final_phase {
            self.state.cadence.stop().await;
        }
        self.complete_finish(end_records).await
    }

    /// Cancellation skips the flush, drain and final capture, but retains the
    /// END baseline already required for any later phase attribution.
    async fn finish_cancelled_warmup(
        &self,
        end_records: BTreeMap<String, ServerMetricsRecord>,
    ) -> Result<()> {
        self.state.cadence.stop().await;
        self.complete_finish(end_records).await
    }

    async fn complete_finish(
        &self,
        end_records: BTreeMap<String, ServerMetricsRecord>,
    ) -> Result<()> {
        let state = &self.state;
        let is_active_phase = state.active_phase.borrow().as_ref().is_some_and(|active| {
            active.phase == self.phase
                && match (active.identity.as_ref(), self.identity.as_ref()) {
                    (Some(active), Some(owner)) => Rc::ptr_eq(active, owner),
                    (None, None) => true,
                    _ => false,
                }
        });
        if is_active_phase {
            *state.active_phase.borrow_mut() = None;
        }

        let start_records = self.start_records.borrow().clone();
        let start_ns = self.phase_start_ns.get();
        let end_ns = self.phase_end_ns.get();
        if let (Some(start_ns), Some(end_ns)) = (start_ns, end_ns) {
            // Include boundary scrapes in the reported phase window so short
            // phases remain visible to summary and Parquet filtering.
            let start_ns = start_records
                .values()
                .map(|record| record.timestamp_ns)
                .fold(start_ns, i64::min);
            let end_ns = end_records
                .values()
                .map(|record| record.timestamp_ns)
                .fold(end_ns, i64::max);
            if let Err(error) = state
                .enqueue_boundary(ServerMetricsPhaseBoundary {
                    phase: self.phase,
                    start_ns,
                    end_ns,
                    start_records,
                    end_records,
                })
                .await
            {
                state.stop_after_history_failure(error);
            }
        }
        Ok(())
    }

    /// A runtime-active warmup has one fail-closed barrier. Cancellation wins
    /// over both timeout and completion; timeout stops collection and returns
    /// an error before the phase orchestrator can construct the next runner.
    async fn finish_inner(&self) -> Result<()> {
        if self.finished.replace(true) {
            return Ok(());
        }
        if self.phase != Phase::Warmup || !self.state.has_active_sources() || self.is_cancelled() {
            return self.finish_regular().await;
        }

        let mut end_records = self.prepare_active_warmup().await;
        if self.is_cancelled() {
            return self.finish_cancelled_warmup(end_records).await;
        }

        let budget_ns = self.state.warmup_barrier_budget_ns();
        let budget_start_ns = self.state.clock.now_ns();
        let timeout = self
            .state
            .clock
            .clone()
            .sleep_until(budget_start_ns.saturating_add(budget_ns));
        let cancelled = async {
            match self.state.cancellation_token() {
                Some(cancellation) => cancellation.cancelled().await,
                None => std::future::pending().await,
            }
        };
        tokio::pin!(timeout);
        tokio::pin!(cancelled);
        enum BarrierOutcome {
            Finished(Result<()>),
            Cancelled,
            TimedOut,
        }
        let outcome = {
            let finish = self.finish_active_warmup(&mut end_records);
            tokio::pin!(finish);
            tokio::select! {
                biased;
                () = &mut cancelled => BarrierOutcome::Cancelled,
                result = &mut finish => BarrierOutcome::Finished(result),
                () = &mut timeout => BarrierOutcome::TimedOut,
            }
        };
        match outcome {
            BarrierOutcome::Finished(result) => result,
            BarrierOutcome::Cancelled => self.finish_cancelled_warmup(end_records).await,
            BarrierOutcome::TimedOut => {
                self.state.cadence.stop().await;
                anyhow::bail!(
                    "server metrics warmup boundary timed out after {:.1}s; profiling was not started",
                    budget_ns as f64 / 1_000_000_000.0
                )
            }
        }
    }
}

impl ScheduledPhaseSidecar for ServerMetricsPhaseSidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let sidecar = self.clone();
        Box::pin(async move { sidecar.start_inner().await })
    }

    fn on_phase_start(&self, timestamp_ns: i64) {
        if self.phase == Phase::Warmup {
            self.state.has_warmup_started.set(true);
        }
        self.phase_start_ns
            .set(Some(self.state.wall_clock.ns(timestamp_ns)));
    }

    fn on_phase_end(&self, timestamp_ns: i64) {
        if self.phase == Phase::Warmup {
            let end_ns = self.state.wall_clock.ns(timestamp_ns);
            self.state.warmup_credit_end_ns.set(Some(
                self.state
                    .warmup_credit_end_ns
                    .get()
                    .map_or(end_ns, |previous| previous.max(end_ns)),
            ));
        }
        self.phase_end_run_ns.set(Some(timestamp_ns));
        self.phase_end_ns
            .set(Some(self.state.wall_clock.ns(timestamp_ns)));
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let sidecar = self.clone();
        Box::pin(async move { sidecar.finish_inner().await })
    }
}

/// Preserve the distributed participant when discovery/configuration produced
/// no collector resource. This is coordination state only: no endpoint,
/// artifact, or runtime-active collection is fabricated.
pub fn distributed_warmup_boundary_sidecar_without_collectors(
    phase_name: String,
    spec: &ServerMetricsSpec,
    clock: Rc<dyn Clock>,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
) -> Result<Rc<dyn ScheduledPhaseSidecar>> {
    let timeouts = ServerMetricsTimeouts::from_env(spec.reachability_timeout_ns)?;
    let state = Rc::new(ServerMetricsState::new(
        clock,
        WallClock(None),
        timeouts,
        spec.collection_interval_ns,
        spec.collection_flush_period_ns,
        spec.warmup_boundary_timeout_ns,
        spec.urls.len(),
        Vec::new(),
        Vec::new(),
        spec.max_series
            .unwrap_or(aiperf_results::server_metrics::DEFAULT_MAX_SERIES),
        None,
    ));
    if let Some(cancellation) = cancellation {
        *state.cancellation.borrow_mut() = Some(cancellation);
    }
    Ok(Rc::new(DistributedWarmupBoundarySidecar {
        state,
        phase_name,
        shared_budget_ns: Rc::new(Cell::new(None)),
    }))
}

struct DistributedWarmupBoundarySidecar {
    state: Rc<ServerMetricsState>,
    phase_name: String,
    shared_budget_ns: Rc<Cell<Option<i64>>>,
}

fn distributed_warmup_is_cancelled(state: &ServerMetricsState) -> bool {
    state
        .cancellation
        .borrow()
        .as_ref()
        .is_some_and(aiperf_core::clock::cancellation::RunCancellation::is_cancelled)
}

async fn await_warmup_cancellation(state: &ServerMetricsState) {
    match state.cancellation_token() {
        Some(cancellation) => cancellation.cancelled().await,
        None => std::future::pending().await,
    }
}

/// Send one vote unless cancellation wins. Dropping the local send future skips
/// the remaining worker-side barrier; controller cancellation owns any vote that
/// may already have committed remotely.
async fn send_warmup_gate_signal(
    state: Rc<ServerMetricsState>,
    hooks: std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
    gate: &str,
    signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
) -> Option<Result<()>> {
    let send = hooks.send_controller_phase_signal(gate, signal);
    let cancelled = await_warmup_cancellation(&state);
    tokio::pin!(send);
    tokio::pin!(cancelled);
    tokio::select! {
        biased;
        () = &mut cancelled => None,
        result = &mut send => Some(result),
    }
}

async fn send_and_resolve_warmup_gate(
    state: Rc<ServerMetricsState>,
    gate: String,
    signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    budget_ceiling_ns: i64,
    wait_for_release: bool,
) -> Result<()> {
    if distributed_warmup_is_cancelled(&state) {
        return Ok(());
    }
    let hooks = crate::kernel::distributed_hooks::global_distributed_hooks()
        .ok_or_else(|| anyhow!("distributed warmup gate has no controller transport"))?;
    // A send result, including Err, does not prove whether the controller
    // committed the vote. Always reconcile the authoritative gate outcome.
    let Some(send_result) =
        send_warmup_gate_signal(state.clone(), hooks.clone(), &gate, signal).await
    else {
        return Ok(());
    };
    let mut abort_failed = false;
    if send_result.is_err() && !distributed_warmup_is_cancelled(&state) {
        let Some(abort_result) = send_warmup_gate_signal(
            state.clone(),
            hooks.clone(),
            &gate,
            crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Abort,
        )
        .await
        else {
            return Ok(());
        };
        abort_failed = abort_result.is_err();
        if abort_failed {
            tracing::warn!(
                gate,
                "server-metrics warmup abort delivery failed; reconciling the original vote"
            );
        }
    }
    if !wait_for_release && send_result.is_ok() {
        return Ok(());
    }
    let release = hooks.await_controller_phase_advance(&gate);
    let budget_ns = budget_ceiling_ns;
    let timeout: aiperf_workloads::timing::LocalPhaseFuture<()> =
        if send_result.is_err() && abort_failed {
            Box::pin(
                state
                    .clock
                    .clone()
                    .sleep_until(state.clock.now_ns().saturating_add(budget_ns)),
            )
        } else {
            // A confirmed send never gets a worker-local timeout. The controller
            // deadline alone owns any possibly committed vote's expiry.
            Box::pin(std::future::pending())
        };
    let cancelled = await_warmup_cancellation(&state);
    tokio::pin!(release);
    tokio::pin!(cancelled);
    tokio::pin!(timeout);
    let release_result = tokio::select! {
        biased;
        result = &mut release => result,
        () = &mut cancelled => return Ok(()),
        () = &mut timeout => {
            return match send_result {
                Err(send_error) => Err(send_error),
                Ok(()) => anyhow::bail!(
                    "server metrics distributed warmup acknowledgement timed out after {:.1}s; profiling was not started",
                    budget_ns as f64 / 1_000_000_000.0
                ),
            };
        }
    };
    match release_result {
        Ok(()) => Ok(()),
        Err(_) if distributed_warmup_is_cancelled(&state) => Ok(()),
        Err(release_error) => match send_result {
            Err(send_error) => Err(send_error),
            Ok(()) => Err(release_error),
        },
    }
}

impl ScheduledPhaseSidecar for DistributedWarmupBoundarySidecar {
    fn finish_only_after_success(&self) -> bool {
        true
    }

    fn abort(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let state = self.state.clone();
        let start_gate =
            crate::kernel::distributed_hooks::server_metrics_warmup_start_gate(&self.phase_name);
        let completion_gate =
            crate::kernel::distributed_hooks::server_metrics_warmup_gate(&self.phase_name);
        Box::pin(async move {
            let Some(hooks) = crate::kernel::distributed_hooks::global_distributed_hooks() else {
                return Ok(());
            };
            let mut first_error = None;
            for gate in [start_gate, completion_gate] {
                if let Some(Err(error)) = send_warmup_gate_signal(
                    state.clone(),
                    hooks.clone(),
                    &gate,
                    crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Abort,
                )
                .await
                    && first_error.is_none()
                {
                    first_error = Some(error);
                }
            }
            first_error.map_or(Ok(()), Err)
        })
    }

    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let gate =
            crate::kernel::distributed_hooks::server_metrics_warmup_start_gate(&self.phase_name);
        let state = self.state.clone();
        let shared_budget_ns = self.shared_budget_ns.clone();
        let phase_name = self.phase_name.clone();
        Box::pin(async move {
            let budget_ns = state.warmup_barrier_budget_ns();
            send_and_resolve_warmup_gate(
                state.clone(),
                gate,
                crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::ReadyWithBudget {
                    budget_ns,
                },
                budget_ns,
                true,
            )
            .await?;
            if distributed_warmup_is_cancelled(&state) {
                return Ok(());
            }
            let hooks = crate::kernel::distributed_hooks::global_distributed_hooks()
                .ok_or_else(|| anyhow!("distributed warmup gate has no controller transport"))?;
            let budget = hooks.controller_warmup_budget(&phase_name);
            let cancelled = await_warmup_cancellation(&state);
            tokio::pin!(budget);
            tokio::pin!(cancelled);
            let budget_ns = tokio::select! {
                biased;
                () = &mut cancelled => return Ok(()),
                result = &mut budget => result?,
            };
            shared_budget_ns.set(Some(budget_ns));
            Ok(())
        })
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let gate = crate::kernel::distributed_hooks::server_metrics_warmup_gate(&self.phase_name);
        let state = self.state.clone();
        let budget_ceiling_ns = self
            .shared_budget_ns
            .get()
            .unwrap_or_else(|| state.warmup_barrier_ceiling_ns());
        Box::pin(async move {
            send_and_resolve_warmup_gate(
                state.clone(),
                gate.clone(),
                crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::WarmupEnd,
                budget_ceiling_ns,
                false,
            )
            .await?;
            send_and_resolve_warmup_gate(
                state,
                gate,
                crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Complete,
                budget_ceiling_ns,
                true,
            )
            .await
        })
    }
}

fn write_history_jsonl(
    path: &Path,
    records: impl IntoIterator<
        Item = Result<
            ServerMetricsRecord,
            aiperf_results::server_metrics::ServerMetricsHistoryError,
        >,
    >,
    slim: bool,
) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(parent).with_context(|| {
        format!(
            "creating temporary server metrics export in {}",
            parent.display()
        )
    })?;
    let mut writer = BufWriter::new(temporary);
    for record in records {
        let record = record?;
        if slim && record.is_duplicate {
            continue;
        }
        let serialized = if slim {
            serde_json::to_writer(&mut writer, &SlimRecordRow::new(&record))
        } else {
            serde_json::to_writer(&mut writer, &full_record(&record))
        };
        serialized
            .with_context(|| format!("serializing server metrics export {}", path.display()))?;
        writer
            .write_all(b"\n")
            .with_context(|| format!("writing server metrics export {}", path.display()))?;
    }
    writer
        .flush()
        .with_context(|| format!("flushing server metrics export {}", path.display()))?;
    writer
        .get_ref()
        .as_file()
        .sync_data()
        .with_context(|| format!("syncing server metrics export {}", path.display()))?;
    let temporary = writer.into_inner().map_err(|error| error.into_error())?;
    temporary
        .persist(path)
        .map_err(|error| error.error)
        .with_context(|| format!("publishing server metrics export {}", path.display()))?;
    Ok(())
}

/// Typed projection of one slim server-metrics JSONL row.
///
/// Built directly from the retained record so the hot path never materializes a
/// `serde_json::Value` tree. The emitted bytes match the `json!` projection it
/// replaced exactly: `serde_json`'s `preserve_order` feature is enabled
/// workspace-wide, so keys appear in this declaration order; `metrics` keeps the
/// source `BTreeMap`'s sorted name order; top-level `Option` fields serialize as
/// `null` (never omitted), matching the `Value` tree; and `f64` samples go
/// through the same `serialize_f64` path a `Value::Number` uses. The one
/// deliberately omitted field is a sample's empty `labels`, which the oracle
/// drops (`exclude_none=True`) — see [`SlimSample`].
#[derive(Serialize)]
struct SlimRecordRow<'a> {
    endpoint_url: &'a str,
    timestamp_ns: i64,
    /// Absent (`null`) when the scrape measured no round trip; never a
    /// fabricated zero, which would read as a real, impossibly fast latency.
    endpoint_latency_ns: Option<i64>,
    metrics: BTreeMap<&'a str, Vec<SlimSample<'a>>>,
    request_sent_ns: Option<i64>,
    first_byte_ns: Option<i64>,
    benchmark_phase: Option<Phase>,
    phase_index: Option<usize>,
    profiling_index: Option<usize>,
    phase_name: Option<&'a str>,
    phase_kind: Option<Phase>,
}

impl<'a> SlimRecordRow<'a> {
    fn new(record: &'a ServerMetricsRecord) -> Self {
        Self {
            endpoint_url: &record.endpoint_url,
            timestamp_ns: record.timestamp_ns,
            endpoint_latency_ns: record.endpoint_latency_ns,
            metrics: record
                .metrics
                .iter()
                .filter(|(name, _)| !name.ends_with("_info"))
                .map(|(name, family)| {
                    (
                        name.as_str(),
                        family.samples.iter().map(slim_sample).collect(),
                    )
                })
                .collect(),
            request_sent_ns: record.request_sent_ns,
            first_byte_ns: record.first_byte_ns,
            benchmark_phase: record.benchmark_phase,
            phase_index: record.phase_index,
            profiling_index: record.profiling_index,
            phase_name: record.phase_name.as_deref(),
            phase_kind: record.phase_kind,
        }
    }
}

/// One slim sample: `labels` first when present, then the scalar value or the
/// histogram triple.
///
/// A label-less sample omits `labels` entirely rather than emitting `null`: the
/// oracle serializes its JSONL with `exclude_none=True`
/// (`common/mixins/buffered_jsonl_writer_mixin.py:136-146` at `a56e9873`), so
/// `{"value": N}` is the documented shape
/// (`docs/server-metrics/server-metrics.md`). `sum`/`count` are *not* omitted
/// when absent — the `Value` projection always inserted them as `null`.
#[derive(Serialize)]
#[serde(untagged)]
enum SlimSample<'a> {
    Scalar {
        #[serde(skip_serializing_if = "Option::is_none")]
        labels: Option<&'a BTreeMap<String, String>>,
        value: f64,
    },
    Histogram {
        #[serde(skip_serializing_if = "Option::is_none")]
        labels: Option<&'a BTreeMap<String, String>>,
        buckets: &'a BTreeMap<String, f64>,
        sum: Option<f64>,
        count: Option<f64>,
    },
}

fn slim_sample(sample: &MetricSample) -> SlimSample<'_> {
    match sample {
        MetricSample::Scalar { labels, value } => SlimSample::Scalar {
            labels: (!labels.is_empty()).then_some(labels),
            value: *value,
        },
        MetricSample::Histogram { labels, value } => SlimSample::Histogram {
            labels: (!labels.is_empty()).then_some(labels),
            buckets: &value.buckets,
            sum: value.sum,
            count: value.count,
        },
    }
}

fn full_record(record: &ServerMetricsRecord) -> Value {
    let metrics = record
        .metrics
        .iter()
        .map(|(name, family)| {
            (
                name.clone(),
                json!({
                    "type": family.metric_type.as_str(),
                    "description": family.description,
                    "samples": family.samples.iter().map(sample_value).collect::<Vec<_>>(),
                }),
            )
        })
        .collect::<Map<_, _>>();
    json!({
        "endpoint_url": record.endpoint_url,
        "timestamp_ns": record.timestamp_ns,
        "endpoint_latency_ns": record.endpoint_latency_ns,
        "metrics": metrics,
        "request_sent_ns": record.request_sent_ns,
        "first_byte_ns": record.first_byte_ns,
        "is_duplicate": record.is_duplicate,
        "benchmark_phase": record.benchmark_phase,
        "phase_index": record.phase_index,
        "profiling_index": record.profiling_index,
        "phase_name": record.phase_name,
        "phase_kind": record.phase_kind,
    })
}

fn sample_value(sample: &MetricSample) -> Value {
    let mut object = Map::new();
    match sample {
        MetricSample::Scalar { labels, value } => {
            insert_labels(&mut object, labels);
            object.insert("value".to_string(), json!(value));
        }
        MetricSample::Histogram { labels, value } => {
            insert_labels(&mut object, labels);
            object.insert("buckets".to_string(), json!(value.buckets));
            object.insert("sum".to_string(), json!(value.sum));
            object.insert("count".to_string(), json!(value.count));
        }
    }
    Value::Object(object)
}

/// Add a sample's label map only when it has labels.
///
/// The oracle serializes its JSONL with `exclude_none=True`
/// (`common/mixins/buffered_jsonl_writer_mixin.py:136-146` at `a56e9873`), so a
/// label-less sample is `{"value": N}` with no `labels` key; the documented
/// shape says the same (`docs/server-metrics/server-metrics.md`).
fn insert_labels(object: &mut Map<String, Value>, labels: &BTreeMap<String, String>) {
    if !labels.is_empty() {
        object.insert("labels".to_string(), json!(labels));
    }
}

#[cfg(test)]
mod tests;
