// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-neutral sidecar policy and direct authored-input adapters.
//!
//! Sidecar bodies remain raw JSON until the selected adapter performs strict
//! decoding into [`PreparedSidecarInputs`]. Runtime resources are prepared only
//! after validation.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Stable built-in GPU telemetry sidecar ID.
pub const GPU_TELEMETRY_SIDECAR_ID: &str = "gpu_telemetry";
/// Stable built-in generated-content HTTP server sidecar ID.
pub const CONTENT_SERVER_SIDECAR_ID: &str = "content_server";
/// Stable built-in network-latency sidecar ID.
pub const NETWORK_LATENCY_SIDECAR_ID: &str = "network_latency";
/// Stable built-in server-metrics sidecar ID.
pub const SERVER_METRICS_SIDECAR_ID: &str = "server_metrics";
/// @env type: u64 bytes
/// @env default: const
/// @env description: Maximum bytes in the private server-metrics history store, including records, index and SQLite pages (minimum 1048576). Exhaustion stops collection with an explicit error while inference results still export. Read once per engine process.
pub const SERVER_METRICS_STORAGE_MAX_BYTES_ENV: &str = "AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES";
/// Default private server-metrics SQLite budget (16 GiB).
pub const DEFAULT_STORAGE_MAX_BYTES: u64 = 17_179_869_184;
/// @env type: u64 bytes
/// @env default: const
/// @env description: Target dirty-page cache size for the private server-metrics history store (minimum 4096). This controls page flushing and is not a second failure budget. Read once per engine process.
pub const SERVER_METRICS_STORAGE_FLUSH_BYTES_ENV: &str =
    "AIPERF_SERVER_METRICS_STORAGE_FLUSH_BYTES";
/// Default combined dirty-page cache target (8 MiB).
pub const DEFAULT_STORAGE_FLUSH_BYTES: u64 = 8_388_608;
/// Minimum private SQLite budget (1 MiB).
pub const MIN_STORAGE_MAX_BYTES: u64 = 1024 * 1024;
/// Minimum combined dirty-page cache target (4096 bytes).
pub const MIN_STORAGE_FLUSH_BYTES: u64 = 4096;
/// Stable built-in live-results sidecar ID.
pub const LIVE_STREAMING_SIDECAR_ID: &str = "live_streaming";

/// Run-owned HTTP content-server and synthetic-media publication policy.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContentServerSpec {
    /// Host/interface to bind and advertise in generated media URLs.
    pub host: String,
    /// TCP port.
    pub port: u16,
    /// Existing directory to serve. Absence creates a temporary serving root and
    /// leaves synthetic media inline.
    #[serde(default)]
    pub content_dir: Option<PathBuf>,
    /// Bounded recent-request record capacity.
    pub max_tracked_records: usize,
}

impl ContentServerSpec {
    /// HTTP base URL embedded in generated image/video values.
    pub fn base_url(&self) -> String {
        let host = if self.host.parse::<std::net::Ipv6Addr>().is_ok() {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        format!("http://{host}:{}", self.port)
    }
}

/// Live-results extension configuration.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LiveStreamingSpec {
    /// Bounded native queue capacity with drop-oldest overflow.
    pub buffer_capacity: usize,
    /// Canonical OpenTelemetry streaming settings.
    pub otel: OTelStreamingSpec,
}

/// OpenTelemetry settings forwarded to the live processor.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OTelStreamingSpec {
    /// OTLP/HTTP metrics endpoint.
    #[serde(default)]
    pub metrics_url: Option<String>,
    /// Emit terminal request metric records.
    pub stream_metrics_enabled: bool,
    /// Emit phase lifecycle and progress records.
    pub stream_timing_enabled: bool,
    /// User-authored OTel resource attributes.
    #[serde(default)]
    pub custom_resource_attributes: BTreeMap<String, String>,
    /// Optional GenAI semantic-convention provider override.
    #[serde(default)]
    pub gen_ai_provider: Option<String>,
    /// Maximum events merged before an active-run export.
    #[serde(default)]
    pub max_batch_records: Option<usize>,
    /// Maximum interval between active-run exports in seconds.
    #[serde(default)]
    pub flush_interval_seconds: Option<f64>,
    /// Maximum collector-request duration in seconds.
    #[serde(default)]
    pub request_timeout_seconds: Option<f64>,
}

/// Low-rate GPU telemetry synchronized to the profiling phase.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetrySpec {
    /// Clock cadence between continuous scrapes.
    pub collection_interval_ns: i64,
    /// Clock deadline applied independently to every telemetry source operation.
    pub request_timeout_ns: i64,
    /// Per-GPU JSONL path relative to the run directory.
    pub records_path: PathBuf,
    /// Ordered sources after Config-v2 default expansion, with occurrence
    /// provenance preserved and only authored URLs deduplicated among themselves.
    pub sources: Vec<GpuTelemetrySourceSpec>,
    /// Config-v2 custom DCGM fields registered for native sidecar reporting.
    #[serde(default)]
    pub custom_metrics: Vec<GpuTelemetryMetricSpec>,
    /// Optional custom DCGM metrics CSV (`--gpu-telemetry <file>.csv`). When set,
    /// the native DCGM decoder is extended with the CSV's additional exporter
    /// fields and the accumulator registers each parsed metric spec.
    #[serde(default)]
    pub metrics_file: Option<PathBuf>,
    /// Publish live GPU telemetry from the start of collection
    /// (`gpu_telemetry.mode: realtime_dashboard` or a dashboard UI).
    #[serde(default)]
    pub live_from_start: bool,
}

/// Run-level network RTT calibration lowered from Config v2.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkLatencySpec {
    /// Fixed mean RTT in nanoseconds; mutually exclusive with active probing.
    #[serde(default)]
    pub mean_rtt_ns: Option<f64>,
    /// Active fresh-TCP probe policy; mutually exclusive with a fixed mean.
    #[serde(default)]
    pub probe: Option<NetworkLatencyProbeSpec>,
}

/// Profiling-bounded fresh-TCP probe policy.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkLatencyProbeSpec {
    /// Clock cadence between probe issuances.
    pub ping_interval_ns: i64,
    /// Per-connect Clock deadline.
    pub connect_timeout_ns: i64,
    /// Global Clock budget for phase-end sample top-up.
    pub complete_topup_timeout_ns: i64,
    /// Successful-sample floor applied independently to every unique target.
    pub min_successful_samples: usize,
    /// Per-sample JSONL path relative to the run directory.
    pub records_path: PathBuf,
}

/// Oracle default settling window before warmup and final profiling boundary scrapes.
pub const DEFAULT_SERVER_METRICS_COLLECTION_FLUSH_PERIOD_NS: i64 = 2_000_000_000;
/// Zero selects the runtime-derived warmup barrier budget.
pub const DEFAULT_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT_NS: i64 = 0;

fn default_collection_flush_period_ns() -> i64 {
    DEFAULT_SERVER_METRICS_COLLECTION_FLUSH_PERIOD_NS
}

/// Inference-server Prometheus collection and artifact policy.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsSpec {
    /// Fixed tick cadence per source; a source skips a tick while its previous
    /// periodic scrape is unfinished, and other sources continue independently.
    pub collection_interval_ns: i64,
    /// Clock deadline used for source reachability/connect trials.
    pub reachability_timeout_ns: i64,
    /// Settling window after warmup returns and before the final profiling scrape.
    #[serde(default = "default_collection_flush_period_ns")]
    pub collection_flush_period_ns: i64,
    /// Fail-closed warmup barrier budget; zero derives it from collector count,
    /// scrape timeout, flush period, and a five-second allowance.
    #[serde(default)]
    pub warmup_boundary_timeout_ns: i64,
    /// Maximum distinct `(endpoint, name, labels)` series retained for the run,
    /// matching the oracle's `AIPERF_SERVER_METRICS_MAX_SERIES`. Exceeding it
    /// stops collection while inference results still export. Absent uses the
    /// accumulator's own default.
    #[serde(default)]
    pub max_series: Option<usize>,
    /// Backing-store byte budget, including records, index and SQLite pages.
    #[serde(default)]
    pub storage_max_bytes: Option<u64>,
    /// Dirty-page cache target in bytes; not a second failure budget.
    #[serde(default)]
    pub storage_flush_bytes: Option<u64>,
    /// Ordered normalized endpoints after inference and explicit URL expansion.
    pub urls: Vec<String>,
    /// Canonical compatibility artifacts requested by Config v2.
    pub formats: Vec<ServerMetricsFormatSpec>,
    /// Slim JSONL output relative to the run directory when requested.
    #[serde(default)]
    pub jsonl_path: Option<PathBuf>,
    /// Full-record handoff relative to the run directory for Parquet rendering.
    #[serde(default)]
    pub parquet_wire_path: Option<PathBuf>,
    /// Endpoint-authored TLS material paths applied only to `tls_urls`.
    #[serde(default)]
    pub tls: Option<ServerMetricsTlsSpec>,
    /// Subset of `urls` derived from the benchmark endpoint, scraped with the
    /// endpoint's authored TLS policy. Other URLs keep the ambient native-root
    /// client so cross-origin metrics endpoints never see the client identity.
    #[serde(default)]
    pub tls_urls: Vec<String>,
    /// In-cluster pod-discovery policy (`cfg.server_metrics.discovery`).
    /// The native producer always lowers it; absent only for a foreign or
    /// hand-authored spec, where it means "no discovery" (the oracle's
    /// default is `auto`, so a foreign producer should send the section).
    #[serde(default)]
    pub discovery: Option<ServerMetricsDiscoverySpec>,
}

/// Kubernetes pod-discovery policy for server-metrics scrape targets.
///
/// Mirrors the oracle's `ServerMetricsDiscoveryConfig`: `mode` selects
/// whether discovery runs, and `namespace`/`label_selector` narrow the pod
/// list. The discovery timeout is the oracle's fixed default (`30` s) because
/// the native authoring surface does not carry `timeoutSeconds`.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsDiscoverySpec {
    /// Discovery mode.
    pub mode: ServerMetricsDiscoveryMode,
    /// Namespace to list; `*` lists every namespace (needs a cluster-wide grant).
    #[serde(default)]
    pub namespace: Option<String>,
    /// Label selector applied to the pod list.
    #[serde(default)]
    pub label_selector: Option<String>,
}

/// Server-metrics discovery mode.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ServerMetricsDiscoveryMode {
    /// Discover only when running in a cluster.
    Auto,
    /// Require discovery; warn and skip outside a cluster.
    Kubernetes,
    /// Never discover.
    Disabled,
}

/// Endpoint-authored TLS material paths for server-metrics scrapes.
///
/// Paths only — PEM contents never cross this boundary. Resolution into a
/// verifying client policy happens per host at sidecar construction,
/// fail-closed, matching `validate_endpoint_profiles_v2`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerMetricsTlsSpec {
    /// PEM bundle of TLS trust roots; replaces the ambient native roots.
    #[serde(default)]
    pub ssl_ca_bundle_path: Option<String>,
    /// PEM client certificate chain, authored together with the private key.
    #[serde(default)]
    pub ssl_client_cert_path: Option<String>,
    /// PEM client private key, authored together with the certificate chain.
    #[serde(default)]
    pub ssl_client_key_path: Option<String>,
}

/// Config-v2 server-metrics export formats.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ServerMetricsFormatSpec {
    /// Aggregate JSON.
    Json,
    /// Aggregate CSV.
    Csv,
    /// Slim per-scrape JSONL written by Rust.
    Jsonl,
    /// Raw time-series Parquet.
    Parquet,
}

/// One injected GPU telemetry source.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum GpuTelemetrySourceSpec {
    /// NVIDIA DCGM Prometheus endpoint collected by Rust HTTP.
    Dcgm {
        /// Metrics endpoint; `/metrics` is appended when absent.
        url: String,
        /// Whether this occurrence came from implicit default expansion rather
        /// than an authored URL, including when both have identical text.
        #[serde(default)]
        is_default: bool,
    },
    /// In-process NVIDIA NVML collection on the local host. Braced-empty so
    /// `deny_unknown_fields` applies: serde silently accepts extra keys on a
    /// unit variant of an internally-tagged enum, which would let a stray `url`
    /// through instead of failing closed.
    Nvml {},
    /// In-process AMD SMI collection on the local host. Braced-empty for the
    /// same strict-decode reason as [`GpuTelemetrySourceSpec::Nvml`].
    AmdSmi {},
}

/// One Config-v2 custom GPU signal exposed in native-v2 output.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuTelemetryMetricSpec {
    /// Stable normalized field name emitted by the collector.
    pub name: String,
    /// Human-readable metric label.
    pub header: String,
    /// Native report unit.
    pub unit: GpuTelemetryUnitSpec,
}

/// Config-v2 GPU unit vocabulary accepted by the native report engine.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuTelemetryUnitSpec {
    /// Unitless count.
    Count,
    /// Kibibytes.
    Kilobyte,
    /// Mebibytes.
    Megabyte,
    /// Gibibytes.
    Gigabyte,
    /// Microseconds.
    Microsecond,
    /// Milliseconds.
    Millisecond,
    /// Seconds.
    Second,
    /// Percentage.
    Percent,
    /// Watts.
    Watt,
    /// Joules.
    Joule,
    /// Megajoules.
    Megajoule,
    /// Megahertz.
    Megahertz,
    /// Gigahertz.
    Gigahertz,
    /// Celsius.
    Celsius,
}

/// One raw sidecar input paired with the open adapter ID selected by its key.
#[derive(Clone, Copy)]
pub struct AuthoredSidecarInput<'a> {
    /// Stable adapter identity.
    pub id: &'a str,
    /// Adapter-owned strict JSON body.
    pub config: &'a RawValue,
}

impl fmt::Debug for AuthoredSidecarInput<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthoredSidecarInput")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Type-erased, strictly validated sidecar input retained after selection.
///
/// A concrete wrapper, not a blanket-implemented trait: a public
/// `impl<T> Trait for T` here applies to, and is documented on, every public
/// type of every dependent crate, which put this `aiperf_core` path on the
/// reviewed `aiperf_workloads::hosted` embedding surface.
pub struct ValidatedSidecarInput {
    value: Box<dyn Any + Send + Sync>,
}

impl fmt::Debug for ValidatedSidecarInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedSidecarInput")
            .finish_non_exhaustive()
    }
}

impl ValidatedSidecarInput {
    /// Retain one adapter-owned validated value.
    pub fn new<T: Any + Send + Sync>(value: T) -> Self {
        Self {
            value: Box::new(value),
        }
    }

    /// Borrow the concrete adapter-owned value for startup-only downcasting.
    pub fn as_any(&self) -> &dyn Any {
        self.value.as_ref()
    }

    /// Consume the value for startup-only typed extraction.
    pub fn into_any(self) -> Box<dyn Any + Send + Sync> {
        self.value
    }
}

/// Direct adapter from one authored sidecar body to its retained typed input.
pub trait SidecarInputAdapter: fmt::Debug + Send + Sync {
    /// Stable sidecar input ID.
    fn input_id(&self) -> &'static str;

    /// Perform the sole full strict decode and semantic validation.
    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput>;
}

/// Injected resolver over an open, deterministic sidecar adapter registry.
pub trait SidecarInputAdapterResolver: fmt::Debug + Send + Sync {
    /// Select and validate every authored input exactly once.
    fn prepare(&self, authored: &[AuthoredSidecarInput<'_>]) -> Result<PreparedSidecarInputs>;
}

/// One retained set of direct sidecar adapter outputs.
#[derive(Default)]
pub struct PreparedSidecarInputs {
    entries: BTreeMap<String, ValidatedSidecarInput>,
}

impl fmt::Debug for PreparedSidecarInputs {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedSidecarInputs")
            .field("ids", &self.entries.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl PreparedSidecarInputs {
    /// Iterate prepared IDs in deterministic order.
    pub fn ids(&self) -> impl ExactSizeIterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Borrow one exact adapter-owned value without re-decoding its wire body.
    pub fn get<T: Any>(&self, id: &str) -> Result<Option<&T>> {
        self.entries
            .get(id)
            .map(|value| {
                value.as_any().downcast_ref::<T>().ok_or_else(|| {
                    anyhow!("prepared sidecar input {id:?} has a different concrete adapter type")
                })
            })
            .transpose()
    }

    /// Consume one exact adapter-owned value for runtime resource preparation.
    pub fn take<T: Any + Send + Sync>(&mut self, id: &str) -> Result<Option<T>> {
        self.entries
            .remove(id)
            .map(|value| {
                value
                    .into_any()
                    .downcast::<T>()
                    .map(|value| *value)
                    .map_err(|_| {
                        anyhow!(
                            "prepared sidecar input {id:?} has a different concrete adapter type"
                        )
                    })
            })
            .transpose()
    }

    /// Return whether no sidecar input was authored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return whether one exact adapter ID was authored.
    pub fn contains(&self, id: &str) -> bool {
        self.entries.contains_key(id)
    }
}

/// Deterministic built-in sidecar-input adapter composition.
pub struct BuiltinRunnerSidecarInputAdapterResolver {
    adapters: BTreeMap<&'static str, Arc<dyn SidecarInputAdapter>>,
}

impl fmt::Debug for BuiltinRunnerSidecarInputAdapterResolver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BuiltinRunnerSidecarInputAdapterResolver")
            .field("ids", &self.adapters.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl Default for BuiltinRunnerSidecarInputAdapterResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl BuiltinRunnerSidecarInputAdapterResolver {
    /// Compose the built-in adapters in stable ID order.
    pub fn new() -> Self {
        let adapters: [Arc<dyn SidecarInputAdapter>; 5] = [
            Arc::new(ContentServerInputAdapter),
            Arc::new(GpuTelemetryInputAdapter),
            Arc::new(LiveStreamingInputAdapter),
            Arc::new(NetworkLatencyInputAdapter),
            Arc::new(ServerMetricsInputAdapter),
        ];
        Self {
            adapters: adapters
                .into_iter()
                .map(|adapter| (adapter.input_id(), adapter))
                .collect(),
        }
    }
}

impl SidecarInputAdapterResolver for BuiltinRunnerSidecarInputAdapterResolver {
    fn prepare(&self, authored: &[AuthoredSidecarInput<'_>]) -> Result<PreparedSidecarInputs> {
        let mut entries = BTreeMap::new();
        for input in authored {
            ensure!(
                !input.id.is_empty() && input.id.trim() == input.id,
                "sidecar input ID must be non-empty and contain no surrounding whitespace"
            );
            ensure!(
                !entries.contains_key(input.id),
                "duplicate authored sidecar input ID {:?}",
                input.id
            );
            let adapter = self.adapters.get(input.id).ok_or_else(|| {
                anyhow!(
                    "no sidecar-input adapter is registered for {:?}; available: {}",
                    input.id,
                    self.adapters.keys().copied().collect::<Vec<_>>().join(", ")
                )
            })?;
            let prepared = adapter
                .validate(input.config)
                .with_context(|| format!("preparing sidecar input {:?}", input.id))?;
            entries.insert(input.id.to_owned(), prepared);
        }
        Ok(PreparedSidecarInputs { entries })
    }
}

#[derive(Debug)]
struct ContentServerInputAdapter;
#[derive(Debug)]
struct GpuTelemetryInputAdapter;
#[derive(Debug)]
struct NetworkLatencyInputAdapter;
#[derive(Debug)]
struct ServerMetricsInputAdapter;
#[derive(Debug)]
struct LiveStreamingInputAdapter;

impl SidecarInputAdapter for ContentServerInputAdapter {
    fn input_id(&self) -> &'static str {
        CONTENT_SERVER_SIDECAR_ID
    }

    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput> {
        let spec = strict_decode::<ContentServerSpec>(raw, self.input_id())?;
        ensure_nonempty(&spec.host, "host")?;
        ensure!(
            !(spec.host.starts_with('[') || spec.host.ends_with(']')),
            "host must use a bare IPv6 literal rather than URL bracket syntax"
        );
        ensure!(spec.port > 0, "port must be between 1 and 65535");
        ensure!(
            (100..=1_000_000).contains(&spec.max_tracked_records),
            "max_tracked_records must be between 100 and 1000000"
        );
        let base_url = spec.base_url();
        let parsed = url::Url::parse(&base_url).context("parsing derived content-server URL")?;
        ensure!(
            parsed.host_str().is_some()
                && parsed.username().is_empty()
                && parsed.password().is_none()
                && parsed.port_or_known_default() == Some(spec.port)
                && parsed.path() == "/"
                && parsed.query().is_none()
                && parsed.fragment().is_none(),
            "host does not produce a plain HTTP origin"
        );
        if let Some(path) = &spec.content_dir {
            ensure!(!path.as_os_str().is_empty(), "content_dir cannot be empty");
            ensure!(path.is_absolute(), "content_dir must be absolute");
        }
        Ok(ValidatedSidecarInput::new(spec))
    }
}

impl SidecarInputAdapter for GpuTelemetryInputAdapter {
    fn input_id(&self) -> &'static str {
        GPU_TELEMETRY_SIDECAR_ID
    }

    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput> {
        let spec = strict_decode::<GpuTelemetrySpec>(raw, self.input_id())?;
        ensure!(
            spec.collection_interval_ns > 0,
            "collection_interval_ns must be positive"
        );
        ensure!(
            spec.request_timeout_ns > 0,
            "request_timeout_ns must be positive"
        );
        ensure!(!spec.sources.is_empty(), "at least one source is required");
        validate_relative_path(&spec.records_path, "records_path")?;
        for source in &spec.sources {
            match source {
                GpuTelemetrySourceSpec::Dcgm { url, .. } => ensure_nonempty(url, "DCGM url")?,
                // Local collectors carry no configuration to validate; their
                // strict URL-less decode is the whole contract.
                GpuTelemetrySourceSpec::Nvml {} | GpuTelemetrySourceSpec::AmdSmi {} => {}
            }
        }
        for metric in &spec.custom_metrics {
            ensure_nonempty(&metric.name, "custom metric name")?;
            ensure_nonempty(&metric.header, "custom metric header")?;
        }
        Ok(ValidatedSidecarInput::new(spec))
    }
}

impl SidecarInputAdapter for NetworkLatencyInputAdapter {
    fn input_id(&self) -> &'static str {
        NETWORK_LATENCY_SIDECAR_ID
    }

    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput> {
        let spec = strict_decode::<NetworkLatencySpec>(raw, self.input_id())?;
        ensure!(
            spec.mean_rtt_ns.is_some() ^ spec.probe.is_some(),
            "exactly one of mean_rtt_ns or probe is required"
        );
        if let Some(mean_rtt_ns) = spec.mean_rtt_ns {
            ensure!(
                mean_rtt_ns.is_finite() && mean_rtt_ns >= 0.0,
                "mean_rtt_ns must be finite and non-negative"
            );
        }
        if let Some(probe) = &spec.probe {
            ensure!(
                probe.ping_interval_ns > 0,
                "ping_interval_ns must be positive"
            );
            ensure!(
                probe.connect_timeout_ns > 0,
                "connect_timeout_ns must be positive"
            );
            ensure!(
                probe.complete_topup_timeout_ns >= 0,
                "complete_topup_timeout_ns must be non-negative"
            );
            ensure!(
                probe.min_successful_samples > 0,
                "min_successful_samples must be positive"
            );
            validate_relative_path(&probe.records_path, "probe.records_path")?;
        }
        Ok(ValidatedSidecarInput::new(spec))
    }
}

impl SidecarInputAdapter for ServerMetricsInputAdapter {
    fn input_id(&self) -> &'static str {
        SERVER_METRICS_SIDECAR_ID
    }

    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput> {
        let spec = strict_decode::<ServerMetricsSpec>(raw, self.input_id())?;
        ensure!(
            spec.collection_interval_ns > 0,
            "collection_interval_ns must be positive"
        );
        ensure!(
            spec.reachability_timeout_ns > 0,
            "reachability_timeout_ns must be positive"
        );
        ensure!(
            (0..=30_000_000_000).contains(&spec.collection_flush_period_ns),
            "collection_flush_period_ns must be between 0 and 30000000000"
        );
        ensure!(
            (0..=3_600_000_000_000).contains(&spec.warmup_boundary_timeout_ns),
            "warmup_boundary_timeout_ns must be between 0 and 3600000000000"
        );
        // A run may author no explicit scrape target and rely on in-cluster
        // pod discovery to supply them; an empty list is then valid only while
        // discovery may still contribute endpoints. The capture side lowers no
        // sidecar when discovery also finds nothing.
        let discovery_may_supply_urls = spec
            .discovery
            .as_ref()
            .is_some_and(|discovery| discovery.mode != ServerMetricsDiscoveryMode::Disabled);
        ensure!(
            spec.max_series.is_none_or(|max_series| max_series >= 1),
            "max_series must be at least 1"
        );
        ensure!(
            spec.storage_max_bytes
                .is_none_or(|max_bytes| max_bytes >= MIN_STORAGE_MAX_BYTES),
            "storage_max_bytes must be at least 1048576"
        );
        ensure!(
            spec.storage_flush_bytes
                .is_none_or(|flush_bytes| flush_bytes >= MIN_STORAGE_FLUSH_BYTES),
            "storage_flush_bytes must be at least 4096"
        );
        ensure!(
            !spec.urls.is_empty() || discovery_may_supply_urls,
            "at least one metrics URL is required"
        );
        for url in &spec.urls {
            ensure_nonempty(url, "metrics URL")?;
        }
        ensure!(
            !spec.formats.is_empty(),
            "at least one export format is required"
        );
        ensure!(
            spec.formats.contains(&ServerMetricsFormatSpec::Jsonl) == spec.jsonl_path.is_some(),
            "jsonl_path must be present exactly when the jsonl format is selected"
        );
        ensure!(
            spec.formats.contains(&ServerMetricsFormatSpec::Parquet)
                == spec.parquet_wire_path.is_some(),
            "parquet_wire_path must be present exactly when the parquet format is selected"
        );
        if let Some(path) = &spec.jsonl_path {
            validate_relative_path(path, "jsonl_path")?;
        }
        if let Some(path) = &spec.parquet_wire_path {
            validate_relative_path(path, "parquet_wire_path")?;
        }
        Ok(ValidatedSidecarInput::new(spec))
    }
}

impl SidecarInputAdapter for LiveStreamingInputAdapter {
    fn input_id(&self) -> &'static str {
        LIVE_STREAMING_SIDECAR_ID
    }

    fn validate(&self, raw: &RawValue) -> Result<ValidatedSidecarInput> {
        let spec = strict_decode::<LiveStreamingSpec>(raw, self.input_id())?;
        // Accepted range: 1-10,000,000 buffered records (the per-producer floor is
        // enforced later, once the producer count is known).
        ensure!(
            (1..=crate::protocol::MAX_BUFFERED_RECORDS_LIMIT).contains(&spec.buffer_capacity),
            "buffer_capacity must be between 1 and {}",
            crate::protocol::MAX_BUFFERED_RECORDS_LIMIT
        );
        ensure!(
            spec.otel.metrics_url.is_some(),
            "an OTel metrics destination is required"
        );
        ensure!(
            spec.otel.metrics_url.is_none()
                || spec.otel.stream_metrics_enabled
                || spec.otel.stream_timing_enabled,
            "at least one native OTLP stream must be enabled when metrics_url is configured"
        );
        Ok(ValidatedSidecarInput::new(spec))
    }
}

fn strict_decode<T: DeserializeOwned>(raw: &RawValue, id: &str) -> Result<T> {
    // Buffer through `serde_json::Value` so `#[serde(flatten)]`/`#[serde(untagged)]`
    // f64 fields decode correctly under the build-wide `arbitrary_precision`
    // feature (see `crate::endpoints::profile_validation::strict_decode` for the full
    // rationale).
    let value: serde_json::Value = serde_json::from_str(raw.get())
        .with_context(|| format!("decoding {id:?} sidecar input"))?;
    serde_json::from_value(value).with_context(|| format!("decoding {id:?} sidecar input"))
}

fn ensure_nonempty(value: &str, field: &str) -> Result<()> {
    ensure!(
        !value.trim().is_empty() && value.trim() == value,
        "{field} must be non-empty and contain no surrounding whitespace"
    );
    Ok(())
}

fn validate_relative_path(path: &Path, field: &str) -> Result<()> {
    ensure!(!path.as_os_str().is_empty(), "{field} cannot be empty");
    ensure!(!path.is_absolute(), "{field} must be relative");
    ensure!(
        path.components()
            .all(|component| matches!(component, Component::Normal(_))),
        "{field} must contain only normal relative path components"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(value: serde_json::Value) -> Box<RawValue> {
        RawValue::from_string(value.to_string()).unwrap()
    }

    #[test]
    fn server_metrics_barrier_policy_defaults_and_validates() {
        let base = serde_json::json!({
            "collection_interval_ns": 333_000_000,
            "reachability_timeout_ns": 10_000_000_000_i64,
            "urls": ["http://server:8000/metrics"],
            "formats": ["json"]
        });
        let raw_config = raw(base.clone());
        let prepared = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: SERVER_METRICS_SIDECAR_ID,
                config: &raw_config,
            }])
            .unwrap();
        let spec = prepared
            .get::<ServerMetricsSpec>(SERVER_METRICS_SIDECAR_ID)
            .unwrap()
            .unwrap();
        assert_eq!(spec.collection_flush_period_ns, 2_000_000_000);
        assert_eq!(spec.warmup_boundary_timeout_ns, 0);

        for (field, value) in [
            ("collection_flush_period_ns", serde_json::json!(-1)),
            (
                "collection_flush_period_ns",
                serde_json::json!(30_000_000_001_i64),
            ),
            ("warmup_boundary_timeout_ns", serde_json::json!(-1)),
            (
                "warmup_boundary_timeout_ns",
                serde_json::json!(3_600_000_000_001_i64),
            ),
        ] {
            let mut config = base.clone();
            config[field] = value;
            let error = ServerMetricsInputAdapter
                .validate(&raw(config))
                .expect_err("out-of-range barrier policy must fail closed");
            assert!(error.to_string().contains(field), "{error:#}");
        }
    }

    #[test]
    fn builtins_prepare_direct_typed_inputs_in_deterministic_order() {
        let content = raw(serde_json::json!({
            "host": "0.0.0.0",
            "port": 8090,
            "content_dir": "/tmp/aiperf-content",
            "max_tracked_records": 10000
        }));
        let gpu = raw(serde_json::json!({
            "collection_interval_ns": 333_000_000,
            "request_timeout_ns": 10_000_000_000_i64,
            "records_path": "gpu.jsonl",
            "sources": [{"type": "dcgm", "url": "http://gpu:9400/metrics"}]
        }));
        let network = raw(serde_json::json!({"mean_rtt_ns": 2_500_000.0}));
        let server = raw(serde_json::json!({
            "collection_interval_ns": 333_000_000,
            "reachability_timeout_ns": 10_000_000_000_i64,
            "urls": ["http://server:8000/metrics"],
            "formats": ["jsonl", "parquet"],
            "jsonl_path": "server.jsonl",
            "parquet_wire_path": ".wire.jsonl"
        }));
        let live = raw(serde_json::json!({
            "buffer_capacity": 100,
            "otel": {
                "metrics_url": "http://otel:4318/v1/metrics",
                "stream_metrics_enabled": true,
                "stream_timing_enabled": true
            }
        }));
        let inputs = [
            AuthoredSidecarInput {
                id: CONTENT_SERVER_SIDECAR_ID,
                config: &content,
            },
            AuthoredSidecarInput {
                id: SERVER_METRICS_SIDECAR_ID,
                config: &server,
            },
            AuthoredSidecarInput {
                id: GPU_TELEMETRY_SIDECAR_ID,
                config: &gpu,
            },
            AuthoredSidecarInput {
                id: LIVE_STREAMING_SIDECAR_ID,
                config: &live,
            },
            AuthoredSidecarInput {
                id: NETWORK_LATENCY_SIDECAR_ID,
                config: &network,
            },
        ];

        let mut prepared = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&inputs)
            .unwrap();

        assert_eq!(
            prepared.ids().collect::<Vec<_>>(),
            vec![
                CONTENT_SERVER_SIDECAR_ID,
                GPU_TELEMETRY_SIDECAR_ID,
                LIVE_STREAMING_SIDECAR_ID,
                NETWORK_LATENCY_SIDECAR_ID,
                SERVER_METRICS_SIDECAR_ID,
            ]
        );
        assert!(
            prepared
                .get::<ContentServerSpec>(CONTENT_SERVER_SIDECAR_ID)
                .unwrap()
                .is_some()
        );
        assert!(
            prepared
                .get::<GpuTelemetrySpec>(GPU_TELEMETRY_SIDECAR_ID)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            prepared
                .take::<NetworkLatencySpec>(NETWORK_LATENCY_SIDECAR_ID)
                .unwrap()
                .unwrap()
                .mean_rtt_ns,
            Some(2_500_000.0)
        );
    }

    #[test]
    fn live_streaming_rejects_removed_python_bridge_fields() {
        let live = raw(serde_json::json!({
            "python_executable": "/usr/bin/python3",
            "buffer_capacity": 100,
            "otel": {
                "metrics_url": "http://otel:4318/v1/metrics",
                "stream_metrics_enabled": true,
                "stream_timing_enabled": true
            }
        }));

        let error = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: LIVE_STREAMING_SIDECAR_ID,
                config: &live,
            }])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("unknown field `python_executable`"),
            "{error:#}"
        );
    }

    #[test]
    fn live_streaming_rejects_removed_mlflow_bridge_fields() {
        let live = raw(serde_json::json!({
            "buffer_capacity": 100,
            "otel": {
                "metrics_url": null,
                "stream_metrics_enabled": false,
                "stream_timing_enabled": false
            },
            "mlflow": {
                "tracking_uri": "http://mlflow:5000",
                "experiment": "aiperf"
            }
        }));

        let error = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: LIVE_STREAMING_SIDECAR_ID,
                config: &live,
            }])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("unknown field `mlflow`"),
            "{error:#}"
        );
    }

    #[test]
    fn native_otel_decodes_delivery_overrides() {
        let live = raw(serde_json::json!({
            "buffer_capacity": 100,
            "otel": {
                "metrics_url": "http://otel:4318/v1/metrics",
                "stream_metrics_enabled": true,
                "stream_timing_enabled": true,
                "max_batch_records": 42,
                "flush_interval_seconds": 3.5,
                "request_timeout_seconds": 8.0
            }
        }));

        let prepared = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: LIVE_STREAMING_SIDECAR_ID,
                config: &live,
            }])
            .unwrap();
        let spec = prepared
            .get::<LiveStreamingSpec>(LIVE_STREAMING_SIDECAR_ID)
            .unwrap()
            .unwrap();

        assert_eq!(spec.otel.max_batch_records, Some(42));
        assert_eq!(spec.otel.flush_interval_seconds, Some(3.5));
        assert_eq!(spec.otel.request_timeout_seconds, Some(8.0));
    }

    #[test]
    fn live_streaming_rejects_disabled_native_otel_stream() {
        let live = raw(serde_json::json!({
            "buffer_capacity": 100,
            "otel": {
                "metrics_url": "http://otel:4318/v1/metrics",
                "stream_metrics_enabled": false,
                "stream_timing_enabled": false
            }
        }));

        let error = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: LIVE_STREAMING_SIDECAR_ID,
                config: &live,
            }])
            .unwrap_err();

        assert!(format!("{error:#}").contains("at least one native OTLP stream"));
    }

    #[test]
    fn content_server_validation_is_strict_and_side_effect_free() {
        let root = tempfile::tempdir().unwrap();
        let missing = root.path().join("not-created");
        let valid = raw(serde_json::json!({
            "host": "127.0.0.1",
            "port": 8090,
            "content_dir": missing,
            "max_tracked_records": 100
        }));
        let prepared = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: CONTENT_SERVER_SIDECAR_ID,
                config: &valid,
            }])
            .unwrap();
        let spec = prepared
            .get::<ContentServerSpec>(CONTENT_SERVER_SIDECAR_ID)
            .unwrap()
            .unwrap();
        assert_eq!(spec.base_url(), "http://127.0.0.1:8090");
        assert!(!missing.exists());

        let default_http_port = raw(serde_json::json!({
            "host": "127.0.0.1",
            "port": 80,
            "max_tracked_records": 100
        }));
        BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: CONTENT_SERVER_SIDECAR_ID,
                config: &default_http_port,
            }])
            .unwrap();

        let bare_ipv6 = raw(serde_json::json!({
            "host": "::1",
            "port": 8090,
            "max_tracked_records": 100
        }));
        let prepared = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: CONTENT_SERVER_SIDECAR_ID,
                config: &bare_ipv6,
            }])
            .unwrap();
        assert_eq!(
            prepared
                .get::<ContentServerSpec>(CONTENT_SERVER_SIDECAR_ID)
                .unwrap()
                .unwrap()
                .base_url(),
            "http://[::1]:8090"
        );

        for (field, value) in [
            ("port", serde_json::json!(0)),
            ("max_tracked_records", serde_json::json!(99)),
        ] {
            let mut config = serde_json::json!({
                "host": "127.0.0.1",
                "port": 8090,
                "max_tracked_records": 100
            });
            config[field] = value;
            let raw_config = raw(config);
            assert!(
                BuiltinRunnerSidecarInputAdapterResolver::new()
                    .prepare(&[AuthoredSidecarInput {
                        id: CONTENT_SERVER_SIDECAR_ID,
                        config: &raw_config,
                    }])
                    .is_err()
            );
        }

        for host in ["user@127.0.0.1", "127.0.0.1/content", " 127.0.0.1", "[::1]"] {
            let raw_config = raw(serde_json::json!({
                "host": host,
                "port": 8090,
                "max_tracked_records": 100
            }));
            assert!(
                BuiltinRunnerSidecarInputAdapterResolver::new()
                    .prepare(&[AuthoredSidecarInput {
                        id: CONTENT_SERVER_SIDECAR_ID,
                        config: &raw_config,
                    }])
                    .is_err()
            );
        }
    }

    #[test]
    fn selected_adapter_owns_the_only_strict_full_decode() {
        let gpu = raw(serde_json::json!({
            "collection_interval_ns": 1,
            "request_timeout_ns": 1,
            "records_path": "gpu.jsonl",
            "sources": [{"type": "dcgm", "url": "http://gpu/metrics"}],
            "silently_ignored": true
        }));
        let error = BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[AuthoredSidecarInput {
                id: GPU_TELEMETRY_SIDECAR_ID,
                config: &gpu,
            }])
            .unwrap_err();

        assert!(format!("{error:#}").contains("unknown field"));
    }

    /// The lowered local-collector sources decode strictly: no `url` is accepted
    /// on them, and DCGM provenance remains strict.
    #[test]
    fn gpu_telemetry_accepts_url_less_local_sources() {
        let resolver = BuiltinRunnerSidecarInputAdapterResolver::new();
        let spec = |sources: serde_json::Value| {
            raw(serde_json::json!({
                "collection_interval_ns": 333_000_000,
                "request_timeout_ns": 10_000_000_000_i64,
                "records_path": "gpu.jsonl",
                "sources": sources
            }))
        };
        for source in [
            serde_json::json!({"type": "nvml"}),
            serde_json::json!({"type": "amd_smi"}),
            serde_json::json!({"type": "dcgm", "url": "http://gpu:9400/metrics"}),
        ] {
            let config = spec(serde_json::json!([source]));
            resolver
                .prepare(&[AuthoredSidecarInput {
                    id: GPU_TELEMETRY_SIDECAR_ID,
                    config: &config,
                }])
                .expect("a lowered source must validate");
        }

        let config = spec(serde_json::json!([{"type": "nvml", "url": "http://x/metrics"}]));
        let error = resolver
            .prepare(&[AuthoredSidecarInput {
                id: GPU_TELEMETRY_SIDECAR_ID,
                config: &config,
            }])
            .unwrap_err();
        assert!(format!("{error:#}").contains("unknown field"), "{error:#}");

        let config = spec(serde_json::json!([{
            "type": "python",
            "collector": "pynvml",
            "python_executable": "/usr/bin/python3",
            "worker_module": "aiperf.gpu_telemetry.native_worker"
        }]));
        let error = resolver
            .prepare(&[AuthoredSidecarInput {
                id: GPU_TELEMETRY_SIDECAR_ID,
                config: &config,
            }])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("unknown variant"),
            "{error:#}"
        );
    }

    #[test]
    fn gpu_dcgm_provenance_is_strict_and_defaults_to_authored() {
        for (authored_default, expected) in
            [(None, false), (Some(true), true), (Some(false), false)]
        {
            let mut source = serde_json::json!({
                "type": "dcgm",
                "url": "http://localhost:9400/metrics",
            });
            if let Some(is_default) = authored_default {
                source["is_default"] = serde_json::json!(is_default);
            }
            let config = raw(serde_json::json!({
                "collection_interval_ns": 333_000_000,
                "request_timeout_ns": 10_000_000_000_i64,
                "records_path": "gpu.jsonl",
                "sources": [source],
            }));
            let validated = GpuTelemetryInputAdapter.validate(&config).unwrap();
            let spec = validated
                .as_any()
                .downcast_ref::<GpuTelemetrySpec>()
                .unwrap();
            let GpuTelemetrySourceSpec::Dcgm { is_default, .. } = &spec.sources[0] else {
                panic!("DCGM source expected");
            };
            assert_eq!(*is_default, expected);
        }
    }

    #[test]
    fn unknown_and_duplicate_adapter_ids_fail_closed() {
        let raw_config = raw(serde_json::json!({}));
        let resolver = BuiltinRunnerSidecarInputAdapterResolver::new();
        let unknown = resolver
            .prepare(&[AuthoredSidecarInput {
                id: "future_sidecar",
                config: &raw_config,
            }])
            .unwrap_err();
        assert!(unknown.to_string().contains("no sidecar-input adapter"));

        let network = raw(serde_json::json!({"mean_rtt_ns": 1.0}));
        let duplicate = resolver
            .prepare(&[
                AuthoredSidecarInput {
                    id: NETWORK_LATENCY_SIDECAR_ID,
                    config: &network,
                },
                AuthoredSidecarInput {
                    id: NETWORK_LATENCY_SIDECAR_ID,
                    config: &network,
                },
            ])
            .unwrap_err();
        assert!(duplicate.to_string().contains("duplicate"));
    }
}
