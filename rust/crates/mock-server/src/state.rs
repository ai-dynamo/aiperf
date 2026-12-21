// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared application state held inside axum's `State<Arc<AppState>>`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_core::clock::RealClockAnchor;
use bytes::Bytes;
use http_body_util::Empty;
use parking_lot::Mutex;

use crate::config::MockServerConfig;
use crate::dcgm::{DcgmFaker, DcgmPool};
use crate::metrics::MetricRecorder;
use crate::node_exporter::NodeExporterFaker;
use crate::prefix_cache::PrefixCache;
use crate::request::capture::{RequestCapture, RequestCaptureStore};
use crate::request::recorder::RequestRecorder;
use crate::scheduler::BatchScheduler;
use crate::websocket::WebSocketCaptureStore;

/// A mock-server state that cannot be built from its startup configuration.
#[derive(Debug)]
pub enum AppStateError {
    /// `--accuracy-dataset` could not be read or parsed. Accuracy mode cannot
    /// satisfy its contract without the dataset, so startup fails.
    AccuracyDataset {
        /// The configured dataset path.
        path: String,
        /// Why loading it failed.
        reason: String,
    },
    /// `--orca-load-header` is not a legal HTTP header value, so no response
    /// could carry it.
    OrcaLoadHeader {
        /// The configured header value.
        value: String,
    },
    /// A Prometheus exposition registry could not be built (an invalid or
    /// duplicate metric descriptor).
    Metrics(prometheus::Error),
    /// A DCGM faker could not be built from the `--dcgm-*` options.
    Dcgm {
        /// Why the faker rejected its options.
        reason: String,
    },
}

impl std::fmt::Display for AppStateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AccuracyDataset { path, reason } => {
                write!(f, "failed to load --accuracy-dataset {path:?}: {reason}")
            }
            Self::OrcaLoadHeader { value } => write!(
                f,
                "--orca-load-header {value:?} is not a valid HTTP header value \
                 (visible ASCII, spaces and tabs only)"
            ),
            Self::Dcgm { reason } => write!(f, "invalid --dcgm-gpu-name: {reason}"),
            Self::Metrics(error) => write!(f, "failed to build the metric registries: {error}"),
        }
    }
}

impl std::error::Error for AppStateError {}

pub struct AppState {
    pub config: MockServerConfig,
    pub recorder: MetricRecorder,
    pub dcgm: DcgmPool,
    /// Fake node-exporter exposition state.
    pub node_exporter: NodeExporterFaker,
    /// `--record-requests` JSONL/ISL-OSL recorder; absent unless
    /// the flag is set (which requires a real tokenizer and forces
    /// `--workers=1`).
    pub request_recorder: Option<Arc<RequestRecorder>>,
    pub start_instant: Instant,
    /// Monotonic `RealClock` timeline anchor for this process. Latency injection
    /// reads `now_ns` off this anchor and sleeps via the RealClock `timerfd`
    /// primitive ([`aiperf_core::clock::sleep_ns`]), so the mock's TTFT/ITL pacing has
    /// nanosecond resolution instead of `tokio::time`'s 1 ms wheel.
    pub clock_anchor: RealClockAnchor,
    pub start_wallclock: std::time::SystemTime,
    pub error_rng: Mutex<ErrorRng>,
    /// Dedicated seeded stream that cannot perturb `mock.errors` draw order.
    pub tool_call_rng: Mutex<ToolCallRng>,
    /// Scheduler admission drives latency when enabled.
    pub scheduler: Option<Arc<BatchScheduler>>,
    /// KV-cache prefix-reuse model. Disabled only when `--disable-prefix-cache`
    /// is set without a positive `--prefix-cache-hit-rate` override.
    pub prefix_cache: Option<Arc<PrefixCache>>,
    /// Simulated Anthropic prompt cache: `(model, prefix digest)` entries seen
    /// so far, persisting for the server's lifetime with no TTL, exactly like
    /// the pin's `_ANTHROPIC_PREFIX_CACHE`
    /// in the oracle. Process-local there
    /// (`--workers > 1` misses unpredictably); per `AppState` here, which is
    /// the same scope — one per server process, including `--processes N`
    /// children.
    pub anthropic_prefix_cache: Mutex<std::collections::HashSet<(String, String)>>,
    /// Control-plane profiler lifecycle counters exposed to focused tests.
    pub profiler_state: ProfilerState,
    /// Monotone reset generation incremented by `/reset_prefix_cache`.
    pub prefix_cache_generation: AtomicU64,
    /// Seeded benchmark answers loaded by `--accuracy-dataset`.
    pub accuracy: Option<Arc<crate::accuracy::AccuracyDataset>>,
    /// Live accuracy exposed by `GET /accuracy` and Prometheus metrics.
    pub accuracy_live: crate::accuracy::AccuracyLive,
    /// HTTP client for fetching `image_url`/`video_url` content when
    /// `--fetch-content-urls` is enabled. `None` disables fetching. `HttpConnector`
    /// speaks plain HTTP only (the content server serves plain HTTP) and ignores
    /// any ambient `HTTP_PROXY`, so localhost content URLs are reached directly.
    pub content_fetch_client: Option<ContentFetchClient>,
    /// In-memory observability collector state used by integration tests.
    pub observability: crate::observability::ObservabilityState,
    pub(crate) request_capture_store: RequestCaptureStore,
    /// Per-route arrival counts, used only by opt-in deterministic HTTP faults.
    pub(crate) fault_call_counts: Mutex<HashMap<String, u64>>,
    /// Monotonic WebSocket connection identities and bounded completed captures.
    pub(crate) websocket_connections: AtomicU64,
    pub(crate) websocket_captures: WebSocketCaptureStore,
    /// Bounded response-and-conversation store for agentic cross-connection
    /// `previous_response_id` rehydration.
    pub(crate) agentic_conversations: AgenticConversationStore,
    /// Active video-generation jobs keyed by job id.
    pub(crate) video_jobs: Mutex<HashMap<String, VideoJob>>,
    /// Dedicated seeded error stream for video generation. Independent from
    /// the global `error_rng` so video error injection does not perturb the
    /// global mock error sequence.
    pub(crate) video_error_rng: Mutex<ErrorRng>,
    /// Remaining `--error-budget` count: each actually-injected error decrements
    /// it; at zero the request succeeds. `None` means unbounded (the default).
    pub(crate) error_budget_remaining: Mutex<Option<u64>>,
    /// Pre-serialized `GET /health` body. The config is immutable after
    /// construction, so readiness/liveness probes reuse one buffer instead of
    /// rebuilding the whole redacted config tree on every poll.
    pub(crate) health_body: Bytes,
    /// Pre-serialized `GET /` body, built the same way as [`Self::health_body`].
    pub(crate) root_body: Bytes,
    /// `--orca-load-header`, parsed once at startup so every response can
    /// attach it without a per-request validation path.
    pub(crate) orca_load_header: Option<axum::http::HeaderValue>,
}

/// Server-side state tracking one video-generation submit/poll/download job.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct VideoJob {
    pub id: String,
    pub prompt: String,
    pub model: String,
    pub size: Option<String>,
    /// Output video duration in seconds (the requested `seconds` form field).
    pub seconds: Option<f64>,
    pub quality: Option<String>,
    /// Requested output-video count from the submit form (`n`); defaults to 1
    /// when absent or unparsable. Stored but never read: the poll response
    /// carries no `n` field.
    pub n: u32,
    pub submitted_at: Instant,
    pub polls: AtomicUsize,
    /// Whether error injection has run on the ready→completed transition.
    pub error_checked: bool,
    /// Pre-computed wall-clock generation target derived from the input
    /// parameters; see `compute_generation_target_seconds`.
    pub generation_target_seconds: f64,
}

impl VideoJob {
    pub(crate) fn new(
        id: String,
        prompt: String,
        model: String,
        size: Option<String>,
        seconds: Option<f64>,
        quality: Option<String>,
        n: u32,
    ) -> Self {
        let generation_target_seconds = compute_generation_target_seconds(
            &prompt,
            size.as_deref(),
            quality.as_deref(),
            seconds,
        );
        Self {
            id,
            prompt,
            model,
            size,
            seconds,
            quality,
            n,
            submitted_at: Instant::now(),
            polls: AtomicUsize::new(0),
            error_checked: false,
            generation_target_seconds,
        }
    }
}

/// Derive wall-clock generation time from video-generation input parameters.
///
/// Models a realistic rendering pipeline where cost scales with:
/// - **output duration** — each output-second requires its own frame budget
/// - **resolution** — pixel count relative to 1080p baseline
/// - **quality** — hd/standard/low governs the per-frame compute budget
/// - **prompt complexity** — long prompts add a modest fixed overhead
///
/// Defaults when parameters are absent: 1080p resolution, standard quality,
/// 1.0 output-second — a typical "quick test" job completes in ~0.5s wall-clock.
fn compute_generation_target_seconds(
    prompt: &str,
    size: Option<&str>,
    quality: Option<&str>,
    output_seconds: Option<f64>,
) -> f64 {
    let output_seconds = output_seconds.unwrap_or(1.0);

    // Pixel-count ratio relative to 1080p. Unknown size → baseline.
    let resolution_factor = size
        .and_then(parse_resolution_pixels)
        .map(|px| px as f64 / (1920.0 * 1080.0))
        .unwrap_or(1.0);

    // Quality tier scales the per-frame compute budget.
    let quality_factor = match quality {
        Some("hd") | Some("high") => 1.0,
        Some("standard") | Some("medium") => 0.5,
        Some("low") | Some("draft") => 0.2,
        _ => 0.5, // absent → standard
    };

    // Prompt complexity: up to 1.5× multiplier for very long prompts,
    // modeling more complex scene descriptions requiring more diffusion steps.
    let prompt_chars = prompt.chars().count() as f64;
    let prompt_factor = 1.0 + (prompt_chars / 500.0).clamp(0.0, 1.0) * 0.5;

    // Base: 1.0s wall-clock per output-second at 1080p hd with a short prompt.
    output_seconds * resolution_factor * quality_factor * prompt_factor
}

/// Parse a size string like `"1920x1080"` into total pixel count.
fn parse_resolution_pixels(size: &str) -> Option<u64> {
    let (w_str, h_str) = size.split_once('x')?;
    let w: u64 = w_str.trim().parse().ok()?;
    let h: u64 = h_str.trim().parse().ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    Some(w * h)
}

/// Pooled plain-HTTP client used to fetch content URLs. `Empty<Bytes>` is the
/// request body (GET carries none); responses are drained via `BodyExt::collect`.
pub type ContentFetchClient = hyper_util::client::legacy::Client<
    hyper_util::client::legacy::connect::HttpConnector,
    Empty<Bytes>,
>;

pub struct ErrorRng {
    rng: aiperf_core::rng::RustRandomGenerator,
}

impl ErrorRng {
    /// Build the error-injection RNG. When a root seed is provided, the
    /// actual stream is derived from the canonical `mock.errors` namespace.
    /// When `None`, the derived stream seeds from OS entropy.
    pub fn new(seed: Option<u64>) -> Self {
        let rng =
            aiperf_core::rng::RngRoot::new(seed).derive(aiperf_core::rng::namespace::MOCK_ERRORS);
        Self { rng }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f64 {
        self.rng.random()
    }
}

/// Seeded RNG for the per-request tool-call decision. Kept on a dedicated
/// `mock.tool_calls` stream (derived off the same `--random-seed` root) so its
/// draws are reproducible and independent of the error stream.
pub struct ToolCallRng {
    rng: aiperf_core::rng::RustRandomGenerator,
}

/// Server-local profiler lifecycle counters for control-route testing.
#[derive(Debug, Default)]
pub struct ProfilerState {
    starts: AtomicU64,
    stops: AtomicU64,
}

impl ProfilerState {
    /// Record one profiler-start control action.
    pub fn note_start(&self) {
        self.starts.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one profiler-stop control action.
    pub fn note_stop(&self) {
        self.stops.fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot the number of profiler starts observed so far.
    pub fn starts(&self) -> u64 {
        self.starts.load(Ordering::Relaxed)
    }

    /// Snapshot the number of profiler stops observed so far.
    pub fn stops(&self) -> u64 {
        self.stops.load(Ordering::Relaxed)
    }
}

impl ToolCallRng {
    pub fn new(seed: Option<u64>) -> Self {
        let rng = aiperf_core::rng::RngRoot::new(seed).derive("mock.tool_calls");
        Self { rng }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> f64 {
        self.rng.random()
    }
}

/// One agentic conversation entry retained for cross-connection continuation.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct AgenticConversation {
    /// The response identity the client references via `previous_response_id`.
    pub response_id: String,
    /// The conversation identity (stable across turns).
    pub conversation_id: String,
}

/// Bounded completed-response store for cross-connection continuation.
///
/// Modeled on `WebSocketCaptureStore`: a `VecDeque` under one `parking_lot::Mutex`
/// with oldest-out eviction at capacity.
pub(crate) struct AgenticConversationStore {
    capacity: usize,
    entries: parking_lot::Mutex<VecDeque<AgenticConversation>>,
}

impl AgenticConversationStore {
    /// Create a store. `capacity` is the hard bound; oldest entries are evicted
    /// when a new entry is pushed that would exceed it.
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: parking_lot::Mutex::new(VecDeque::new()),
        }
    }

    /// Store one completed conversation. Evicts oldest if at capacity.
    pub(crate) fn push(&self, entry: AgenticConversation) {
        if self.capacity == 0 {
            return;
        }
        let mut entries = self.entries.lock();
        while entries.len() >= self.capacity {
            entries.pop_front();
        }
        entries.push_back(entry);
    }

    /// Look up a conversation by response identity.
    pub(crate) fn find_by_response_id(&self, response_id: &str) -> Option<AgenticConversation> {
        self.entries
            .lock()
            .iter()
            .find(|entry| entry.response_id == response_id)
            .cloned()
    }

    /// Count of retained entries.
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().len()
    }
}

impl AppState {
    pub fn build(config: MockServerConfig) -> Result<Arc<Self>, AppStateError> {
        Self::build_with_request_recorder(config, None)
    }

    pub fn build_with_request_recorder(
        config: MockServerConfig,
        request_recorder: Option<Arc<RequestRecorder>>,
    ) -> Result<Arc<Self>, AppStateError> {
        // Load the dataset before the scheduler or any sampler starts, so a
        // bad path fails startup without leaving background work behind.
        let accuracy = match config.accuracy_dataset.as_ref() {
            Some(path) => {
                let dataset =
                    crate::accuracy::AccuracyDataset::load(std::path::Path::new(path), &config)
                        .map_err(|reason| AppStateError::AccuracyDataset {
                            path: path.clone(),
                            reason,
                        })?;
                tracing::info!(rows = dataset.len(), %path, "Accuracy dataset loaded");
                Some(Arc::new(dataset))
            }
            None => None,
        };
        let recorder = MetricRecorder::with_enabled(!config.no_metrics)
            .map_err(AppStateError::Metrics)?
            .with_delayed_first_prefill_observation(config.delayed_first_prefill_observation_ms);
        let dcgm_pool = Self::build_dcgm_pool(&config)?;
        let orca_load_header = config
            .orca_load_header
            .as_deref()
            .map(|value| {
                axum::http::HeaderValue::from_str(value).map_err(|_| {
                    AppStateError::OrcaLoadHeader {
                        value: value.to_string(),
                    }
                })
            })
            .transpose()?;
        let scheduler = if config.scheduler_enabled {
            let s = BatchScheduler::new(&config);
            s.start();
            Some(s)
        } else {
            None
        };
        let prefix_cache = PrefixCache::from_config(&config).map(Arc::new);
        let content_fetch_client = config.fetch_content_urls.then(|| {
            hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
                .build_http()
        });
        // The config is immutable after construction, so the two public
        // discovery bodies are serialized once here and reused by every probe.
        let public_config = config.public_config_dump();
        let health_body = Bytes::from(
            serde_json::json!({"status": "healthy", "config": &public_config}).to_string(),
        );
        let root_body = Bytes::from(
            serde_json::json!({
                "message": "AIPerf Mock Server",
                "version": "2.0.0",
                "config": &public_config,
            })
            .to_string(),
        );
        let state = Arc::new(AppState {
            error_rng: Mutex::new(ErrorRng::new(config.random_seed)),
            tool_call_rng: Mutex::new(ToolCallRng::new(config.random_seed)),
            video_error_rng: Mutex::new(ErrorRng::new(
                config.random_seed.map(|s| s.wrapping_add(1)),
            )),
            error_budget_remaining: Mutex::new(config.error_budget),
            config: config.clone(),
            recorder,
            dcgm: dcgm_pool,
            node_exporter: NodeExporterFaker::new(),
            request_recorder,
            start_instant: Instant::now(),
            clock_anchor: RealClockAnchor::now(),
            start_wallclock: std::time::SystemTime::now(),
            scheduler,
            prefix_cache,
            anthropic_prefix_cache: Mutex::new(std::collections::HashSet::new()),
            profiler_state: ProfilerState::default(),
            prefix_cache_generation: AtomicU64::new(0),
            accuracy,
            accuracy_live: crate::accuracy::AccuracyLive::default(),
            content_fetch_client,
            observability: crate::observability::ObservabilityState::default(),
            request_capture_store: RequestCaptureStore::new(config.request_capture_capacity),
            fault_call_counts: Mutex::new(HashMap::new()),
            websocket_connections: AtomicU64::new(0),
            websocket_captures: WebSocketCaptureStore::new(config.websocket_capture_capacity),
            agentic_conversations: AgenticConversationStore::new(config.websocket_capture_capacity),
            video_jobs: Mutex::new(HashMap::new()),
            health_body,
            root_body,
            orca_load_header,
        });

        if config.dcgm_auto_load {
            let state_weak = Arc::downgrade(&state);
            state.recorder.throughput.register_callback(
                std::sync::Arc::new(move |load: f64| {
                    if let Some(s) = state_weak.upgrade() {
                        s.dcgm.set_load(load);
                    }
                }),
                config.dcgm_min_throughput,
                config.dcgm_window_sec,
            );
        }

        Ok(state)
    }

    /// Snapshot bounded raw HTTP captures in arrival order.
    pub fn request_captures(&self) -> Vec<RequestCapture> {
        self.request_capture_store.snapshot()
    }

    /// Clear retained raw HTTP captures without restarting the server.
    pub fn clear_request_captures(&self) {
        self.request_capture_store.clear();
    }

    fn build_dcgm_pool(config: &MockServerConfig) -> Result<DcgmPool, AppStateError> {
        // An explicit `--dcgm-seed` takes precedence; otherwise each faker uses
        // an indexed `mock.dcgm` stream under `--random-seed`.
        let faker_seed = |idx: u64| -> Option<u64> {
            if let Some(s) = config.dcgm_seed {
                Some(s + idx)
            } else {
                config.random_seed.and_then(|root| {
                    aiperf_core::rng::RngRoot::new(Some(root))
                        .derive_indexed_seed(aiperf_core::rng::namespace::MOCK_DCGM, idx)
                })
            }
        };
        let faker = |idx: u64| {
            DcgmFaker::new(
                &config.dcgm_gpu_name,
                config.dcgm_num_gpus,
                faker_seed(idx),
                &config.dcgm_hostname,
                config.dcgm_hostname_label,
            )
            .map_err(|reason| AppStateError::Dcgm { reason })
        };
        Ok(DcgmPool::new(vec![faker(0)?, faker(1)?]))
    }

    pub fn uptime_secs(&self) -> f64 {
        self.start_wallclock
            .elapsed()
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }

    pub fn inject_error(&self) -> bool {
        let rate = self.config.error_rate;
        if rate <= 0.0 {
            return false;
        }
        let v = self.error_rng.lock().next();
        if v * 100.0 >= rate {
            return false;
        }
        self.take_error_budget()
    }

    /// Spend one `--error-budget` unit: false when the budget is set and
    /// exhausted, true while it lasts (or when unset).
    fn take_error_budget(&self) -> bool {
        let mut budget = self.error_budget_remaining.lock();
        match *budget {
            Some(0) => false,
            Some(remaining) => {
                *budget = Some(remaining - 1);
                true
            }
            None => true,
        }
    }

    /// Decide whether to inject a pre-stream error for this request, and if so
    /// which HTTP status code to return.
    ///
    /// Both draws use `mock.errors`; the status is uniform over
    /// `--error-status-codes`, whose default is `[500]`. Both seeded draws run
    /// before the `--error-budget` gate, so a bounded run selects the same
    /// requests (and statuses) as the unbounded run with the same seed and only
    /// the injection is suppressed past the budget.
    pub fn inject_error_status(&self) -> Option<u16> {
        let rate = self.config.error_rate;
        if rate <= 0.0 {
            return None;
        }
        let code = {
            let mut rng = self.error_rng.lock();
            if rng.next() * 100.0 >= rate {
                return None;
            }
            let codes = &self.config.error_status_codes;
            if codes.is_empty() {
                500
            } else {
                let idx = ((rng.next() * codes.len() as f64) as usize).min(codes.len() - 1);
                codes[idx]
            }
        };
        if !self.take_error_budget() {
            return None;
        }
        Some(code)
    }

    /// Same as [`Self::inject_error_status`] but draws from the video-specific
    /// error RNG so video error injection does not perturb the global
    /// `mock.errors` stream.
    pub fn inject_video_error_status(&self) -> Option<u16> {
        let rate = self.config.error_rate;
        if rate <= 0.0 {
            return None;
        }
        let mut rng = self.video_error_rng.lock();
        if rng.next() * 100.0 >= rate {
            return None;
        }
        let codes = &self.config.error_status_codes;
        if codes.is_empty() {
            return Some(500);
        }
        let idx = ((rng.next() * codes.len() as f64) as usize).min(codes.len() - 1);
        Some(codes[idx])
    }

    /// Seeded decision whether a *streaming* request should fail mid-stream
    /// (emit a few token frames, then a terminal `event: error` SSE frame). The
    /// draw comes from the same `mock.errors` stream, so it is reproducible
    /// under `--random-seed`. `--error-midstream-rate` is a 0.0–1.0 probability.
    pub fn inject_midstream(&self) -> bool {
        let rate = self.config.error_midstream_rate;
        if rate <= 0.0 {
            return false;
        }
        self.error_rng.lock().next() < rate
    }

    /// Seeded decision whether a *streaming* request should fail mid-stream
    /// with an OpenAI-compatible structured `data: {"error": ...}` envelope
    /// (followed by `[DONE]`) instead of completing. The draw comes from the
    /// same `mock.errors` stream, so it is reproducible under `--random-seed`.
    /// `--error-midstream-structured-rate` is a 0.0–1.0 probability.
    pub fn inject_midstream_structured(&self) -> bool {
        let rate = self.config.error_midstream_structured_rate;
        if rate <= 0.0 {
            return false;
        }
        self.error_rng.lock().next() < rate
    }

    /// Seeded decision whether this chat request should answer with a function
    /// tool call instead of a plain assistant turn. The draw comes from the
    /// dedicated `mock.tool_calls` stream, so it is reproducible under
    /// `--random-seed`. `--tool-call-rate` is a 0.0–1.0 probability.
    pub fn inject_tool_call(&self) -> bool {
        let rate = self.config.tool_call_rate;
        if rate <= 0.0 {
            return false;
        }
        self.tool_call_rng.lock().next() < rate
    }

    /// Borrow the profiler lifecycle counters for assertions.
    pub fn profiler_state(&self) -> &ProfilerState {
        &self.profiler_state
    }

    /// Count successful prefix-cache reset control requests.
    pub fn prefix_cache_generation(&self) -> u64 {
        self.prefix_cache_generation.load(Ordering::Relaxed)
    }

    /// Reset prefix-cache state and advance the observable generation counter.
    pub fn reset_prefix_cache(&self) {
        if let Some(prefix_cache) = &self.prefix_cache {
            prefix_cache.clear();
        }
        self.prefix_cache_generation.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn error_budget_caps_injected_errors() {
        let state = AppState::build(MockServerConfig {
            error_rate: 100.0,
            error_status_codes: vec![400],
            error_budget: Some(2),
            random_seed: Some(7),
            ..MockServerConfig::default()
        })
        .expect("mock-server state builds");
        let results: Vec<Option<u16>> = (0..5).map(|_| state.inject_error_status()).collect();
        assert_eq!(
            results,
            vec![Some(400), Some(400), None, None, None],
            "the budget caps injections at 2 and then suppresses them"
        );
    }

    #[tokio::test]
    async fn error_budget_unbounded_by_default() {
        let state = AppState::build(MockServerConfig {
            error_rate: 100.0,
            error_status_codes: vec![400],
            random_seed: Some(7),
            ..MockServerConfig::default()
        })
        .expect("mock-server state builds");
        assert!((0..5).all(|_| state.inject_error_status() == Some(400)));
    }

    #[test]
    fn unknown_dcgm_gpu_name_fails_state_build() {
        let Err(error) = AppState::build(MockServerConfig {
            dcgm_gpu_name: "not-a-gpu".to_string(),
            ..MockServerConfig::default()
        }) else {
            panic!("an unknown DCGM GPU name must not build a state");
        };
        assert!(matches!(error, AppStateError::Dcgm { .. }), "{error}");
        assert!(error.to_string().contains("not-a-gpu"), "{error}");
        assert!(error.to_string().contains("--dcgm-gpu-name"), "{error}");
    }

    #[tokio::test]
    async fn error_budget_preserves_the_unbounded_selection_sequence() {
        // At a partial rate with multiple status codes, the bounded run must
        // inject exactly the first N requests the unbounded run injects — same
        // positions, same statuses: both seeded draws run before the budget
        // gate, so the shared stream never diverges.
        let unbounded = AppState::build(MockServerConfig {
            error_rate: 50.0,
            error_status_codes: vec![400, 503],
            random_seed: Some(11),
            ..MockServerConfig::default()
        })
        .expect("mock-server state builds");
        let sequence: Vec<Option<u16>> = (0..40).map(|_| unbounded.inject_error_status()).collect();
        let mut remaining = 2;
        let expected: Vec<Option<u16>> = sequence
            .iter()
            .map(|code| {
                if code.is_some() && remaining > 0 {
                    remaining -= 1;
                    *code
                } else {
                    None
                }
            })
            .collect();
        assert!(
            expected.iter().filter(|code| code.is_some()).count() == 2,
            "seed 11 must select twice in 40 draws"
        );

        let bounded = AppState::build(MockServerConfig {
            error_rate: 50.0,
            error_status_codes: vec![400, 503],
            error_budget: Some(2),
            random_seed: Some(11),
            ..MockServerConfig::default()
        })
        .expect("mock-server state builds");
        let capped: Vec<Option<u16>> = (0..40).map(|_| bounded.inject_error_status()).collect();
        assert_eq!(capped, expected, "same positions and statuses as unbounded");
    }

    #[tokio::test]
    async fn error_budget_also_caps_the_grpc_error_path() {
        let state = AppState::build(MockServerConfig {
            error_rate: 100.0,
            error_budget: Some(1),
            random_seed: Some(7),
            ..MockServerConfig::default()
        })
        .expect("mock-server state builds");
        assert!(state.inject_error());
        assert!(!state.inject_error(), "the bool (gRPC) path shares the cap");
    }

    fn sample_conversation(response_id: &str) -> AgenticConversation {
        AgenticConversation {
            response_id: response_id.to_owned(),
            conversation_id: "conv-1".to_owned(),
        }
    }

    #[test]
    fn generation_target_scales_with_resolution() {
        // 720p (half the pixels of 1080p) should be faster.
        let hd = compute_generation_target_seconds("prompt", Some("1920x1080"), None, Some(2.0));
        let sd = compute_generation_target_seconds("prompt", Some("1280x720"), None, Some(2.0));
        // 1280×720 / (1920×1080) ≈ 0.444
        let expected_ratio = (1280.0 * 720.0) / (1920.0 * 1080.0);
        let actual_ratio = sd / hd;
        assert!(
            (actual_ratio - expected_ratio).abs() < 0.01,
            "resolution scaling: hd={hd:.3} sd={sd:.3} ratio={actual_ratio:.3} expected={expected_ratio:.3}"
        );
    }

    #[test]
    fn generation_target_scales_with_quality() {
        let hd = compute_generation_target_seconds("prompt", None, Some("hd"), Some(1.0));
        let std = compute_generation_target_seconds("prompt", None, Some("standard"), Some(1.0));
        let low = compute_generation_target_seconds("prompt", None, Some("low"), Some(1.0));
        assert!((hd / std - 2.0).abs() < 0.01, "hd vs standard");
        assert!((std / low - 2.5).abs() < 0.01, "standard vs low");
    }

    #[test]
    fn generation_target_scales_with_output_seconds() {
        let one = compute_generation_target_seconds("prompt", None, None, Some(1.0));
        let five = compute_generation_target_seconds("prompt", None, None, Some(5.0));
        assert!((five / one - 5.0).abs() < 0.01);
    }

    #[test]
    fn generation_target_prompt_complexity_caps_at_1_5x() {
        // baseline: quality default=standard (0.5), output=1.0s → 1.0 * 1.0 * 0.5 * 1.0 = 0.5s
        let short = compute_generation_target_seconds(".", None, None, Some(1.0));
        let long = compute_generation_target_seconds(&"x".repeat(600), None, None, Some(1.0));
        let ratio = long / short;
        assert!(
            ratio > 1.01,
            "long prompt ({}) should be slower than short ({})",
            long,
            short
        );
        assert!(
            ratio < 1.51,
            "prompt factor should cap at 1.5×, got {} vs {}",
            long,
            short
        );
    }

    #[test]
    fn generation_target_default_parameters() {
        let t = compute_generation_target_seconds("prompt", None, None, None);
        // baseline: 1.0s output, 1080p, standard(0.5), short-prompt(1.0+x) ≈ 0.5s
        assert!(t > 0.45 && t < 0.7, "default target {t} should be ~0.5s");
    }

    #[test]
    fn generation_target_4k_hd_10s_output() {
        // 4K hd 10s output: 3840×2160/1920×1080 = 4×, hd = 1.0×, output = 10×
        // and moderate prompt factor: "prompt" = 6 chars, 6/500*0.5 ≈ 0.006+1.0 = ~1.006
        let t =
            compute_generation_target_seconds("prompt", Some("3840x2160"), Some("hd"), Some(10.0));
        // expected ≈ 10 * 4 * 1.0 * 1.006 ≈ 40s
        assert!(t > 35.0 && t < 45.0, "4K hd 10s target {t} should be ~40s");
    }

    #[test]
    fn parse_resolution_rejects_bogus() {
        assert_eq!(parse_resolution_pixels("abc"), None);
        assert_eq!(parse_resolution_pixels("0x1080"), None);
        assert_eq!(parse_resolution_pixels("1920x0"), None);
        assert_eq!(parse_resolution_pixels("1920x"), None);
    }

    #[test]
    fn parse_resolution_1920x1080() {
        assert_eq!(parse_resolution_pixels("1920x1080"), Some(2_073_600));
    }

    #[test]
    fn store_evicts_oldest_at_capacity() {
        let store = AgenticConversationStore::new(2);
        store.push(sample_conversation("resp-1"));
        store.push(sample_conversation("resp-2"));
        assert_eq!(store.len(), 2);
        store.push(sample_conversation("resp-3"));
        assert_eq!(store.len(), 2);
        // Oldest (resp-1) evicted.
        assert!(store.find_by_response_id("resp-1").is_none());
        assert!(store.find_by_response_id("resp-2").is_some());
        assert!(store.find_by_response_id("resp-3").is_some());
    }

    #[test]
    fn store_zero_capacity_noops() {
        let store = AgenticConversationStore::new(0);
        store.push(sample_conversation("resp-1"));
        assert_eq!(store.len(), 0);
        assert!(store.find_by_response_id("resp-1").is_none());
    }

    #[test]
    fn store_cross_connection_rehydration() {
        // Simulation: connection A completes "resp-1"; connection B looks it up.
        let store = AgenticConversationStore::new(8);
        store.push(sample_conversation("resp-1"));
        // Later, on a different connection:
        let found = store.find_by_response_id("resp-1");
        assert!(found.is_some());
        assert_eq!(found.unwrap().conversation_id, "conv-1");
    }
}
