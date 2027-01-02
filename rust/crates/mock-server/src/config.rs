// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mock server configuration - CLI args + `MOCK_SERVER_*` env vars.

use clap::Parser;
use serde::{Deserialize, Serialize};

use crate::accuracy::{AccuracyFormat, AccuracyMatch};
use crate::grpc::GrpcBehavior;
use crate::prefix_cache::EvictionPolicy;

const MAX_WEBSOCKET_CONTENT_EVENTS: u32 = 10_000;
const MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES: usize = 4_096;

/// Wire placement and field names for generated speculative-decoding statistics.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecDecodeFlavor {
    /// Response-root vLLM metrics.
    #[default]
    Vllm,
    /// Per-choice TensorRT-LLM metrics.
    Trtllm,
    /// Root SGLang response extension.
    Sglang,
}

fn parse_spec_decode_rate(value: &str) -> Result<f64, String> {
    let rate: f64 = value.parse().map_err(|_| "expected a number".to_string())?;
    if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
        return Err("expected a finite rate between zero and one".to_string());
    }
    Ok(rate)
}

/// Selects which test-only WebSocket routes the mock server exposes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum WebSocketMode {
    /// Do not expose WebSocket routes.
    #[default]
    Disabled,
    /// Expose the serialized-turn route.
    TurnSerialized,
    /// Expose the duplex Realtime route.
    Realtime,
    /// Expose both WebSocket routes.
    Both,
}

/// Selects the deterministic WebSocket behavior the mock server emits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum WebSocketScenario {
    /// Emit normal content and terminal events.
    #[default]
    Normal,
    /// Emit content only in the terminal event.
    DoneOnly,
    /// Close after content but before a terminal event.
    CloseBeforeTerminal,
    /// Drop the transport after a terminal event.
    DirtyCloseAfterTerminal,
    /// Drop the next reused serialized-turn connection before output.
    StaleReuse,
    /// Reject an invalid serialized-turn continuation.
    RejectContinuation,
    /// Emit Realtime output before input commit.
    InterleavedRealtime,
}

/// Selects an optional control frame before the first WebSocket content event.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum WebSocketControl {
    /// Do not inject a control frame.
    #[default]
    None,
    /// Inject a Ping frame.
    Ping,
    /// Inject a Pong frame.
    Pong,
}

/// Selects the deterministic behavior for the agentic WebSocket route.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum WebSocketAgenticScenario {
    /// Emit a plain text turn.
    #[default]
    Text,
    /// Emit a reasoning item followed by a message item.
    ReasoningMessage,
    /// Emit a function-call assistant turn.
    FunctionCall,
    /// Emit a custom-tool-call assistant turn.
    CustomToolCall,
    /// Emit a compaction turn with encrypted_content.
    Compaction,
    /// Emit a response.failed upstream error.
    UpstreamFailure,
    /// Emit one stray content frame after the terminal.
    PostTerminalFrame,
}

/// Selects where the `_aiperf_ws_operation` metadata marker is echoed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum WebSocketMetadataEcho {
    /// Echo metadata on `response.created` and `response.in_progress`.
    #[default]
    Both,
    /// Echo metadata only on `response.created`.
    CreatedOnly,
    /// Do not echo metadata on any event.
    None,
}

/// Selects how cache reads appear in `usage.prompt_tokens_details`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum CacheReporting {
    /// Python AIPerf's shape (default): always emit `prompt_tokens_details` with
    /// a FABRICATED `cached_tokens` — a deterministic 30-60% of the prompt,
    /// seeded from the prompt text (Python AIPerf's `create_usage`)
    /// — regardless of the real prefix-cache simulation.
    #[default]
    Simulated,
    /// Always emit `prompt_tokens_details` with the REAL prefix-cache
    /// simulation's `cached_tokens` (0 on a cold request): measurement-honest
    /// reporting for cache-sensitive experiments.
    Always,
    /// Emit `prompt_tokens_details` with `cached_tokens` forced to 0: a server
    /// that reports the breakdown but never serves hits.
    Zero,
    /// Omit `prompt_tokens_details` entirely: a server that reports token usage
    /// without cache reporting (the hint condition). Conflicts with
    /// `--usage-prompt-audio-tokens`, which populates that object.
    Off,
}

/// Selects which label name the DCGM endpoints emit for the host.
/// dcgm-exporter renamed `Hostname` to lowercase `hostname`
/// (NVIDIA/dcgm-exporter#655); the mock keeps the legacy casing by default so
/// existing consumers keep seeing the pre-rename wire shape, and `lowercase`
/// reproduces current exporter output.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "snake_case")]
#[serde(rename_all = "snake_case")]
pub enum DcgmHostnameLabel {
    /// Legacy pre-rename `Hostname` label.
    #[default]
    Legacy,
    /// Current dcgm-exporter lowercase `hostname` label.
    Lowercase,
}

impl DcgmHostnameLabel {
    /// The exact Prometheus label name emitted on the wire.
    pub fn label_name(self) -> &'static str {
        match self {
            Self::Legacy => "Hostname",
            Self::Lowercase => "hostname",
        }
    }
}

/// Process log level accepted by `--log-level` / `MOCK_SERVER_LOG_LEVEL`.
///
/// A closed set: an unknown level is refused at parse time with the accepted
/// values listed, rather than being silently downgraded to `INFO`. Matching is
/// case-insensitive so the vendored oracle's uppercase spellings (`DEBUG`,
/// `INFO`, …) keep working, and `warn` is an alias for `warning`. `critical`
/// collapses to the `ERROR` threshold because `tracing` has no `CRITICAL`
/// level.
///
/// This accepted set is a deliberate superset of the oracle's, which is a
/// case-sensitive `Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]`:
/// case-insensitivity is required so
/// `--log-level ERROR` keeps working, and `trace` matches the `aiperf` CLI's
/// own `--log-level`. Nothing the oracle accepts is refused.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum, Serialize, Deserialize)]
#[clap(rename_all = "lower")]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Trace,
    Debug,
    #[default]
    Info,
    /// `warning` (alias `warn`).
    #[value(alias = "warn")]
    Warning,
    Error,
    Critical,
}

/// The `--version` string baked in by `build.rs`: the package version plus
/// the git revision (and `-dirty` marker), or the bare package version
/// outside a git checkout.
const VERSION_STRING: &str = env!("AIPERF_VERSION");

#[derive(Debug, Clone, Parser, Serialize, Deserialize)]
#[command(name = "aiperf-mock-server", about = "AIPerf Mock Server (Rust)", version = VERSION_STRING)]
pub struct MockServerConfig {
    #[arg(short = 'p', long, env = "MOCK_SERVER_PORT", default_value_t = 8000)]
    pub port: u16,

    /// Opt-in credential-backed ChatGPT Codex bridge, not simulated inference.
    /// Reads the nested credential JSON named by AIPERF_CODEX_AUTH_FILE.
    #[arg(long, env = "MOCK_SERVER_CODEX_BRIDGE", default_value_t = false)]
    #[serde(default)]
    pub codex_bridge: bool,

    #[arg(
        long,
        alias = "bind",
        env = "MOCK_SERVER_HOST",
        default_value = "127.0.0.1"
    )]
    pub host: String,

    /// Set `SO_REUSEPORT` on the default engine's TCP listeners (HTTP/HTTPS
    /// on `--port`, the `--processes` balancer frontend, and `--grpc-port`),
    /// so several independent mock processes of the same user can bind one
    /// port and the kernel spreads accepted connections across them. Off by
    /// default: a second process on an occupied port then fails with
    /// `EADDRINUSE` instead of silently taking part of its connections.
    /// Linux only; startup fails if it is requested elsewhere or the kernel
    /// refuses it. `--uring` and `--blocking` always set `SO_REUSEPORT` on
    /// their per-core listeners, so it changes nothing there; it is rejected
    /// with `--ludicrous-speed` and `--codex-bridge`.
    #[arg(long, env = "MOCK_SERVER_REUSE_PORT", default_value_t = false)]
    #[serde(default)]
    pub reuse_port: bool,

    /// Optional gRPC listener port. When set, a second listener serves the
    /// KServe OIP v2 `GRPCInferenceService` (`ModelInfer`, `ModelStreamInfer`,
    /// `ModelReady`, `ServerLive`, `ServerReady`), the Riva ASR/TTS/NLP methods
    /// and the SGLang runtime.v1 `Generate`/`TextGenerate`/`HealthCheck` methods
    /// over h2c on `--host:<this>`. Unset means no gRPC listener.
    /// The HTTP-only L4 balancer ignores this option with `--processes > 1`.
    #[arg(long, env = "MOCK_SERVER_GRPC_PORT")]
    pub grpc_port: Option<u16>,

    /// Optional Unix-domain socket path. When set, the server binds a
    /// `UnixListener` at this path and serves the axum router over HTTP/1.1
    /// (the runner's UDS transport is HTTP/1.1-only:
    /// `aiperf_core::transport_http_wire::client::connection` connects a `UnixStream` and
    /// negotiates h1). A stale socket file at the path is unlinked first. The
    /// TCP frontend on `--port` continues in parallel. The TCP-only L4 balancer
    /// ignores this option with `--processes > 1`.
    #[arg(long, env = "MOCK_SERVER_UDS")]
    pub uds: Option<String>,

    /// Path to a PEM certificate chain enabling the HTTPS (and, with
    /// `--grpc-port`, `grpcs`) frontend. Paired with `--tls-key`; supplying one
    /// without the other is an error. When set, accepted TCP streams are wrapped
    /// in a rustls handshake advertising ALPN `h2`+`http/1.1` before hyper sees
    /// them, so the mock is a target for AIPerf's `https://`/`grpcs://`
    /// transports. Unset (and `--tls-self-signed` unset) keeps cleartext.
    #[arg(long, env = "MOCK_SERVER_TLS_CERT")]
    pub tls_cert: Option<String>,

    /// Path to the PEM private key (PKCS#8, RSA/PKCS#1, or SEC1) matching
    /// `--tls-cert`.
    #[arg(long, env = "MOCK_SERVER_TLS_KEY")]
    pub tls_key: Option<String>,

    /// Serve HTTPS (and `grpcs`) with an in-memory self-signed certificate for
    /// `127.0.0.1`/`localhost`, generated fresh at startup. Convenient for local
    /// TLS integration runs where the client disables verification
    /// (`endpoint.ssl_verify=false`); ignored when `--tls-cert`/`--tls-key` are
    /// given.
    #[arg(
        long,
        env = "MOCK_SERVER_TLS_SELF_SIGNED",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub tls_self_signed: bool,
    /// When set, the KServe gRPC `ModelInfer` handler behaves as a NON-LLM
    /// embedding model (like a Triton `python`-backend embedder): it consumes the
    /// input text tensor and returns a single `FP32` embedding tensor of this
    /// dimension (shape `[1, dim]`) instead of a generated `BYTES` text output.
    /// This exercises the `kserve_v2_embeddings` STRING-in / FP32-out contract.
    /// Only unary `ModelInfer` supports embeddings.
    #[arg(long, env = "MOCK_SERVER_GRPC_EMBEDDING_DIM")]
    pub grpc_embedding_dim: Option<usize>,

    /// Output-tensor behavior for the KServe gRPC (and HTTP `/v2/.../infer`)
    /// inference handler. `auto` (the default) inspects the request's INPUT
    /// tensor names to decide what to emit — a `passages` tensor means the
    /// `kserve_v2_rankings` path (emit a numeric `scores` FP32 tensor), a
    /// `prompt` tensor with no `text_input` means the `kserve_v2_images` path
    /// (emit a `generated_image` BYTES tensor), and anything else (`text_input`,
    /// with or without an `image` tensor for `kserve_v2_vlm`) generates text and
    /// emits a `text_output` BYTES tensor. The explicit `text` / `rankings` /
    /// `images` values force one behavior regardless of the input tensors, for a
    /// single-purpose target. `grpc_embedding_dim`, when set, still overrides all
    /// of these for unary `ModelInfer` (FP32 embedding output).
    #[arg(
        long,
        env = "MOCK_SERVER_GRPC_BEHAVIOR",
        value_enum,
        default_value = "auto"
    )]
    pub grpc_behavior: GrpcBehavior,

    /// Tokio worker-thread count. `0` (the default) means auto = nproc; any
    /// explicit value, including `1`, is honored verbatim.
    #[arg(short = 'w', long, env = "MOCK_SERVER_WORKERS", default_value_t = 0)]
    pub workers: usize,

    /// Number of server processes to run behind a built-in round-robin load
    /// balancer. `1` serves in one process. `N > 1`
    /// turns this process into a lightweight L4 (TCP) round-robin balancer: it
    /// binds `--host:--port`, spawns `N` child `aiperf-mock-server` processes on
    /// internal loopback ports carrying this exact config, and splices each
    /// accepted connection to the next backend in rotation. This lets the mock
    /// use independent allocators and tokio runtimes while exposing one
    /// OpenAI-compatible frontend. `0` = auto = number of
    /// CPUs. When auto-dividing, each child's tokio `--workers` defaults to
    /// `max(1, nproc / processes)` so the total worker-thread count stays bounded.
    #[arg(long, env = "MOCK_SERVER_PROCESSES", default_value_t = 1)]
    pub processes: usize,

    /// HTTP/2 `SETTINGS_MAX_CONCURRENT_STREAMS` advertised to clients. Bounds how
    /// many requests a single h2 connection may have in flight at once; hyper's
    /// default (~200) caps concurrent-request stress tests. Raise it (e.g.
    /// `2000000`) to hold hundreds of thousands / millions of simultaneous
    /// streams on one connection. `0` leaves hyper's default untouched.
    #[arg(long, env = "MOCK_SERVER_MAX_CONCURRENT_STREAMS", default_value_t = 0)]
    pub max_concurrent_streams: u32,

    #[arg(short = 't', long, env = "MOCK_SERVER_TTFT", default_value_t = 20.0)]
    pub ttft: f64,

    #[arg(long, env = "MOCK_SERVER_ITL", default_value_t = 5.0)]
    pub itl: f64,

    /// Per-ISL-token TTFT scaling (ms). Effective TTFT =
    /// `ttft + ttft_per_isl_token_ms * prompt_token_count`, modeling prefill
    /// cost that scales with prompt length (e.g. 0.05 ~= 50ms per 1k input
    /// tokens). Default 0.0 keeps TTFT constant.
    #[arg(long, env = "MOCK_SERVER_TTFT_PER_ISL_TOKEN_MS", default_value_t = 0.0)]
    pub ttft_per_isl_token_ms: f64,

    /// TTFT concurrency penalty (ms): `ttft_ms += ttft_concurrency_quad_ms *
    /// active_inflight^2`, modeling prefill contention that grows super-linearly
    /// with load. Analytic mode only (ignored when the scheduler is enabled).
    #[arg(
        long,
        env = "MOCK_SERVER_TTFT_CONCURRENCY_QUAD_MS",
        default_value_t = 0.0
    )]
    pub ttft_concurrency_quad_ms: f64,

    /// Per-OSL-token ITL scaling (ms): `itl_ms += itl_per_osl_token_ms *
    /// osl_tokens`. Analytic mode only.
    #[arg(long, env = "MOCK_SERVER_ITL_PER_OSL_TOKEN_MS", default_value_t = 0.0)]
    pub itl_per_osl_token_ms: f64,

    /// Concurrency-linear ITL penalty (ms): `itl_ms += itl_concurrency_lin_ms *
    /// active_inflight`. Analytic mode only.
    #[arg(
        long,
        env = "MOCK_SERVER_ITL_CONCURRENCY_LIN_MS",
        default_value_t = 0.0
    )]
    pub itl_concurrency_lin_ms: f64,

    /// Lognormal TTFT jitter coefficient of variation (stddev/mean). 0 = none.
    #[arg(long, env = "MOCK_SERVER_TTFT_JITTER_CV", default_value_t = 0.0)]
    pub ttft_jitter_cv: f64,

    /// Lognormal ITL jitter coefficient of variation (stddev/mean). 0 = none.
    #[arg(long, env = "MOCK_SERVER_ITL_JITTER_CV", default_value_t = 0.0)]
    pub itl_jitter_cv: f64,

    /// Delay in milliseconds between the last content-bearing streamed chunk
    /// and the trailing usage-only chunk / `[DONE]` frame, for chat and text
    /// completion streaming. 0 = no delay (the default: the trailing chunk
    /// follows immediately, with no intervening await).
    #[arg(
        long,
        env = "MOCK_SERVER_TRAILING_USAGE_DELAY_MS",
        default_value_t = 0.0
    )]
    pub trailing_usage_delay_ms: f64,

    /// Enable the step-based batched scheduler. When true, requests compete for
    /// per-step decode and prefill slots, producing a realistic throughput-vs-
    /// concurrency saturation knee. When false, the closed-form analytic
    /// TTFT/ITL model (the `*_per_*` / `*_concurrency_*` knobs) is used.
    #[arg(long, env = "MOCK_SERVER_SCHEDULER_ENABLED", default_value_t = false, action = clap::ArgAction::SetTrue)]
    pub scheduler_enabled: bool,

    /// Virtual decode-step cadence (ms). Each step admits up to
    /// `scheduler_max_batch_size` decode tokens.
    #[arg(long, env = "MOCK_SERVER_SCHEDULER_STEP_MS", default_value_t = 5.0)]
    pub scheduler_step_ms: f64,

    /// Maximum concurrent decoders served per step (the effective batch size);
    /// the saturation knee lands at concurrency ~= this value.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_MAX_BATCH_SIZE",
        default_value_t = 256
    )]
    pub scheduler_max_batch_size: usize,

    /// Maximum prefill chunks admitted per step. Lower = prefill becomes the
    /// binding constraint, producing TTFT cliffs under concurrent arrivals.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_MAX_PREFILL_CHUNKS_PER_STEP",
        default_value_t = 8
    )]
    pub scheduler_max_prefill_chunks_per_step: usize,

    /// Tokens per prefill chunk; a prompt of P tokens needs ceil(P/chunk) chunks.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_PREFILL_CHUNK_TOKENS",
        default_value_t = 512
    )]
    pub scheduler_prefill_chunk_tokens: usize,

    /// Fixed prefill chunks per request, overriding the ISL-derived count when
    /// positive. Use this to make TTFT (queue wait) independent of prompt length —
    /// matching servers where TTFT is dominated by scheduling/queueing rather
    /// than raw prefill compute. 0 = derive from ISL and chunk size.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_PREFILL_CHUNKS_PER_REQUEST",
        default_value_t = 0
    )]
    pub scheduler_prefill_chunks_per_request: usize,

    /// Per-request lognormal (mean-1) coefficient of variation applied to the
    /// prefill chunk count, so queue-wait/TTFT spreads request-to-request
    /// (TTFT CV ~= this value). 0 = every request has identical prefill work.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_PREFILL_WORK_CV",
        default_value_t = 0.0
    )]
    pub scheduler_prefill_work_cv: f64,

    /// Per-step lognormal (mean-1) coefficient of variation applied to the
    /// decode and prefill admit budgets, so the server drains at a fluctuating
    /// rate instead of a perfectly smooth one — adds realistic throughput
    /// burstiness / temporal autocorrelation to TTFT and tok/s. 0 = smooth.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_ADMIT_JITTER_CV",
        default_value_t = 0.0
    )]
    pub scheduler_admit_jitter_cv: f64,

    /// Sublinear prefill-throughput exponent. The per-step prefill chunk budget
    /// scales as `(occupancy / ref)^exponent` (floored at the base budget),
    /// where `occupancy` is the live in-flight request count (prefill + decode
    /// waiters). This models chunked prefill piggybacking on a fuller decode
    /// batch: more load means more prefill throughput, so queue-wait/TTFT grows
    /// SUBLINEARLY with concurrency (`TTFT ~ C^(1 - exponent)`). 0 = fixed rate
    /// (TTFT grows linearly with concurrency). Derivable from two trace points:
    /// `exponent = 1 - log(ttft2/ttft1) / log(c2/c1)`.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_PREFILL_THROUGHPUT_EXPONENT",
        default_value_t = 0.0
    )]
    pub scheduler_prefill_throughput_exponent: f64,

    /// Reference occupancy (in-flight request count) at which the prefill budget
    /// equals its base. 0 = use `scheduler_max_batch_size`. Only matters when
    /// `scheduler_prefill_throughput_exponent > 0`; it sets where the sublinear
    /// scaling pivots and is absorbed by tuning, so the exponent alone fixes the
    /// concurrency SHAPE.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_PREFILL_THROUGHPUT_REF",
        default_value_t = 0
    )]
    pub scheduler_prefill_throughput_ref: usize,

    /// Enable goodput-collapse modeling: once the decode queue overloads, the
    /// per-step admit budget shrinks toward a floor, so aggregate tok/s actually
    /// drops past the knee (models preemption/admission thrash).
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_GOODPUT_COLLAPSE_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub scheduler_goodput_collapse_enabled: bool,

    /// Decode-queue overload ratio (queue_len / max_batch) at which goodput
    /// collapse begins.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_GOODPUT_COLLAPSE_THRESHOLD",
        default_value_t = 1.5
    )]
    pub scheduler_goodput_collapse_threshold: f64,

    /// How fast the effective batch shrinks past threshold:
    /// `shrink = (overload - threshold) * slope`, capped at `(1 - floor)`.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_GOODPUT_COLLAPSE_SLOPE",
        default_value_t = 0.5
    )]
    pub scheduler_goodput_collapse_slope: f64,

    /// Floor fraction of `max_batch_size` the effective budget bottoms at under
    /// full collapse.
    #[arg(
        long,
        env = "MOCK_SERVER_SCHEDULER_GOODPUT_COLLAPSE_FLOOR",
        default_value_t = 0.3
    )]
    pub scheduler_goodput_collapse_floor: f64,

    /// Disable content-addressed KV-cache (prefix) reuse. By default the mock
    /// models radix prefix caching like SGLang (which has it ON by default,
    /// `--disable-radix-cache=False`): a prompt's leading blocks that match a
    /// cached prefix skip prefill, lowering TTFT, and are reported as
    /// `usage.prompt_tokens_details.cached_tokens`. Hits occur only on genuinely
    /// shared prefixes such as multi-turn history and system prompts. Uses
    /// SGLang's `--disable-radix-cache`.
    #[arg(
        long,
        env = "MOCK_SERVER_DISABLE_PREFIX_CACHE",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub disable_prefix_cache: bool,

    /// Tokens per cache block (prefix-matching granularity). Default 1 matches
    /// SGLang's default `page_size=1` (token-granular radix matching). Larger =
    /// coarser matching, like a paged KV cache with bigger pages.
    #[arg(
        long,
        env = "MOCK_SERVER_PREFIX_CACHE_BLOCK_TOKENS",
        default_value_t = 1
    )]
    pub prefix_cache_block_tokens: usize,

    /// Cache capacity in blocks of `--prefix-cache-block-tokens` tokens, so the
    /// default block size of 1 makes this a token count (LRU eviction by
    /// default). Bounds the reuse window: once
    /// exceeded, least-recently-used prefixes go cold and stop hitting. Uses
    /// SGLang's `max_total_num_tokens` KV pool (which it derives from
    /// mem-fraction-static x GPU memory); the default is a representative
    /// single-large-GPU pool. Scale to your deployment for fidelity.
    #[arg(
        long,
        env = "MOCK_SERVER_PREFIX_CACHE_CAPACITY_BLOCKS",
        default_value_t = 500_000
    )]
    pub prefix_cache_capacity_blocks: usize,

    /// Override: force this fraction (0..1) of every prompt to be served from
    /// cache, bypassing content addressing. Use to study a target hit rate on
    /// workloads without natural prefix sharing. 0 = content-addressed matching.
    #[arg(long, env = "MOCK_SERVER_PREFIX_CACHE_HIT_RATE", default_value_t = 0.0)]
    pub prefix_cache_hit_rate: f64,

    /// Let prefix-cache hits reduce prefill work (and thus TTFT). OFF by default:
    /// in a saturated, queue-bound regime (e.g. the calibrated dsv4 agentic
    /// profile) TTFT is contention-dominated and empirically independent of
    /// cache hits (measured R^2 ~ 0.04), so the cache is reported in usage but
    /// does not move latency. Enable for an unsaturated server where freeing
    /// prefill compute genuinely lowers TTFT.
    #[arg(
        long,
        env = "MOCK_SERVER_PREFIX_CACHE_LATENCY_AWARE",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub prefix_cache_latency_aware: bool,

    /// Cache-read reporting in `usage.prompt_tokens_details`: `simulated`
    /// (default) matches Python AIPerf — a fabricated deterministic 30-60%
    /// `cached_tokens`, independent of the prefix-cache simulation; `always`
    /// reports the REAL prefix-cache simulation's `cached_tokens` (0 on a cold
    /// request); `zero` emits the breakdown with `cached_tokens` forced to 0;
    /// `off` omits `prompt_tokens_details` entirely, reproducing a server that
    /// reports token usage without cache reporting. Reporting only: the
    /// prefix-cache simulation and `--prefix-cache-latency-aware` TTFT credit
    /// are unaffected. `off` conflicts with `--usage-prompt-audio-tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_CACHE_REPORTING",
        value_enum,
        default_value = "simulated"
    )]
    pub cache_reporting: CacheReporting,

    /// KV-cache eviction policy applied when the prefix cache is at capacity.
    /// SGLang-compatible radix eviction policy (default `lru`); choices:
    /// lru, lfu, fifo, mru, filo, priority, slru. Only observable under capacity
    /// pressure (set `--prefix-cache-capacity-blocks` below the working set);
    /// otherwise nothing is evicted and every policy behaves identically. The
    /// `priority` policy needs a per-request `priority` field in the payload.
    #[arg(
        long,
        env = "MOCK_SERVER_PREFIX_CACHE_EVICTION_POLICY",
        value_enum,
        default_value = "lru"
    )]
    pub prefix_cache_eviction_policy: EvictionPolicy,

    #[arg(
        long,
        env = "MOCK_SERVER_EMBEDDING_BASE_LATENCY",
        default_value_t = 10.0
    )]
    pub embedding_base_latency: f64,

    #[arg(
        long,
        env = "MOCK_SERVER_EMBEDDING_PER_INPUT_LATENCY",
        default_value_t = 2.0
    )]
    pub embedding_per_input_latency: f64,

    #[arg(long, env = "MOCK_SERVER_RANKING_BASE_LATENCY", default_value_t = 10.0)]
    pub ranking_base_latency: f64,

    #[arg(
        long,
        env = "MOCK_SERVER_RANKING_PER_PASSAGE_LATENCY",
        default_value_t = 1.0
    )]
    pub ranking_per_passage_latency: f64,

    #[arg(
        long,
        env = "MOCK_SERVER_IMAGE_RETRIEVAL_BASE_LATENCY",
        default_value_t = 10.0
    )]
    pub image_retrieval_base_latency: f64,

    #[arg(
        long,
        env = "MOCK_SERVER_IMAGE_RETRIEVAL_PER_IMAGE_LATENCY",
        default_value_t = 5.0
    )]
    pub image_retrieval_per_image_latency: f64,

    /// Actually HTTP-GET `image_url`/`video_url` values in chat and
    /// `/v1/image/infer` requests instead of treating them as opaque strings.
    /// Off by default so existing runs with fake/non-routable URLs are
    /// unaffected; enable to exercise an AIPerf content server (or any URL
    /// host) end to end, triggering its serving and transfer-record path.
    #[arg(long, env = "MOCK_SERVER_FETCH_CONTENT_URLS", default_value_t = false)]
    pub fetch_content_urls: bool,

    /// Per-request timeout (seconds) for content-URL fetches when
    /// `--fetch-content-urls` is enabled. Nonnegative rounded duration, at most
    /// 9223372036.854775807 seconds (`i64::MAX` nanoseconds).
    #[arg(
        long,
        env = "MOCK_SERVER_CONTENT_FETCH_TIMEOUT",
        default_value_t = 30.0
    )]
    pub content_fetch_timeout: f64,

    /// Process log level. An unknown level is refused at parse time with the
    /// accepted values listed.
    #[arg(
        long,
        env = "MOCK_SERVER_LOG_LEVEL",
        value_enum,
        ignore_case = true,
        default_value = "info"
    )]
    pub log_level: LogLevel,

    #[arg(
        short = 'v',
        long,
        env = "MOCK_SERVER_VERBOSE",
        default_value_t = false
    )]
    pub verbose: bool,

    #[arg(short = 'f', long, env = "MOCK_SERVER_FAST", default_value_t = false)]
    pub fast: bool,

    /// Emit SGLang `/generate` stream frames as per-token deltas instead of
    /// the upstream-default cumulative output-ID prefix.
    #[arg(
        long,
        env = "MOCK_SERVER_SGLANG_INCREMENTAL_STREAMING_OUTPUT",
        default_value_t = false
    )]
    pub sglang_incremental_streaming_output: bool,

    /// Emit the docs-canonical split streaming usage on `/v1/messages`
    /// (pin `anthropic_split_usage`): `message_delta` carries `output_tokens`
    /// only, instead of the modern cumulative usage object.
    #[arg(
        long,
        env = "MOCK_SERVER_ANTHROPIC_SPLIT_USAGE",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    #[serde(default)]
    pub anthropic_split_usage: bool,

    /// Override generated response length for deterministic integration tests.
    ///
    /// The request's authored generation cap remains visible on the wire. This
    /// only fixes the mock response length after request parsing.
    #[arg(long, env = "MOCK_SERVER_FIXED_OUTPUT_TOKENS")]
    pub fixed_output_tokens: Option<usize>,

    /// Emits deterministic speculative-decoding statistics on
    /// OpenAI-compatible chat responses. Disabled by default.
    #[arg(long, env = "MOCK_SERVER_SPEC_DECODE_ENABLED", default_value_t = false)]
    pub spec_decode_enabled: bool,

    /// Engine wire flavor for speculative-decoding statistics.
    #[arg(
        long,
        env = "MOCK_SERVER_SPEC_DECODE_FLAVOR",
        value_enum,
        default_value = "vllm"
    )]
    pub spec_decode_flavor: SpecDecodeFlavor,

    /// Fixed draft width; null in direct configuration emits an unbounded width.
    #[arg(long, env = "MOCK_SERVER_SPEC_DECODE_NUM_SPEC_TOKENS", default_value = "3", value_parser = clap::value_parser!(u32).range(1..))]
    pub spec_decode_num_spec_tokens: Option<u32>,

    /// Target acceptance rate used to derive consistent integer counts.
    #[arg(long, env = "MOCK_SERVER_SPEC_DECODE_ACCEPTANCE_RATE", default_value = "0.5", value_parser = parse_spec_decode_rate)]
    pub spec_decode_acceptance_rate: f64,

    /// Emits the given verbatim value as the `endpoint-load-metrics` ORCA
    /// response header on chat/completions/responses responses, streaming and
    /// non-streaming. Disabled (no header) by default. The mock server does
    /// not construct or validate ORCA payloads — it echoes exactly what is
    /// configured, so a test picks the TEXT/JSON/BIN dialect by varying this
    /// value.
    #[arg(long, env = "MOCK_SERVER_ORCA_LOAD_HEADER")]
    pub orca_load_header: Option<String>,

    /// Extra verbatim response headers on `/v1/chat/completions` responses
    /// (streaming and non-streaming), each `Name: value`; repeat the flag for
    /// each header. Test tooling for response-header handling in clients and
    /// capture planes (e.g. a credential-class header beside a control).
    /// Pairs that do not parse as an HTTP header name/value are skipped.
    #[arg(long = "chat-response-header")]
    pub chat_response_headers: Vec<String>,

    /// Enables test-only WebSocket routes.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_MODE",
        value_enum,
        default_value = "disabled"
    )]
    pub websocket_mode: WebSocketMode,

    /// Selects the deterministic WebSocket scenario.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_SCENARIO",
        value_enum,
        default_value = "normal"
    )]
    pub websocket_scenario: WebSocketScenario,

    /// Number of content events before the terminal WebSocket event.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_CONTENT_EVENTS",
        default_value_t = 1
    )]
    pub websocket_content_events: u32,

    /// Delay before the first WebSocket content event in milliseconds.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_FIRST_CONTENT_DELAY_MS",
        default_value_t = 20.0
    )]
    pub websocket_first_content_delay_ms: f64,

    /// Delay between WebSocket content events in milliseconds.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_CONTENT_INTERVAL_MS",
        default_value_t = 5.0
    )]
    pub websocket_content_interval_ms: f64,

    /// Maximum wire fragment size for emitted WebSocket text messages.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_FRAGMENT_BYTES",
        default_value_t = 0
    )]
    pub websocket_fragment_bytes: usize,

    /// Optional control frame emitted immediately before first WebSocket content.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_CONTROL_BEFORE_CONTENT",
        value_enum,
        default_value = "none"
    )]
    pub websocket_control_before_content: WebSocketControl,

    /// Maximum completed connection captures retained by the mock server.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_CAPTURE_CAPACITY",
        default_value_t = 1_024
    )]
    pub websocket_capture_capacity: usize,

    /// Maximum raw HTTP request captures retained for integration tests.
    /// At capacity, GET metrics scrapes yield to other request traffic.
    /// Zero disables capture and keeps the ordinary request path unchanged.
    #[arg(
        long,
        env = "MOCK_SERVER_REQUEST_CAPTURE_CAPACITY",
        default_value_t = 0
    )]
    pub request_capture_capacity: usize,

    /// Maximum decoded WebSocket application message size in bytes.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_MAX_MESSAGE_BYTES",
        default_value_t = 8_388_608
    )]
    pub websocket_max_message_bytes: usize,

    /// Enable the agentic WebSocket endpoint on `GET /v1/responses`. Orthogonal
    /// to `--websocket-mode`: the existing `/mock/websocket/*` routes are
    /// independent and their defaults do not change.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_AGENTIC",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub websocket_agentic: bool,

    /// Override the per-route metadata-echo default. `None` keeps the route
    /// default: `both` on existing `/mock/websocket/*` routes, `none` on the
    /// agentic route (the realistic gateway is the default).
    #[arg(long, env = "MOCK_SERVER_WEBSOCKET_METADATA_ECHO", value_enum)]
    pub websocket_metadata_echo: Option<WebSocketMetadataEcho>,

    /// Selects the deterministic agentic WebSocket scenario.
    #[arg(
        long,
        env = "MOCK_SERVER_WEBSOCKET_AGENTIC_SCENARIO",
        value_enum,
        default_value = "text"
    )]
    pub websocket_agentic_scenario: WebSocketAgenticScenario,

    /// WARNING: NOT A REALISTIC MOCK SERVER. Raw-throughput extreme test
    /// only — skips the real mock server entirely and serves a single
    /// HARD-CODED response (`fastmock.rs`) at ultra-low latency instead.
    /// Unlike `--fast` (which still runs full request handling with
    /// simulated delays zeroed), this bypasses routing, latency simulation,
    /// token rendering, endpoint dispatch, and every other `--*` flag —
    /// request contents are ignored, and every request on `--host:--port`
    /// (and `--uds`, if set) gets the same fixed chat-completion /
    /// model-list payload. Use ONLY to saturate a transport or client path
    /// at the ceiling of what the wire can carry; never for behavioral,
    /// correctness, or benchmark-accuracy testing. Aliased as `--plaid`.
    #[arg(
        long,
        alias = "plaid",
        env = "MOCK_SERVER_LUDICROUS_SPEED",
        default_value_t = false
    )]
    pub ludicrous_speed: bool,

    /// Which API shape `--ludicrous-speed`/`--plaid` serves.
    ///
    /// Resolved once at startup rather than per request: routing on the request
    /// path would put a scan on the hot path, and this server exists to have no
    /// per-request work at all. The shape is a property of the run, so the
    /// client's `--endpoint-type` must be matched here: the endpoint adapters
    /// are strict about the `object` discriminator, so a chat payload answering
    /// a completions run parses to no response data and the run aborts with
    /// "All N inference request(s) failed". Ignored unless `--ludicrous-speed`
    /// is set.
    #[arg(
        long,
        env = "MOCK_SERVER_PLAID_ENDPOINT",
        value_enum,
        default_value = "chat"
    )]
    pub plaid_endpoint: PlaidEndpoint,

    /// Emit one `INFO` access-log line per served request (method, path, and
    /// status) on every HTTP engine: the axum router (default engine,
    /// `--blocking` fallback, and `--codex-bridge`), the hand-rolled fast
    /// paths (`--blocking`, `--uring`), and `--ludicrous-speed`.
    ///
    /// Explicit-only by design: Python AIPerf additionally enables
    /// access logging whenever its level is `debug`; this flag does not, so a
    /// `--verbose` run stays quiet. Unlike uvicorn's line, no client address
    /// is emitted — the hand-rolled engines do not carry peer identity
    /// through their request framing, and nothing in the documented
    /// verification needs it.
    #[arg(
        long,
        env = "MOCK_SERVER_ACCESS_LOGS",
        default_value_t = false,
        action = clap::ArgAction::SetTrue,
    )]
    pub access_logs: bool,

    /// Optional API key required on the oracle's HTTP inference paths.
    #[arg(long, env = "MOCK_SERVER_API_KEY", hide_env_values = true)]
    pub api_key: Option<String>,

    /// Header carrying the inference API key; Authorization also accepts Bearer.
    #[arg(
        long,
        env = "MOCK_SERVER_AUTH_HEADER_NAME",
        default_value = "Authorization"
    )]
    pub auth_header_name: String,

    #[arg(long, env = "MOCK_SERVER_ERROR_RATE", default_value_t = 0.0)]
    pub error_rate: f64,

    /// HTTP status codes injected when `--error-rate` fires. Comma-separated
    /// (e.g. `429,503,400,500`); the mock picks one per injected error via the
    /// seeded `mock.errors` RNG stream, so the sequence is reproducible under
    /// `--random-seed`. Defaults to `500`.
    #[arg(
        long,
        env = "MOCK_SERVER_ERROR_STATUS_CODES",
        value_delimiter = ',',
        default_value = "500"
    )]
    pub error_status_codes: Vec<u16>,

    /// `Retry-After` header value (whole seconds) emitted on injected `429` and
    /// `503` responses — the backoff hint a real rate-limited / overloaded
    /// backend returns and that AIPerf's retry policy reads.
    #[arg(long, env = "MOCK_SERVER_ERROR_RETRY_AFTER", default_value_t = 1)]
    pub error_retry_after: u64,

    /// Cap the number of injected errors per mock process: at most this many
    /// requests selected by the seeded `--error-rate` draw actually fail (the
    /// HTTP status-injection and gRPC error paths share the cap), and every
    /// later request succeeds. Under `--processes N` each process keeps its own
    /// cap. Opt-in test knob for phase-selective failure injection (e.g. fail
    /// every warmup request, then run profiling clean). Unset means unbounded.
    /// Has no effect when `--error-rate` is 0.
    #[arg(long, env = "MOCK_SERVER_ERROR_BUDGET")]
    pub error_budget: Option<u64>,

    /// Seeded probability (0.0–1.0) that a *streaming* chat request emits a few
    /// normal token frames and then a terminal mid-stream SSE error
    /// (`event: error`) instead of completing. Exercises the runner's
    /// mid-stream error path, which pre-stream injection never reaches. The
    /// decision is drawn from the seeded `mock.errors` stream.
    #[arg(long, env = "MOCK_SERVER_ERROR_MIDSTREAM_RATE", default_value_t = 0.0)]
    pub error_midstream_rate: f64,

    /// Seeded probability (0.0–1.0) that a *streaming* chat request emits a few
    /// normal token frames, then an OpenAI-compatible structured mid-stream
    /// error envelope (`data: {"error": {...}}`) followed by `data: [DONE]` —
    /// the GPT-OSS/Harmony parser-failure shape — instead of completing.
    /// Exercises the runner's structured-data error classification, which the
    /// named `event: error` path (`--error-midstream-rate`) never reaches. The
    /// decision is drawn from the seeded `mock.errors` stream ahead of the
    /// named-error draw; when both rates are set a request fails at most one
    /// way, structured first.
    #[arg(
        long,
        env = "MOCK_SERVER_ERROR_MIDSTREAM_STRUCTURED_RATE",
        default_value_t = 0.0
    )]
    pub error_midstream_structured_rate: f64,

    /// When nonzero, the structured mid-stream error envelope's `error`
    /// value is a list nested this many levels (`data: {"error": [[[…]]]} `)
    /// instead of the usual object. Exercises the runner's envelope-depth
    /// parity with the oracle's orjson budgets: a value deeper
    /// than 254 levels escapes as the oracle's uncaught recursion-limit
    /// `TypeError` (exported code-less with the `TypeError` type name) rather
    /// than an `SSEResponseError`. `0` keeps the object envelope.
    #[arg(
        long,
        env = "MOCK_SERVER_ERROR_MIDSTREAM_STRUCTURED_DEPTH",
        default_value_t = 0
    )]
    pub error_midstream_structured_depth: u32,

    /// Delay in milliseconds before the FIRST request's
    /// `vllm:request_prefill_time_seconds` observation becomes visible at the
    /// metrics endpoints; the response itself completes normally. Every later
    /// request's prefill observation publishes synchronously. Models an
    /// inference server whose histogram pipeline publishes asynchronously, so
    /// scrapers can be exercised against an observation that crosses a
    /// warmup/profiling phase boundary.
    /// Opt-in testing knob: `0` disables it. On engines without a tokio
    /// runtime (`--blocking`/`--uring`) the observation publishes synchronously
    /// instead.
    #[arg(
        long,
        env = "MOCK_SERVER_DELAYED_FIRST_PREFILL_OBSERVATION_MS",
        default_value_t = 0
    )]
    pub delayed_first_prefill_observation_ms: u64,

    #[arg(long, env = "MOCK_SERVER_RANDOM_SEED")]
    pub random_seed: Option<u64>,

    #[arg(long, env = "MOCK_SERVER_DCGM_GPU_NAME", default_value = "h200")]
    pub dcgm_gpu_name: String,

    #[arg(long, env = "MOCK_SERVER_DCGM_NUM_GPUS", default_value_t = 2)]
    pub dcgm_num_gpus: u32,

    #[arg(long, env = "MOCK_SERVER_DCGM_MIN_THROUGHPUT", default_value_t = 100)]
    pub dcgm_min_throughput: u32,

    #[arg(long, env = "MOCK_SERVER_DCGM_WINDOW_SEC", default_value_t = 1.0)]
    pub dcgm_window_sec: f64,

    #[arg(long, env = "MOCK_SERVER_DCGM_HOSTNAME", default_value = "localhost")]
    pub dcgm_hostname: String,

    #[arg(
        long,
        env = "MOCK_SERVER_DCGM_HOSTNAME_LABEL",
        default_value = "legacy"
    )]
    pub dcgm_hostname_label: DcgmHostnameLabel,

    #[arg(long, env = "MOCK_SERVER_DCGM_SEED")]
    pub dcgm_seed: Option<u64>,

    #[arg(
        long,
        env = "MOCK_SERVER_DCGM_AUTO_LOAD",
        default_value_t = true,
        action = clap::ArgAction::Set,
    )]
    pub dcgm_auto_load: bool,

    /// Tokenizer for `--record-requests` ISL accounting. `"builtin"` (the
    /// default) or `"o200k_base"` uses the bundled tiktoken o200k_base
    /// encoding, matching the oracle's default; any other value is treated
    /// as a HuggingFace repository ID (resolved at the `main` revision).
    /// Local directory paths are not supported.
    #[arg(long, env = "MOCK_SERVER_TOKENIZER", default_value = "builtin")]
    pub tokenizer: String,

    /// Only `main` is accepted. Non-default revisions fail closed because the
    /// native recorder's HuggingFace loader cannot establish another pin.
    #[arg(long, env = "MOCK_SERVER_TOKENIZER_REVISION", default_value = "main")]
    pub tokenizer_revision: String,

    /// Must remain false: the native tokenizer loader never executes remote code.
    #[arg(
        long,
        env = "MOCK_SERVER_TOKENIZER_TRUST_REMOTE_CODE",
        default_value_t = false
    )]
    pub tokenizer_trust_remote_code: bool,

    #[arg(long, env = "MOCK_SERVER_NO_TOKENIZER", default_value_t = false)]
    pub no_tokenizer: bool,

    /// Path to a JSONL file for recording per-request ISL (tokenized input
    /// length) and requested OSL. When set, the server tokenizes each request
    /// inline (reusing the configured `--tokenizer`) and writes one record per
    /// request; a summary of the distributions is written to
    /// `<path>.summary.json` on shutdown. Requires a real tokenizer
    /// (incompatible with `--no-tokenizer`) and forces `--workers=1`.
    #[arg(long, env = "MOCK_SERVER_RECORD_REQUESTS")]
    pub record_requests: Option<String>,

    /// Also write JSON inference request bodies (including failed calls) to
    /// `<record-requests>.bodies.jsonl`. Opt-in: bodies may contain secrets.
    #[arg(
        long,
        env = "MOCK_SERVER_RECORD_REQUEST_BODIES",
        requires = "record_requests"
    )]
    pub record_request_bodies: bool,

    /// Also record the full request headers in each `<record-requests>.bodies.jsonl`
    /// row as a `headers` array of `[name, value]` pairs, in the order the HTTP
    /// layer yields them and preserving repeated names. Opt-in; requires
    /// `--record-request-bodies`. Credential-bearing values (`Authorization`,
    /// `Proxy-Authorization`, `Api-Key`, `X-Api-Key`, `Cookie`) are written as
    /// `[REDACTED]`; header names are lowercased by the HTTP layer.
    #[arg(
        long,
        env = "MOCK_SERVER_RECORD_REQUEST_HEADERS",
        requires = "record_request_bodies"
    )]
    pub record_request_headers: bool,

    /// Fail this one-based call number independently for each JSON inference route.
    #[arg(long, env = "MOCK_SERVER_FAIL_REQUEST", value_parser = clap::value_parser!(u64).range(1..))]
    pub fail_request: Option<u64>,

    /// Fail when a string in input/prompt/messages/query contains this literal.
    /// Combined with --fail-request using OR; empty strings are rejected.
    #[arg(long, env = "MOCK_SERVER_FAIL_WHEN_INPUT_CONTAINS")]
    pub fail_when_input_contains: Option<String>,

    /// Restrict deterministic failures to this exact JSON inference URI path.
    #[arg(long, env = "MOCK_SERVER_FAIL_ENDPOINT")]
    pub fail_endpoint: Option<String>,

    /// HTTP status for deterministic failures (400 through 599; defaults to 400).
    /// An explicitly supplied status requires a deterministic failure trigger.
    #[arg(long, env = "MOCK_SERVER_FAIL_STATUS", value_parser = clap::value_parser!(u16).range(400..600))]
    pub fail_status: Option<u16>,

    /// JSON response body for deterministic failures; defaults to an OpenAI error.
    #[arg(long, env = "MOCK_SERVER_FAIL_BODY")]
    pub fail_body: Option<serde_json::Value>,

    /// Disable all Prometheus metric recording on the request hot path. Every
    /// `/metrics`, `/vllm/metrics`, `/sglang/metrics`, etc. endpoint still
    /// responds but reports zeros. Under saturating load the per-request
    /// metric updates (histogram observes and shared-counter increments across
    /// vLLM/SGLang/TRT-LLM/Dynamo telemetry) are a large fraction of server
    /// CPU; this flag trades that telemetry for maximum request throughput.
    /// Behavioral response content is unaffected. Use for raw-throughput runs
    /// that do not scrape server metrics.
    #[arg(long, env = "MOCK_SERVER_NO_METRICS", default_value_t = false)]
    pub no_metrics: bool,

    /// Serve the request hot path on an io_uring thread-per-core engine
    /// (monoio) instead of the tokio/hyper stack, to exceed the async runtime's
    /// per-request scheduling ceiling. Requires a build with `--features uring`;
    /// currently handles the non-streaming OpenAI chat-completions path with
    /// full real behavior (parse, tokenize, metrics, deterministic response).
    /// Implies `--fast` semantics on the served path (zero simulated latency).
    #[arg(long, env = "MOCK_SERVER_URING", default_value_t = false)]
    pub uring: bool,

    /// Serve the request hot path on a blocking thread-per-connection engine
    /// (no async runtime; `SO_REUSEPORT` accept loops + one thread per
    /// connection) instead of tokio/hyper. Same real non-streaming chat path
    /// and `--fast` semantics as `--uring`; isolates async-runtime cost from
    /// real per-request work. Always available (no extra build features).
    #[arg(long, env = "MOCK_SERVER_BLOCKING", default_value_t = false)]
    pub blocking: bool,

    /// Serve the `/metrics` family as OpenMetrics text instead of classic
    /// Prometheus text, matching the vLLM Rust frontend (which uses the
    /// `prometheus-client` OpenMetrics encoder). Sets the
    /// `application/openmetrics-text; version=1.0.0` content-type, terminates
    /// the body with `# EOF`, and drops the `_total` suffix from counter
    /// MetricFamily metadata (kept on sample lines). Has no effect with
    /// `--no-metrics`.
    #[arg(long, env = "MOCK_SERVER_OPENMETRICS", default_value_t = false)]
    pub openmetrics: bool,

    /// Path to a JSONL accuracy dataset. Each line is an object with a prompt
    /// field (`prompt`/`question`/`input`/`text`) and a gold field
    /// (`ground_truth`/`answer`/`gold`/`target`), plus optional `task`,
    /// per-row `format`, and `choices`. When set, requests whose user text
    /// matches a row return the ground-truth answer (formatted for the grader)
    /// for a seeded fraction of requests; unmatched requests fall through to the
    /// normal corpus generation.
    #[arg(long, env = "MOCK_SERVER_ACCURACY_DATASET")]
    pub accuracy_dataset: Option<String>,

    /// Default grader format used to wrap the gold answer. A per-row `format`
    /// field overrides this.
    #[arg(
        long,
        env = "MOCK_SERVER_ACCURACY_FORMAT",
        value_enum,
        default_value = "passthrough"
    )]
    pub accuracy_format: AccuracyFormat,

    /// How an incoming request's user text is matched to a dataset row.
    /// All modes whitespace-normalize; `substring` (default) also matches when a
    /// row key is contained in the request (few-shot / system-prompt wrapping);
    /// the `_ci` variants case-fold. A row may carry a dedicated `match_key`
    /// (aliases `match`/`key`/`id`) — a stable fragment guaranteed to appear in
    /// the wire prompt — which is matched instead of the full prompt.
    #[arg(
        long,
        env = "MOCK_SERVER_ACCURACY_MATCH",
        value_enum,
        default_value = "substring"
    )]
    pub accuracy_match: AccuracyMatch,

    /// Seeded fraction of matched requests returned with the correct answer
    /// (0.0–1.0). The rest return a plausible wrong answer. The verdict is
    /// deterministic in `(random_seed, prompt)`, independent of arrival order.
    #[arg(long, env = "MOCK_SERVER_ACCURACY_CORRECT_RATE", default_value_t = 1.0)]
    pub accuracy_correct_rate: f64,

    /// Seeded fraction of matched requests rendered as chain-of-thought
    /// (reasoning plus the final answer) rather than a bare answer.
    #[arg(long, env = "MOCK_SERVER_ACCURACY_COT_RATE", default_value_t = 0.0)]
    pub accuracy_cot_rate: f64,

    /// Seeded fraction of matched requests rendered as an adversarial,
    /// parser-choking response shape (leading whitespace, reasoning-only
    /// content, wrong case, boxed wrap, conflicting answers, unicode, or a
    /// streaming `object: null` frame).
    #[arg(
        long,
        env = "MOCK_SERVER_ACCURACY_ADVERSARIAL_RATE",
        default_value_t = 0.0
    )]
    pub accuracy_adversarial_rate: f64,

    /// When rendering CoT, place the reasoning in a separate `reasoning_content`
    /// field (reasoning-model shape) instead of inline before the answer.
    #[arg(
        long,
        env = "MOCK_SERVER_ACCURACY_REASONING_FIELD",
        default_value_t = true,
        action = clap::ArgAction::Set,
    )]
    pub accuracy_reasoning_field: bool,

    /// Model id advertised by `GET /v1/models` once the models endpoint is
    /// 'ready' (the Python oracle's `--default-model`).
    /// Independent of which model names appear in individual inference
    /// requests (those are echoed back as-is).
    #[arg(long, env = "MOCK_SERVER_DEFAULT_MODEL", default_value = "mock-model")]
    pub default_model: String,

    /// Comma-separated list of models to advertise on `GET /v1/models`,
    /// replacing the default single-`--default-model` listing when set
    /// (native extension; the oracle always advertises exactly one model).
    #[arg(long, env = "MOCK_SERVER_MODELS", value_delimiter = ',')]
    pub models: Vec<String>,

    /// Delay before `GET /v1/models` reports loaded models (`models_ready_delay_seconds`): within the window the route returns an
    /// empty `data` array so readiness-probe tests can exercise the retry
    /// path.
    #[arg(
        long,
        env = "MOCK_SERVER_MODELS_READY_DELAY_SECONDS",
        default_value_t = 0.0
    )]
    #[serde(default)]
    pub models_ready_delay_seconds: f64,

    /// Return 404 from `GET /v1/models` (pin `disable_models_endpoint`) so
    /// readiness-probe tests can exercise the fallback branch.
    #[arg(long, env = "MOCK_SERVER_DISABLE_MODELS_ENDPOINT")]
    #[serde(default)]
    pub disable_models_endpoint: bool,

    /// Delay before inference endpoints stop returning HTTP 503 (pin
    /// `inference_ready_delay_seconds`): within the window the four
    /// `_INFERENCE_PATHS` routes answer
    /// `{"error": "Model not ready: workers still loading weights"}` while all
    /// other routes serve normally.
    #[arg(
        long,
        env = "MOCK_SERVER_INFERENCE_READY_DELAY_SECONDS",
        default_value_t = 0.0
    )]
    #[serde(default)]
    pub inference_ready_delay_seconds: f64,

    // Zero-valued usage fields are omitted from the wire payload.
    /// Bill the WHOLE rendered prompt in `usage.prompt_tokens`: every non-user
    /// message's content, every message's `tool_calls`, and the declared
    /// `tools` schema — the way a real OpenAI-compatible server bills. Off
    /// (default) matches the Python oracle (`_extract_prompt_tokens`), which
    /// bills user-role text only. Generated output
    /// length is unaffected either way.
    #[arg(long, env = "MOCK_SERVER_USAGE_BILL_FULL_PROMPT")]
    pub usage_bill_full_prompt: bool,

    /// Prompt tokens reported as written into the KV cache, emitted as top-level
    /// `cache_creation_input_tokens` (OpenAI) and in the Anthropic `messages`
    /// usage. Feeds AIPerf `usage_prompt_cache_write_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_CACHE_WRITE_TOKENS",
        default_value_t = 0
    )]
    pub usage_cache_write_tokens: usize,

    /// Prompt cache-miss count, emitted as top-level `prompt_cache_miss_tokens`.
    /// Feeds AIPerf `usage_prompt_cache_miss_tokens`.
    #[arg(long, env = "MOCK_SERVER_USAGE_CACHE_MISS_TOKENS", default_value_t = 0)]
    pub usage_cache_miss_tokens: usize,

    /// Anthropic disjoint cache-read count, emitted as `cache_read_input_tokens`
    /// in the `messages` usage object only.
    #[arg(long, env = "MOCK_SERVER_USAGE_CACHE_READ_TOKENS", default_value_t = 0)]
    pub usage_cache_read_tokens: usize,

    /// Audio tokens attributed to the prompt, emitted under
    /// `prompt_tokens_details.audio_tokens`. Feeds `usage_prompt_audio_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_PROMPT_AUDIO_TOKENS",
        default_value_t = 0
    )]
    pub usage_prompt_audio_tokens: usize,

    /// Audio tokens attributed to model output, emitted under
    /// `completion_tokens_details.audio_tokens`. Feeds
    /// `usage_completion_audio_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_COMPLETION_AUDIO_TOKENS",
        default_value_t = 0
    )]
    pub usage_completion_audio_tokens: usize,

    /// Prompt-audio duration in seconds, emitted as top-level
    /// `prompt_audio_seconds`. Feeds `usage_prompt_audio_seconds`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_PROMPT_AUDIO_SECONDS",
        default_value_t = 0.0
    )]
    pub usage_prompt_audio_seconds: f64,

    /// Accepted predicted-output tokens, emitted under
    /// `completion_tokens_details.accepted_prediction_tokens`. Feeds
    /// `usage_accepted_prediction_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_ACCEPTED_PREDICTION_TOKENS",
        default_value_t = 0
    )]
    pub usage_accepted_prediction_tokens: usize,

    /// Rejected predicted-output tokens, emitted under
    /// `completion_tokens_details.rejected_prediction_tokens`. Feeds
    /// `usage_rejected_prediction_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_REJECTED_PREDICTION_TOKENS",
        default_value_t = 0
    )]
    pub usage_rejected_prediction_tokens: usize,

    /// Tool-definition prompt tokens, emitted as top-level
    /// `toolUsePromptTokenCount` (the exact key AIPerf's `UsageView` reads).
    /// Feeds `usage_tool_use_prompt_tokens`.
    #[arg(
        long,
        env = "MOCK_SERVER_USAGE_TOOL_USE_PROMPT_TOKENS",
        default_value_t = 0
    )]
    pub usage_tool_use_prompt_tokens: usize,

    /// Opt-in two-turn Chat script: emit one stable-ID shell call until a
    /// matching `role=tool` result is present, then finish with assistant text.
    /// Independent of `--tool-call-rate`; disabled by default.
    #[arg(
        long,
        env = "MOCK_SERVER_CHAT_TOOL_SCRIPT",
        default_value_t = false,
        action = clap::ArgAction::SetTrue
    )]
    pub chat_tool_script: bool,

    /// Opt-in agent echo-loop Chat/Responses script: two serial `echo` calls
    /// then a `submit` call (the `echo` preset's catalog), so a native agent
    /// session ends Submitted. Advances only when each stable provider ID has a
    /// Chat `role=tool` reply or Responses `function_call_output` item.
    #[arg(long, env = "MOCK_SERVER_CHAT_ECHO_SCRIPT", default_value_t = false,
        action = clap::ArgAction::SetTrue, conflicts_with = "chat_tool_script")]
    pub chat_echo_script: bool,

    /// Opt-in bounded streaming fixture: two timed ordinary content chunks
    /// and two stable-ID echo calls in one turn, then submit after BOTH replies.
    /// Only the timed Axum streaming route is supported; fast/blocking/uring
    /// modes refuse rather than silently serialize or omit the second call.
    #[arg(long, env = "MOCK_SERVER_CHAT_PARALLEL_ECHO_SCRIPT", default_value_t = false,
        action = clap::ArgAction::SetTrue,
        conflicts_with_all = ["chat_tool_script", "chat_echo_script", "chat_delegate_script", "chat_bash_script"])]
    pub chat_parallel_echo_script: bool,

    /// Opt-in fixture for the `allow_empty_content` endpoint setting: emit one
    /// explicit empty content chunk (`role=assistant, content=""`) before any
    /// streamed Chat Completions output, without token accounting. A client
    /// run with `--allow-empty-content` then anchors TTFT on that leading
    /// chunk while TTFO still waits for the first non-empty output token.
    #[arg(long, env = "MOCK_SERVER_EMIT_EMPTY_CHAT_CONTENT", default_value_t = false,
        action = clap::ArgAction::SetTrue)]
    pub emit_empty_chat_content: bool,

    /// Opt-in agent delegation Chat script (the `echo` preset with its
    /// built-in `delegate` tool): a root conversation calls `delegate` once
    /// with a fixed child instruction, then `submit` once that call has a
    /// `role=tool` reply; a conversation whose task is the fixed child
    /// instruction runs the echo script (two `echo` calls, then `submit`).
    /// Stateless: every reply is a function of the request's messages, so a
    /// conversation is a child exactly when a user message equals the fixed
    /// child instruction; a root whose own task is that text is misrouted.
    #[arg(long, env = "MOCK_SERVER_CHAT_DELEGATE_SCRIPT", default_value_t = false,
        action = clap::ArgAction::SetTrue,
        conflicts_with_all = ["chat_tool_script", "chat_echo_script"])]
    pub chat_delegate_script: bool,

    /// Opt-in bash chat script for the native `aiperf-shell-v1` preset: issue
    /// each `--chat-bash-script-command`, in order, as a `bash` tool call
    /// (stable IDs `call_mock_bash_<n>`), advancing only when the previous call
    /// has a `role=tool` reply, then a `submit` call so the session ends
    /// Submitted. The preset's Harbor double-confirm answers that first
    /// `submit` with a confirmation observation; the script then re-emits one
    /// `submit` under a fresh call id (`call_mock_bash_submit_confirm`) so the
    /// session can settle.
    #[arg(long, env = "MOCK_SERVER_CHAT_BASH_SCRIPT", default_value_t = false,
        action = clap::ArgAction::SetTrue, conflicts_with_all = ["chat_tool_script", "chat_echo_script", "chat_delegate_script"])]
    pub chat_bash_script: bool,

    /// One command of the bash script; repeat the flag for each, in order.
    #[arg(long = "chat-bash-script-command")]
    pub chat_bash_script_commands: Vec<String>,

    /// The observation window each scripted `bash` call authors, in seconds.
    ///
    /// A scripted model authors a duration the way a real one does (Harbor
    /// `bf991e49` `terminus_2.py:1310`); the preset's default when a call
    /// authors none is one second. These scripts hold commands that are meant
    /// to outlive a short window — a wall-limit scenario needs its first
    /// command still running when the stop lands, and a later stage is
    /// refused while one is live at the serial default — so the default here
    /// is the 60 s ceiling, which is what these scripts were written against.
    #[arg(
        long = "chat-bash-script-duration",
        env = "MOCK_SERVER_CHAT_BASH_SCRIPT_DURATION",
        default_value_t = 60.0
    )]
    pub chat_bash_script_duration: f64,

    /// Shell command in the scripted call; override for non-Docker proofs.
    /// The default satisfies the live-agent fixture's file check.
    #[arg(
        long,
        env = "MOCK_SERVER_CHAT_TOOL_SCRIPT_COMMAND",
        default_value = "printf accepted > /work/command-result.txt"
    )]
    pub chat_tool_script_command: String,

    /// Seeded probability (0.0–1.0) that a *chat* request answers with a
    /// function tool call (`message.tool_calls` non-streaming, `delta.tool_calls`
    /// deltas streaming) instead of a plain assistant turn. The per-request draw
    /// comes from the seeded `mock.tool_calls` stream, so which requests emit a
    /// tool call is reproducible under `--random-seed`. When a tool call fires,
    /// the finish reason becomes `tool_calls` and the emitted `usage` carries
    /// `toolUsePromptTokenCount`. Default `0.0` disables tool-call emission
    /// entirely (a normal run's payload is byte-unchanged). Only affects the
    /// OpenAI-compatible chat endpoint.
    #[arg(long, env = "MOCK_SERVER_TOOL_CALL_RATE", default_value_t = 0.0)]
    pub tool_call_rate: f64,

    /// Function name used for emitted tool calls (deterministic). Paired with
    /// `--tool-call-arguments`; the runner parses `function.name` +
    /// `function.arguments` back into the captured record.
    #[arg(
        long,
        env = "MOCK_SERVER_TOOL_CALL_NAME",
        default_value = "get_weather"
    )]
    pub tool_call_name: String,

    /// JSON-encoded argument string for emitted tool calls (deterministic). Sent
    /// verbatim as `function.arguments` (OpenAI encodes tool-call arguments as a
    /// JSON *string*, not an object). In streaming mode it is split across two
    /// `delta.tool_calls` frames so the runner's argument-concatenation merge is
    /// exercised end to end.
    #[arg(
        long,
        env = "MOCK_SERVER_TOOL_CALL_ARGUMENTS",
        default_value = r#"{"location":"NYC"}"#
    )]
    pub tool_call_arguments: String,
}

impl MockServerConfig {
    /// Public diagnostic projection, matching the oracle's own projection.
    /// Keep full Serialize intact: multi-process children must inherit the key.
    pub(crate) fn public_config_dump(&self) -> serde_json::Value {
        let mut value = serde_json::to_value(self).unwrap_or(serde_json::Value::Null);
        if let Some(config) = value.as_object_mut() {
            config.remove("api_key");
        }
        value
    }

    /// True when any TLS flag selects an HTTPS frontend (explicit cert/key pair
    /// or `--tls-self-signed`).
    pub fn tls_enabled(&self) -> bool {
        self.tls_self_signed || self.tls_cert.is_some() || self.tls_key.is_some()
    }

    /// Returns whether any test-only WebSocket route is enabled.
    pub fn websocket_enabled(&self) -> bool {
        self.websocket_mode != WebSocketMode::Disabled || self.websocket_agentic
    }

    pub fn usage_fields_enabled(&self) -> bool {
        self.usage_cache_write_tokens != 0
            || self.usage_cache_miss_tokens != 0
            || self.usage_cache_read_tokens != 0
            || self.usage_prompt_audio_tokens != 0
            || self.usage_completion_audio_tokens != 0
            || self.usage_prompt_audio_seconds != 0.0
            || self.usage_accepted_prediction_tokens != 0
            || self.usage_rejected_prediction_tokens != 0
            || self.usage_tool_use_prompt_tokens != 0
    }
}

impl Default for MockServerConfig {
    fn default() -> Self {
        Self::parse_from::<_, &str>([])
    }
}

impl MockServerConfig {
    /// Apply `--fast` and `--verbose` configuration overrides.
    pub fn apply_flags(mut self) -> Self {
        if self.verbose {
            self.log_level = LogLevel::Debug;
        }
        if self.fast {
            self.ttft = 0.0;
            self.itl = 0.0;
            self.ttft_per_isl_token_ms = 0.0;
            self.ttft_concurrency_quad_ms = 0.0;
            self.itl_per_osl_token_ms = 0.0;
            self.itl_concurrency_lin_ms = 0.0;
            self.ttft_jitter_cv = 0.0;
            self.itl_jitter_cv = 0.0;
            // `--fast` must bypass scheduler and cache latency as well.
            self.scheduler_enabled = false;
            self.disable_prefix_cache = true;
            self.prefix_cache_hit_rate = 0.0;
            self.embedding_base_latency = 0.0;
            self.embedding_per_input_latency = 0.0;
            self.ranking_base_latency = 0.0;
            self.ranking_per_passage_latency = 0.0;
            self.image_retrieval_base_latency = 0.0;
            self.image_retrieval_per_image_latency = 0.0;
            self.websocket_first_content_delay_ms = 0.0;
            self.websocket_content_interval_ms = 0.0;
            self.trailing_usage_delay_ms = 0.0;
        }
        self
    }

    /// Applies derived flags and validates the resolved server configuration.
    pub fn resolve(mut self) -> anyhow::Result<Self> {
        self = self.apply_flags();
        anyhow::ensure!(
            self.tokenizer_revision == "main",
            "--tokenizer-revision is not supported: the native recorder cannot establish a non-main tokenizer pin"
        );
        anyhow::ensure!(
            !self.tokenizer_trust_remote_code,
            "--tokenizer-trust-remote-code is not supported: the native tokenizer loader never executes remote code"
        );
        if self.api_key.is_some() {
            anyhow::ensure!(
                !self.uring && !self.ludicrous_speed,
                "--api-key is not supported with --uring or --ludicrous-speed"
            );
            anyhow::ensure!(
                axum::http::HeaderName::from_bytes(self.auth_header_name.as_bytes()).is_ok(),
                "--auth-header-name must be a valid HTTP header name"
            );
        }
        anyhow::ensure!(
            !(self.reuse_port && self.ludicrous_speed),
            "--reuse-port is not supported with --ludicrous-speed, whose listener never sets SO_REUSEPORT"
        );
        anyhow::ensure!(
            self.spec_decode_num_spec_tokens != Some(0),
            "spec-decode-num-spec-tokens must be at least one or null"
        );
        anyhow::ensure!(
            self.spec_decode_acceptance_rate.is_finite()
                && (0.0..=1.0).contains(&self.spec_decode_acceptance_rate),
            "spec-decode-acceptance-rate must be finite and between zero and one"
        );
        self.content_fetch_duration()?;
        self.validate_websocket()?;
        self.validate_cache_reporting()?;
        self.validate_chat_tool_script()?;
        self = self.apply_recording_law()?;
        self.validate_deterministic_faults()?;
        Ok(self)
    }

    /// Validated timeout shared by configuration resolution and direct request handlers.
    pub(crate) fn content_fetch_duration(&self) -> anyhow::Result<std::time::Duration> {
        let seconds = self.content_fetch_timeout;
        let duration = anyhow::Context::with_context(
            std::time::Duration::try_from_secs_f64(seconds),
            || {
                format!(
                    "--content-fetch-timeout / MOCK_SERVER_CONTENT_FETCH_TIMEOUT must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got {seconds:?})"
                )
            },
        )?;
        anyhow::ensure!(
            duration.as_nanos() <= i64::MAX as u128,
            "--content-fetch-timeout / MOCK_SERVER_CONTENT_FETCH_TIMEOUT must be finite and within the supported duration range [0, 9223372036.854775807] seconds (got {seconds:?})"
        );
        Ok(duration)
    }

    /// Whether HTTP deterministic fault middleware is needed.
    pub fn has_deterministic_faults(&self) -> bool {
        self.fail_request.is_some() || self.fail_when_input_contains.is_some()
    }

    fn validate_deterministic_faults(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.record_request_bodies || self.record_requests.is_some(),
            "--record-request-bodies requires --record-requests"
        );
        anyhow::ensure!(
            !self.record_request_headers || self.record_request_bodies,
            "--record-request-headers requires --record-request-bodies"
        );
        anyhow::ensure!(
            self.fail_request != Some(0),
            "--fail-request must be positive"
        );
        anyhow::ensure!(
            self.fail_status
                .is_none_or(|status| (400..600).contains(&status)),
            "--fail-status must be 400 through 599"
        );
        anyhow::ensure!(
            self.fail_when_input_contains
                .as_ref()
                .is_none_or(|text| !text.is_empty()),
            "--fail-when-input-contains must not be empty"
        );
        if let Some(endpoint) = &self.fail_endpoint {
            anyhow::ensure!(
                crate::request::capture::is_json_inference_route(endpoint),
                "--fail-endpoint must name a supported JSON inference route"
            );
        }
        anyhow::ensure!(
            self.has_deterministic_faults()
                || (self.fail_endpoint.is_none()
                    && self.fail_body.is_none()
                    && self.fail_status.is_none()),
            "--fail-endpoint/--fail-body/--fail-status require a deterministic failure trigger"
        );
        if self.has_deterministic_faults() {
            anyhow::ensure!(
                !self.blocking && !self.uring && !self.ludicrous_speed && self.processes == 1,
                "deterministic failures require the Axum HTTP engine and --processes=1"
            );
        }
        Ok(())
    }

    /// `--record-requests` requires a real tokenizer for counting ISL and
    /// forces `--workers=1` (the recorder keeps per-request stats in-process,
    /// so a single worker is the supported producer), matching the oracle's
    /// flag law.
    fn apply_recording_law(mut self) -> anyhow::Result<Self> {
        if self.record_requests.is_some() {
            if self.no_tokenizer {
                anyhow::bail!(
                    "--record-requests requires a tokenizer for counting ISL; \
                     remove --no-tokenizer or omit --record-requests"
                );
            }
            // The alternative engines dispatch before `serve()` opens the
            // recorder, so the flag would be silently ignored (no JSONL, no
            // summary). These engines are native-only — the oracle has no
            // such modes — so the honest behavior is a loud refusal (the
            // crate's fail-closed rule for unsupported combinations).
            if self.blocking || self.uring || self.ludicrous_speed {
                anyhow::bail!(
                    "--record-requests is not supported with --blocking, --uring, or \
                     --ludicrous-speed: those engines dispatch before the recorder \
                     opens and the flag would be silently ignored"
                );
            }
            if self.workers != 1 {
                tracing::warn!(
                    was = self.workers,
                    "--record-requests forces --workers=1: the recorder keeps \
                     per-request stats in-process, so a single worker is the \
                     supported producer"
                );
                self.workers = 1;
            }
            if self.processes != 1 {
                tracing::warn!(
                    was = self.processes,
                    "--record-requests forces --processes=1: the recorder keeps \
                     per-request stats in-process, so a single process is the \
                     supported producer"
                );
                self.processes = 1;
            }
        }
        Ok(self)
    }

    fn validate_chat_tool_script(&self) -> anyhow::Result<()> {
        // Clap's `conflicts_with*` covers the CLI and env; this check also
        // covers configs that bypass clap: the balancer's JSON child config
        // (`load_config`) and directly constructed `MockServerConfig`s.
        if [
            self.chat_echo_script,
            self.chat_tool_script,
            self.chat_delegate_script,
            self.chat_bash_script,
            self.chat_parallel_echo_script,
        ]
        .into_iter()
        .filter(|enabled| *enabled)
        .count()
            > 1
        {
            anyhow::bail!("Chat echo, delegate, bash and shell scripts are mutually exclusive");
        }
        if self.chat_parallel_echo_script
            && (self.fast || self.blocking || self.uring || self.ludicrous_speed)
        {
            anyhow::bail!(
                "--chat-parallel-echo-script requires timed Axum streaming; fast/blocking/uring/ludicrous modes are unsupported"
            );
        }
        if self.emit_empty_chat_content
            && (self.fast || self.blocking || self.uring || self.ludicrous_speed)
        {
            anyhow::bail!(
                "--emit-empty-chat-content requires timed Axum streaming; fast/blocking/uring/ludicrous modes are unsupported"
            );
        }
        if self.chat_bash_script
            && self.chat_bash_script_commands.iter().any(|command| {
                command.is_empty() || command.len() > MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES
            })
        {
            anyhow::bail!(
                "--chat-bash-script-command must contain 1..={MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES} bytes"
            );
        }
        // The scripted call's `duration` reaches the preset's schema, which
        // declares `minimum: 0`; a negative or non-finite value would be
        // refused at dispatch and turn every scripted call into a format
        // error, so it fails here instead.
        if self.chat_bash_script
            && (!self.chat_bash_script_duration.is_finite() || self.chat_bash_script_duration < 0.0)
        {
            anyhow::bail!("--chat-bash-script-duration must be a finite value >= 0");
        }
        if self.chat_tool_script
            && (self.chat_tool_script_command.is_empty()
                || self.chat_tool_script_command.len() > MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES)
        {
            anyhow::bail!(
                "--chat-tool-script-command must contain 1..={MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES} bytes"
            );
        }
        Ok(())
    }

    /// `--cache-reporting off` omits `usage.prompt_tokens_details`, the object
    /// `--usage-prompt-audio-tokens` populates; the combination has no honest
    /// wire shape, so reject it instead of silently picking a winner.
    fn validate_cache_reporting(&self) -> anyhow::Result<()> {
        if self.cache_reporting == CacheReporting::Off && self.usage_prompt_audio_tokens != 0 {
            anyhow::bail!(
                "--cache-reporting off conflicts with --usage-prompt-audio-tokens: \
                 off omits usage.prompt_tokens_details, which the audio-tokens field populates"
            );
        }
        Ok(())
    }

    fn validate_websocket(&self) -> anyhow::Result<()> {
        for (flag, value) in [
            (
                "--websocket-first-content-delay-ms",
                self.websocket_first_content_delay_ms,
            ),
            (
                "--websocket-content-interval-ms",
                self.websocket_content_interval_ms,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                anyhow::bail!("{flag} must be finite and nonnegative");
            }
        }
        if self.websocket_content_events == 0
            && self.websocket_scenario != WebSocketScenario::DoneOnly
        {
            anyhow::bail!(
                "--websocket-content-events must be positive unless --websocket-scenario done_only"
            );
        }
        if self.websocket_content_events > MAX_WEBSOCKET_CONTENT_EVENTS {
            anyhow::bail!(
                "--websocket-content-events must not exceed {MAX_WEBSOCKET_CONTENT_EVENTS}"
            );
        }
        if self.websocket_max_message_bytes == 0 {
            anyhow::bail!("--websocket-max-message-bytes must be positive");
        }
        if self.websocket_fragment_bytes != 0 && self.websocket_fragment_bytes < 4 {
            anyhow::bail!("--websocket-fragment-bytes must be 0 or at least 4");
        }
        if self.websocket_fragment_bytes > self.websocket_max_message_bytes {
            anyhow::bail!(
                "--websocket-fragment-bytes must not exceed --websocket-max-message-bytes"
            );
        }
        match self.websocket_scenario {
            WebSocketScenario::StaleReuse | WebSocketScenario::RejectContinuation
                if self.websocket_mode != WebSocketMode::TurnSerialized =>
            {
                anyhow::bail!(
                    "--websocket-scenario requires --websocket-mode turn_serialized for {}",
                    self.websocket_scenario_name()
                );
            }
            WebSocketScenario::InterleavedRealtime
                if self.websocket_mode != WebSocketMode::Realtime =>
            {
                anyhow::bail!(
                    "--websocket-scenario interleaved_realtime requires --websocket-mode realtime"
                );
            }
            _ => {}
        }
        // Agentic scenario does not depend on WebSocketMode; it only requires
        // --websocket-agentic. Validate that here rather than conflating the axes.
        if self.websocket_agentic_scenario != WebSocketAgenticScenario::Text
            && !self.websocket_agentic
        {
            anyhow::bail!("--websocket-agentic-scenario requires --websocket-agentic");
        }
        if !self.websocket_enabled() {
            return Ok(());
        }
        // The checks below apply only when --websocket-mode is enabled (they
        // guard the /mock/websocket/* routes). The agentic route is independent
        // and does not require a capture store or single-process guarantee.
        if self.websocket_mode != WebSocketMode::Disabled {
            if self.websocket_capture_capacity == 0 {
                anyhow::bail!(
                    "--websocket-capture-capacity must be positive when --websocket-mode is enabled"
                );
            }
            if self.ludicrous_speed {
                anyhow::bail!("--websocket-mode cannot be used with --ludicrous-speed");
            }
            if self.blocking {
                anyhow::bail!("--websocket-mode cannot be used with --blocking");
            }
            if self.uring {
                anyhow::bail!("--websocket-mode cannot be used with --uring");
            }
            if self.processes != 1 {
                anyhow::bail!("--websocket-mode requires --processes 1");
            }
        }
        Ok(())
    }

    fn websocket_scenario_name(&self) -> &'static str {
        match self.websocket_scenario {
            WebSocketScenario::Normal => "normal",
            WebSocketScenario::DoneOnly => "done_only",
            WebSocketScenario::CloseBeforeTerminal => "close_before_terminal",
            WebSocketScenario::DirtyCloseAfterTerminal => "dirty_close_after_terminal",
            WebSocketScenario::StaleReuse => "stale_reuse",
            WebSocketScenario::RejectContinuation => "reject_continuation",
            WebSocketScenario::InterleavedRealtime => "interleaved_realtime",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_port_is_opt_in_and_refused_by_ludicrous_speed() {
        assert!(!MockServerConfig::default().reuse_port);
        let config = MockServerConfig::try_parse_from(["mock", "--reuse-port"]).unwrap();
        assert!(config.reuse_port);
        assert!(config.clone().resolve().is_ok());
        let mut ludicrous = config;
        ludicrous.ludicrous_speed = true;
        let err = ludicrous.resolve().unwrap_err().to_string();
        assert!(err.contains("--reuse-port"), "{err}");
    }

    #[test]
    fn version_string_reports_the_baked_in_git_revision() {
        let sha = env!("AIPERF_GIT_SHA");
        let expected = if sha.is_empty() {
            env!("CARGO_PKG_VERSION").to_owned()
        } else if env!("AIPERF_GIT_DIRTY") == "1" {
            format!("{} ({sha}-dirty)", env!("CARGO_PKG_VERSION"))
        } else {
            format!("{} ({sha})", env!("CARGO_PKG_VERSION"))
        };
        assert_eq!(VERSION_STRING, expected);
        // The clap command must actually surface the string via --version.
        let err = MockServerConfig::try_parse_from(["mock", "--version"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert!(err.to_string().contains(&expected));
    }

    #[test]
    fn spec_decode_flags_defaults_constraints_and_no_obsolete_alias() {
        let defaults = MockServerConfig::default();
        assert!(!defaults.spec_decode_enabled);
        assert_eq!(defaults.spec_decode_flavor, SpecDecodeFlavor::Vllm);
        assert_eq!(defaults.spec_decode_num_spec_tokens, Some(3));
        assert_eq!(defaults.spec_decode_acceptance_rate, 0.5);
        let config = MockServerConfig::try_parse_from([
            "mock",
            "--spec-decode-enabled",
            "--spec-decode-flavor",
            "trtllm",
            "--spec-decode-num-spec-tokens",
            "2",
            "--spec-decode-acceptance-rate",
            "1",
        ])
        .unwrap();
        assert!(config.spec_decode_enabled);
        assert_eq!(config.spec_decode_flavor, SpecDecodeFlavor::Trtllm);
        let sglang = MockServerConfig::try_parse_from([
            "mock",
            "--spec-decode-enabled",
            "--spec-decode-flavor",
            "sglang",
        ])
        .unwrap();
        assert_eq!(sglang.spec_decode_flavor, SpecDecodeFlavor::Sglang);
        for args in [
            vec!["mock", "--spec-decode-acceptance"],
            vec!["mock", "--spec-decode-num-spec-tokens", "0"],
            vec!["mock", "--spec-decode-acceptance-rate", "NaN"],
            vec!["mock", "--spec-decode-acceptance-rate", "1.1"],
        ] {
            assert!(MockServerConfig::try_parse_from(args).is_err());
        }
        let nullable = MockServerConfig {
            spec_decode_num_spec_tokens: None,
            ..Default::default()
        };
        assert!(nullable.resolve().is_ok());
    }

    #[test]
    fn inference_auth_flags_and_fail_closed_engine_limits() {
        let config = MockServerConfig::try_parse_from([
            "mock",
            "--api-key",
            "example",
            "--auth-header-name",
            "X-Test-Key",
        ])
        .unwrap();
        assert_eq!(config.api_key.as_deref(), Some("example"));
        assert_eq!(config.auth_header_name, "X-Test-Key");
        assert!(config.clone().resolve().is_ok());
        for mode in ["uring", "ludicrous", "invalid-header"] {
            let mut invalid = config.clone();
            match mode {
                "uring" => invalid.uring = true,
                "ludicrous" => invalid.ludicrous_speed = true,
                _ => invalid.auth_header_name = "invalid header".into(),
            }
            assert!(invalid.resolve().is_err(), "{mode}");
        }
        let defaults = MockServerConfig::default();
        assert!(defaults.api_key.is_none());
        assert_eq!(defaults.auth_header_name, "Authorization");
    }

    #[test]
    #[expect(
        clippy::unreachable,
        reason = "panic-lint ratchet: exhaustive mode table in a test"
    )]
    fn parallel_echo_fixture_is_opt_in_and_rejects_unsupported_modes() {
        assert!(!MockServerConfig::default().chat_parallel_echo_script);
        let fixture = MockServerConfig {
            chat_parallel_echo_script: true,
            ..MockServerConfig::default()
        };
        assert!(fixture.clone().resolve().is_ok());
        for mode in ["fast", "blocking", "uring", "ludicrous", "other_script"] {
            let mut config = fixture.clone();
            match mode {
                "fast" => config.fast = true,
                "blocking" => config.blocking = true,
                "uring" => config.uring = true,
                "ludicrous" => config.ludicrous_speed = true,
                "other_script" => config.chat_echo_script = true,
                _ => unreachable!(),
            }
            assert!(config.resolve().is_err(), "unsupported {mode}");
        }
    }

    #[test]
    #[expect(
        clippy::unreachable,
        reason = "panic-lint ratchet: exhaustive mode table in a test"
    )]
    fn emit_empty_chat_content_is_opt_in_and_rejects_unsupported_modes() {
        assert!(!MockServerConfig::default().emit_empty_chat_content);
        let fixture = MockServerConfig {
            emit_empty_chat_content: true,
            ..MockServerConfig::default()
        };
        assert!(fixture.clone().resolve().is_ok());
        for mode in ["fast", "blocking", "uring", "ludicrous"] {
            let mut config = fixture.clone();
            match mode {
                "fast" => config.fast = true,
                "blocking" => config.blocking = true,
                "uring" => config.uring = true,
                "ludicrous" => config.ludicrous_speed = true,
                _ => unreachable!(),
            }
            assert!(config.resolve().is_err(), "unsupported {mode}");
        }
    }

    #[test]
    fn recorder_tokenizer_revision_and_remote_code_fail_closed() {
        assert!(MockServerConfig::default().resolve().is_ok());
        let revision = MockServerConfig {
            tokenizer_revision: "deadbeef".into(),
            ..MockServerConfig::default()
        };
        assert!(
            revision
                .resolve()
                .expect_err("a revision must not be accepted inertly")
                .to_string()
                .contains("--tokenizer-revision")
        );
        let trust = MockServerConfig {
            tokenizer_trust_remote_code: true,
            ..MockServerConfig::default()
        };
        assert!(
            trust
                .resolve()
                .expect_err("remote-code trust must not be accepted inertly")
                .to_string()
                .contains("--tokenizer-trust-remote-code")
        );
    }

    fn websocket_config(mode: WebSocketMode) -> MockServerConfig {
        MockServerConfig {
            websocket_mode: mode,
            ..MockServerConfig::default()
        }
    }

    #[test]
    fn websocket_defaults_are_disabled_and_bounded() {
        let cfg = MockServerConfig::default();
        assert_eq!(cfg.websocket_mode, WebSocketMode::Disabled);
        assert_eq!(cfg.websocket_scenario, WebSocketScenario::Normal);
        assert_eq!(cfg.websocket_content_events, 1);
        assert_eq!(cfg.websocket_first_content_delay_ms, 20.0);
        assert_eq!(cfg.websocket_content_interval_ms, 5.0);
        assert_eq!(cfg.websocket_fragment_bytes, 0);
        assert_eq!(cfg.websocket_control_before_content, WebSocketControl::None);
        assert_eq!(cfg.websocket_capture_capacity, 1_024);
        assert_eq!(cfg.websocket_max_message_bytes, 8_388_608);
        assert!(!cfg.websocket_enabled());
    }

    #[test]
    fn websocket_cli_uses_snake_case_enum_values() {
        let cfg = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--websocket-mode",
            "turn_serialized",
            "--websocket-scenario",
            "done_only",
            "--websocket-control-before-content",
            "ping",
        ])
        .unwrap();
        assert_eq!(cfg.websocket_mode, WebSocketMode::TurnSerialized);
        assert_eq!(cfg.websocket_scenario, WebSocketScenario::DoneOnly);
        assert_eq!(cfg.websocket_control_before_content, WebSocketControl::Ping);
    }

    #[test]
    fn websocket_cli_rejects_kebab_case_enum_values() {
        let result = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--websocket-mode",
            "turn-serialized",
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn cache_reporting_defaults_to_simulated() {
        // The default matches the oracle's `create_usage`: a fabricated,
        // deterministic 30-60% `cached_tokens`.
        assert_eq!(
            MockServerConfig::default().cache_reporting,
            CacheReporting::Simulated
        );
    }

    #[test]
    fn cache_reporting_cli_parses_all_modes() {
        for (value, expected) in [
            ("simulated", CacheReporting::Simulated),
            ("always", CacheReporting::Always),
            ("zero", CacheReporting::Zero),
            ("off", CacheReporting::Off),
        ] {
            let cfg = MockServerConfig::try_parse_from([
                "aiperf-mock-server",
                "--cache-reporting",
                value,
            ])
            .unwrap();
            assert_eq!(cfg.cache_reporting, expected);
        }
        assert!(
            MockServerConfig::try_parse_from([
                "aiperf-mock-server",
                "--cache-reporting",
                "sometimes",
            ])
            .is_err()
        );
    }

    #[test]
    fn cache_reporting_off_rejects_prompt_audio_tokens() {
        let mut cfg = MockServerConfig {
            cache_reporting: CacheReporting::Off,
            usage_prompt_audio_tokens: 44,
            ..MockServerConfig::default()
        };
        assert!(cfg.clone().resolve().is_err());

        // `zero` keeps the object, so the audio field still has somewhere to live.
        cfg.cache_reporting = CacheReporting::Zero;
        assert!(cfg.resolve().is_ok());
    }

    #[test]
    fn websocket_rejects_non_upgrade_engines_and_process_fanout() {
        let mutations: [fn(&mut MockServerConfig); 5] = [
            |config| config.ludicrous_speed = true,
            |config| config.blocking = true,
            |config| config.uring = true,
            |config| config.processes = 0,
            |config| config.processes = 2,
        ];

        for mutate in mutations {
            let mut cfg = websocket_config(WebSocketMode::TurnSerialized);
            mutate(&mut cfg);
            assert!(cfg.resolve().is_err());
        }
    }

    #[test]
    fn websocket_rejects_invalid_timing_and_message_bounds() {
        let mutations: [fn(&mut MockServerConfig); 8] = [
            |config| config.websocket_first_content_delay_ms = f64::NAN,
            |config| config.websocket_first_content_delay_ms = -0.1,
            |config| config.websocket_content_interval_ms = f64::INFINITY,
            |config| config.websocket_content_interval_ms = -0.1,
            |config| config.websocket_capture_capacity = 0,
            |config| config.websocket_max_message_bytes = 0,
            |config| config.websocket_fragment_bytes = 3,
            |config| config.websocket_fragment_bytes = 9,
        ];

        for (index, mutate) in mutations.into_iter().enumerate() {
            let mut cfg = websocket_config(WebSocketMode::TurnSerialized);
            if index == 7 {
                cfg.websocket_max_message_bytes = 8;
            }
            mutate(&mut cfg);
            assert!(cfg.resolve().is_err());
        }
    }

    #[test]
    fn websocket_only_allows_zero_content_events_for_done_only() {
        let mut cfg = websocket_config(WebSocketMode::TurnSerialized);
        cfg.websocket_content_events = 0;
        assert!(cfg.clone().resolve().is_err());

        cfg.websocket_scenario = WebSocketScenario::DoneOnly;
        assert_eq!(cfg.resolve().unwrap().websocket_content_events, 0);
    }

    #[test]
    fn websocket_rejects_unbounded_content_action_configuration() {
        let mut cfg = websocket_config(WebSocketMode::TurnSerialized);
        cfg.websocket_content_events = MAX_WEBSOCKET_CONTENT_EVENTS + 1;
        assert!(cfg.resolve().is_err());
    }

    #[test]
    fn websocket_route_specific_scenarios_require_one_compatible_route() {
        for (mode, scenario) in [
            (WebSocketMode::Disabled, WebSocketScenario::StaleReuse),
            (
                WebSocketMode::Disabled,
                WebSocketScenario::RejectContinuation,
            ),
            (
                WebSocketMode::Disabled,
                WebSocketScenario::InterleavedRealtime,
            ),
            (WebSocketMode::Both, WebSocketScenario::StaleReuse),
            (WebSocketMode::Both, WebSocketScenario::RejectContinuation),
            (WebSocketMode::Both, WebSocketScenario::InterleavedRealtime),
            (
                WebSocketMode::TurnSerialized,
                WebSocketScenario::InterleavedRealtime,
            ),
            (WebSocketMode::Realtime, WebSocketScenario::StaleReuse),
            (
                WebSocketMode::Realtime,
                WebSocketScenario::RejectContinuation,
            ),
        ] {
            let mut cfg = websocket_config(mode);
            cfg.websocket_scenario = scenario;
            assert!(cfg.resolve().is_err());
        }

        for (mode, scenario) in [
            (WebSocketMode::TurnSerialized, WebSocketScenario::StaleReuse),
            (
                WebSocketMode::TurnSerialized,
                WebSocketScenario::RejectContinuation,
            ),
            (
                WebSocketMode::Realtime,
                WebSocketScenario::InterleavedRealtime,
            ),
        ] {
            let mut cfg = websocket_config(mode);
            cfg.websocket_scenario = scenario;
            assert!(cfg.resolve().is_ok());
        }
    }

    #[test]
    fn websocket_resolve_applies_fast_and_serializes_child_configuration() {
        let cfg = MockServerConfig {
            fast: true,
            websocket_mode: WebSocketMode::Both,
            ..MockServerConfig::default()
        }
        .resolve()
        .unwrap();
        assert_eq!(cfg.websocket_first_content_delay_ms, 0.0);
        assert_eq!(cfg.websocket_content_interval_ms, 0.0);

        let child_cfg: MockServerConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(
            child_cfg.resolve().unwrap().websocket_mode,
            WebSocketMode::Both
        );
    }

    #[test]
    fn fast_zeros_all_latencies() {
        let cfg = MockServerConfig {
            fast: true,
            ..MockServerConfig::default()
        }
        .apply_flags();
        assert_eq!(cfg.ttft, 0.0);
        assert_eq!(cfg.itl, 0.0);
        assert_eq!(cfg.ttft_per_isl_token_ms, 0.0);
        assert_eq!(cfg.embedding_base_latency, 0.0);
        assert_eq!(cfg.embedding_per_input_latency, 0.0);
        assert_eq!(cfg.ranking_base_latency, 0.0);
        assert_eq!(cfg.ranking_per_passage_latency, 0.0);
        assert_eq!(cfg.image_retrieval_base_latency, 0.0);
        assert_eq!(cfg.image_retrieval_per_image_latency, 0.0);
    }

    #[test]
    fn verbose_sets_debug_log_level() {
        let cfg = MockServerConfig {
            verbose: true,
            ..MockServerConfig::default()
        }
        .apply_flags();
        assert_eq!(cfg.log_level, LogLevel::Debug);
    }

    #[test]
    fn unknown_log_level_is_refused_at_parse_time() {
        let err = MockServerConfig::try_parse_from(["aiperf-mock-server", "--log-level", "bogus"])
            .expect_err("an unknown --log-level must be refused");
        let message = err.to_string();
        assert!(message.contains("bogus"), "{message}");
        // The accepted set is listed so the failure is self-explanatory.
        for accepted in ["trace", "debug", "info", "warning", "error", "critical"] {
            assert!(message.contains(accepted), "{message}");
        }
    }

    #[test]
    fn log_level_is_case_insensitive_and_accepts_warn_alias() {
        let cfg = MockServerConfig::try_parse_from(["aiperf-mock-server", "--log-level", "DEBUG"])
            .expect("uppercase level");
        assert_eq!(cfg.log_level, LogLevel::Debug);
        let cfg = MockServerConfig::try_parse_from(["aiperf-mock-server", "--log-level", "warn"])
            .expect("warn alias");
        assert_eq!(cfg.log_level, LogLevel::Warning);
    }

    #[test]
    fn access_logs_defaults_off_and_parses_on() {
        assert!(!MockServerConfig::default().access_logs);
        let cfg = MockServerConfig::try_parse_from(["aiperf-mock-server", "--access-logs"])
            .expect("--access-logs");
        assert!(cfg.access_logs);
    }

    #[test]
    fn default_values_are_stable() {
        let cfg = MockServerConfig::default();
        assert_eq!(cfg.port, 8000);
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.grpc_port, None);
        assert_eq!(cfg.uds, None);
        assert_eq!(cfg.tls_cert, None);
        assert_eq!(cfg.tls_key, None);
        assert!(!cfg.tls_self_signed);
        assert!(!cfg.tls_enabled());
        assert_eq!(cfg.processes, 1);
        assert_eq!(cfg.workers, 0);
        assert_eq!(cfg.ttft, 20.0);
        assert_eq!(cfg.itl, 5.0);
        assert_eq!(cfg.ttft_per_isl_token_ms, 0.0);
        assert_eq!(cfg.ttft_concurrency_quad_ms, 0.0);
        assert_eq!(cfg.itl_per_osl_token_ms, 0.0);
        assert_eq!(cfg.itl_concurrency_lin_ms, 0.0);
        assert!(!cfg.scheduler_enabled);
        assert_eq!(cfg.scheduler_step_ms, 5.0);
        assert_eq!(cfg.scheduler_max_batch_size, 256);
        assert_eq!(cfg.scheduler_max_prefill_chunks_per_step, 8);
        assert_eq!(cfg.scheduler_prefill_chunk_tokens, 512);
        assert_eq!(cfg.scheduler_prefill_throughput_exponent, 0.0);
        assert_eq!(cfg.scheduler_prefill_throughput_ref, 0);
        assert_eq!(cfg.scheduler_goodput_collapse_threshold, 1.5);
        assert!(!cfg.disable_prefix_cache);
        assert_eq!(cfg.prefix_cache_block_tokens, 1);
        assert_eq!(cfg.prefix_cache_hit_rate, 0.0);
        assert!(!cfg.prefix_cache_latency_aware);
        assert_eq!(cfg.embedding_base_latency, 10.0);
        assert_eq!(cfg.dcgm_gpu_name, "h200");
        assert_eq!(cfg.dcgm_num_gpus, 2);
        assert!(cfg.dcgm_auto_load);
        assert!(!cfg.fast);
        assert_eq!(cfg.error_rate, 0.0);
        assert_eq!(cfg.error_status_codes, vec![500u16]);
        assert_eq!(cfg.error_retry_after, 1);
        assert_eq!(cfg.error_budget, None);
        assert_eq!(cfg.error_midstream_rate, 0.0);
        assert_eq!(cfg.error_midstream_structured_rate, 0.0);
        assert_eq!(cfg.delayed_first_prefill_observation_ms, 0);
    }

    #[test]
    fn content_fetch_timeout_range_is_validated() {
        for value in [1e300, 1e10, -1.0, f64::NAN, f64::INFINITY] {
            let config = MockServerConfig {
                content_fetch_timeout: value,
                ..MockServerConfig::default()
            };
            let message = format!("{:#}", config.resolve().expect_err("invalid timeout"));
            assert!(message.contains("content-fetch-timeout"), "{message}");
            assert!(
                message.contains("MOCK_SERVER_CONTENT_FETCH_TIMEOUT"),
                "{message}"
            );
            assert!(
                message.contains("duration range [0, 9223372036.854775807]"),
                "{message}"
            );
            assert!(
                message.contains("9223372036.854775807"),
                "{value}: the refusal must state the bound: {message}"
            );
            assert!(
                message.contains(&format!("{value:?}")),
                "{value}: the refusal must show the offending value: {message}"
            );
        }
        for value in [0.0, 1.25, 30.0, 9_223_372_036.0] {
            let config = MockServerConfig {
                content_fetch_timeout: value,
                ..MockServerConfig::default()
            };
            assert_eq!(
                config
                    .resolve()
                    .expect("valid timeout")
                    .content_fetch_duration()
                    .expect("duration"),
                std::time::Duration::try_from_secs_f64(value).expect("valid duration")
            );
        }
    }

    #[test]
    fn parses_error_budget() {
        let cfg = MockServerConfig::parse_from(["aiperf-mock-server", "--error-budget", "7"]);
        assert_eq!(cfg.error_budget, Some(7));
    }

    #[test]
    fn uds_flag_parses() {
        let cfg = MockServerConfig::parse_from(["aiperf-mock-server", "--uds", "/tmp/mock.sock"]);
        assert_eq!(cfg.uds.as_deref(), Some("/tmp/mock.sock"));
    }

    #[test]
    fn tool_call_defaults_are_disabled() {
        let cfg = MockServerConfig::default();
        assert!(!cfg.chat_tool_script);
        assert_eq!(
            cfg.chat_tool_script_command,
            "printf accepted > /work/command-result.txt"
        );
        assert_eq!(cfg.tool_call_rate, 0.0);
        assert_eq!(cfg.tool_call_name, "get_weather");
        assert_eq!(cfg.tool_call_arguments, r#"{"location":"NYC"}"#);
    }

    #[test]
    fn chat_bash_script_commands_roundtrip_in_order() {
        let cfg = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--chat-bash-script",
            "--chat-bash-script-command",
            "printf one > a.txt",
            "--chat-bash-script-command",
            "git add a.txt",
        ])
        .unwrap()
        .resolve()
        .unwrap();
        assert!(cfg.chat_bash_script);
        let child: MockServerConfig =
            serde_json::from_value(serde_json::to_value(cfg).unwrap()).unwrap();
        assert_eq!(
            child.chat_bash_script_commands,
            ["printf one > a.txt", "git add a.txt"]
        );
        assert!(
            MockServerConfig::try_parse_from([
                "aiperf-mock-server",
                "--chat-bash-script",
                "--chat-echo-script"
            ])
            .is_err()
        );
    }

    #[test]
    fn chat_tool_script_flag_roundtrips_to_child_config() {
        let cfg = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--chat-tool-script",
            "--chat-tool-script-command",
            "printf proof > /work/custom.txt",
        ])
        .unwrap();
        assert!(cfg.chat_tool_script);
        assert_eq!(
            cfg.chat_tool_script_command,
            "printf proof > /work/custom.txt"
        );
        let child: MockServerConfig =
            serde_json::from_value(serde_json::to_value(cfg).unwrap()).unwrap();
        assert!(child.chat_tool_script);
        assert_eq!(
            child.chat_tool_script_command,
            "printf proof > /work/custom.txt"
        );
    }

    #[test]
    fn chat_tool_script_command_is_bounded() {
        for command in [
            String::new(),
            "x".repeat(MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES + 1),
        ] {
            let cfg = MockServerConfig {
                chat_tool_script: true,
                chat_tool_script_command: command,
                ..Default::default()
            };
            assert!(cfg.resolve().is_err());
        }
        let cfg = MockServerConfig {
            chat_tool_script: true,
            chat_tool_script_command: "x".repeat(MAX_CHAT_TOOL_SCRIPT_COMMAND_BYTES),
            ..Default::default()
        };
        assert!(cfg.resolve().is_ok());
    }

    #[test]
    fn websocket_agentic_defaults_are_disabled_and_text() {
        let cfg = MockServerConfig::default();
        assert!(!cfg.websocket_agentic);
        assert_eq!(
            cfg.websocket_agentic_scenario,
            WebSocketAgenticScenario::Text
        );
        assert_eq!(cfg.websocket_metadata_echo, None);
    }

    #[test]
    fn websocket_agentic_cli_parses_snake_case() {
        let cfg = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--websocket-agentic",
            "--websocket-agentic-scenario",
            "reasoning_message",
            "--websocket-metadata-echo",
            "created_only",
        ])
        .unwrap();
        assert!(cfg.websocket_agentic);
        assert_eq!(
            cfg.websocket_agentic_scenario,
            WebSocketAgenticScenario::ReasoningMessage
        );
        assert_eq!(
            cfg.websocket_metadata_echo,
            Some(WebSocketMetadataEcho::CreatedOnly)
        );
    }

    #[test]
    fn websocket_agentic_cli_rejects_kebab_case() {
        let result = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--websocket-agentic-scenario",
            "reasoning-message",
        ]);
        assert!(result.is_err());
    }

    #[test]
    fn websocket_agentic_is_orthogonal_to_mode() {
        // Agentic route enabled independently of websocket-mode.
        let cfg = MockServerConfig::try_parse_from([
            "aiperf-mock-server",
            "--websocket-agentic",
            "--websocket-mode",
            "disabled",
        ])
        .unwrap();
        assert!(cfg.websocket_agentic);
        assert_eq!(cfg.websocket_mode, WebSocketMode::Disabled);
        assert!(cfg.websocket_enabled());
    }

    #[test]
    fn websocket_agentic_scenario_fails_without_agentic_flag() {
        let cfg = MockServerConfig {
            websocket_agentic_scenario: WebSocketAgenticScenario::FunctionCall,
            ..Default::default()
        };
        assert!(cfg.resolve().is_err());
    }

    #[test]
    fn websocket_enabled_when_agentic_only() {
        let cfg = MockServerConfig::default().apply_flags();
        assert!(!cfg.websocket_enabled());

        let cfg = MockServerConfig {
            websocket_agentic: true,
            ..Default::default()
        };
        assert!(cfg.apply_flags().websocket_enabled());
    }

    /// Agentic route requires timing fields to be valid; `--fast` zeroes them.
    #[test]
    fn websocket_agentic_fast_zeroes_timing() {
        let cfg = MockServerConfig {
            fast: true,
            websocket_agentic: true,
            ..MockServerConfig::default()
        }
        .resolve()
        .unwrap();
        assert_eq!(cfg.websocket_first_content_delay_ms, 0.0);
        assert_eq!(cfg.websocket_content_interval_ms, 0.0);
    }

    /// Agentic route is not rejected by the engine/process checks that guard
    /// the /mock/websocket/* routes.
    #[test]
    fn websocket_agentic_does_not_require_capture_or_single_process() {
        let cfg = MockServerConfig {
            websocket_agentic: true,
            websocket_capture_capacity: 0,
            processes: 2,
            ..Default::default()
        };
        assert!(cfg.resolve().is_ok());
    }

    /// Metadata-echo knobs round-trip through serde.
    #[test]
    fn websocket_metadata_echo_cli_and_serde_roundtrip() {
        for value in ["both", "created_only", "none"] {
            let cfg = MockServerConfig::try_parse_from([
                "aiperf-mock-server",
                "--websocket-metadata-echo",
                value,
            ])
            .unwrap();
            let json = serde_json::to_string(&cfg).unwrap();
            let round: MockServerConfig = serde_json::from_str(&json).unwrap();
            assert_eq!(round.websocket_metadata_echo, cfg.websocket_metadata_echo);
        }
    }

    #[test]
    fn parses_error_status_code_menu() {
        let cfg = MockServerConfig::parse_from([
            "aiperf-mock-server",
            "--error-status-codes",
            "429,503,400,500",
        ]);
        assert_eq!(cfg.error_status_codes, vec![429u16, 503, 400, 500]);
    }
}

/// API shape served by `--ludicrous-speed`/`--plaid`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[clap(rename_all = "lower")]
pub enum PlaidEndpoint {
    /// `chat.completion.chunk` frames with `choices[].delta.content`.
    #[default]
    Chat,
    /// `text_completion` frames with `choices[].text`.
    Completions,
}
