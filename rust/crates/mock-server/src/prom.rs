// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prometheus metric registries - one per exposed endpoint.

use prometheus::{
    Encoder, Gauge, GaugeVec, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, IntGauge,
    IntGaugeVec, Opts, Registry, TextEncoder,
};

use crate::sharded::ShardedHistogram;

/// Register every listed collector on `$registry`, cloning each into the boxed
/// `dyn Collector` the `prometheus` registry stores, and return the first
/// registration error from the enclosing constructor.
///
/// Driving registration from one comma-separated list — rather than a
/// hand-written `register(Box::new(...))?` statement per field — means a
/// newly added metric is registered in the same edit that lists it. A forgotten
/// collector cannot silently leave a gap in the `/metrics` exposition.
macro_rules! register_all {
    ($registry:expr, $($collector:expr),+ $(,)?) => {
        $(
            $registry.register(Box::new($collector.clone()))?;
        )+
    };
}

#[allow(non_snake_case)]
pub struct AIPerfMockMetrics {
    pub registry: Registry,

    pub REQUESTS_TOTAL: IntCounterVec,
    pub REQUESTS_IN_PROGRESS: IntGaugeVec,
    pub REQUEST_LATENCY_SECONDS: HistogramVec,
    pub PROMPT_TOKENS_TOTAL: IntCounterVec,
    pub COMPLETION_TOKENS_TOTAL: IntCounterVec,
    pub TOKENS_PER_REQUEST: HistogramVec,
    pub STREAMING_REQUESTS_TOTAL: IntCounterVec,
    pub TOKENS_STREAMED_TOTAL: IntCounterVec,
    pub TIME_TO_FIRST_TOKEN_SECONDS: HistogramVec,
    pub INTER_TOKEN_LATENCY_SECONDS: HistogramVec,
    pub ERRORS_TOTAL: IntCounterVec,
    pub REQUESTS_BY_MODEL: IntCounterVec,
    pub EMBEDDINGS_GENERATED_TOTAL: IntCounterVec,
    pub RANKINGS_GENERATED_TOTAL: IntCounterVec,
    pub PASSAGES_RANKED_TOTAL: IntCounterVec,
    pub IMAGES_PROCESSED_TOTAL: IntCounterVec,
    pub CONTENT_BYTES_FETCHED_TOTAL: IntCounterVec,
    pub SERVER_UPTIME_SECONDS: Gauge,
    pub REQUEST_BYTES_TOTAL: IntCounterVec,
    pub RESPONSE_BYTES_TOTAL: IntCounterVec,
}

fn b(buckets: &[f64]) -> Vec<f64> {
    buckets.to_vec()
}

impl AIPerfMockMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();

        let request_latency_buckets = vec![
            0.0001, 0.00025, 0.0005, 0.00075, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05,
            0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
        ];
        let ttft_buckets = vec![
            0.00001, 0.000025, 0.00005, 0.000075, 0.0001, 0.00025, 0.0005, 0.00075, 0.001, 0.0025,
            0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5,
        ];
        let itl_buckets = vec![
            0.000001, 0.0000025, 0.000005, 0.0000075, 0.00001, 0.000025, 0.00005, 0.000075, 0.0001,
            0.00025, 0.0005, 0.00075, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1,
        ];

        let m = Self {
            REQUESTS_TOTAL: IntCounterVec::new(
                Opts::new("aiperf_mock_requests_total", "Total number of requests"),
                &["endpoint", "method", "status"],
            )?,
            REQUESTS_IN_PROGRESS: IntGaugeVec::new(
                Opts::new(
                    "aiperf_mock_requests_in_progress",
                    "Number of requests currently being processed",
                ),
                &["endpoint"],
            )?,
            REQUEST_LATENCY_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "aiperf_mock_request_latency_seconds",
                    "Request latency in seconds",
                )
                .buckets(b(&request_latency_buckets)),
                &["endpoint"],
            )?,
            PROMPT_TOKENS_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_prompt_tokens_total",
                    "Total number of prompt/input tokens processed",
                ),
                &["endpoint", "model"],
            )?,
            COMPLETION_TOKENS_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_completion_tokens_total",
                    "Total number of completion/output tokens generated",
                ),
                &["endpoint", "model"],
            )?,
            TOKENS_PER_REQUEST: HistogramVec::new(
                HistogramOpts::new("aiperf_mock_tokens_per_request", "Tokens per request").buckets(
                    vec![
                        1.0, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0,
                        25000.0, 50000.0,
                    ],
                ),
                &["endpoint", "token_type"],
            )?,
            STREAMING_REQUESTS_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_streaming_requests_total",
                    "Total number of streaming requests",
                ),
                &["endpoint", "model"],
            )?,
            TOKENS_STREAMED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_tokens_streamed_total",
                    "Total number of tokens streamed",
                ),
                &["endpoint", "model"],
            )?,
            TIME_TO_FIRST_TOKEN_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "aiperf_mock_time_to_first_token_seconds",
                    "Time to first token in seconds",
                )
                .buckets(b(&ttft_buckets)),
                &["endpoint"],
            )?,
            INTER_TOKEN_LATENCY_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "aiperf_mock_inter_token_latency_seconds",
                    "Inter-token latency in seconds",
                )
                .buckets(b(&itl_buckets)),
                &["endpoint"],
            )?,
            ERRORS_TOTAL: IntCounterVec::new(
                Opts::new("aiperf_mock_errors_total", "Total number of errors"),
                &["endpoint", "error_type"],
            )?,
            REQUESTS_BY_MODEL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_requests_by_model_total",
                    "Total requests by model",
                ),
                &["model", "endpoint"],
            )?,
            EMBEDDINGS_GENERATED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_embeddings_generated_total",
                    "Total number of embeddings generated",
                ),
                &["model"],
            )?,
            RANKINGS_GENERATED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_rankings_generated_total",
                    "Total number of rankings generated",
                ),
                &["endpoint"],
            )?,
            PASSAGES_RANKED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_passages_ranked_total",
                    "Total number of passages ranked",
                ),
                &["endpoint"],
            )?,
            IMAGES_PROCESSED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_images_processed_total",
                    "Total number of images processed by image retrieval",
                ),
                &["endpoint"],
            )?,
            CONTENT_BYTES_FETCHED_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_content_bytes_fetched_total",
                    "Total bytes downloaded from image_url/video_url content fetches",
                ),
                &["endpoint"],
            )?,
            SERVER_UPTIME_SECONDS: Gauge::new(
                "aiperf_mock_uptime_seconds",
                "Server uptime in seconds (updated on metrics scrape)",
            )?,
            REQUEST_BYTES_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_request_bytes_total",
                    "Total number of bytes received in requests",
                ),
                &["endpoint"],
            )?,
            RESPONSE_BYTES_TOTAL: IntCounterVec::new(
                Opts::new(
                    "aiperf_mock_response_bytes_total",
                    "Total number of bytes sent in responses",
                ),
                &["endpoint"],
            )?,
            registry,
        };
        register_all!(
            m.registry,
            m.REQUESTS_TOTAL,
            m.REQUESTS_IN_PROGRESS,
            m.REQUEST_LATENCY_SECONDS,
            m.PROMPT_TOKENS_TOTAL,
            m.COMPLETION_TOKENS_TOTAL,
            m.TOKENS_PER_REQUEST,
            m.STREAMING_REQUESTS_TOTAL,
            m.TOKENS_STREAMED_TOTAL,
            m.TIME_TO_FIRST_TOKEN_SECONDS,
            m.INTER_TOKEN_LATENCY_SECONDS,
            m.ERRORS_TOTAL,
            m.REQUESTS_BY_MODEL,
            m.EMBEDDINGS_GENERATED_TOTAL,
            m.RANKINGS_GENERATED_TOTAL,
            m.PASSAGES_RANKED_TOTAL,
            m.IMAGES_PROCESSED_TOTAL,
            m.CONTENT_BYTES_FETCHED_TOTAL,
            m.SERVER_UPTIME_SECONDS,
            m.REQUEST_BYTES_TOTAL,
            m.RESPONSE_BYTES_TOTAL,
        );
        Ok(m)
    }
}

#[allow(non_snake_case)]
pub struct VllmMetrics {
    pub registry: Registry,
    pub E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram,
    pub TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram,
    pub INTER_TOKEN_LATENCY_SECONDS: ShardedHistogram,
    pub REQUEST_PREFILL_TIME_SECONDS: ShardedHistogram,
    pub PROMPT_TOKENS: IntCounter,
    pub GENERATION_TOKENS: IntCounter,
    pub REQUEST_QUEUE_TIME_SECONDS: ShardedHistogram,
    pub REQUEST_SUCCESS: IntCounter,
    pub NUM_REQUESTS_RUNNING: IntGauge,
    pub NUM_REQUESTS_WAITING: IntGauge,
    pub KV_CACHE_USAGE: Gauge,
    pub NUM_PREEMPTIONS: IntCounter,
    pub PREFIX_CACHE_HITS: IntCounter,
    pub PREFIX_CACHE_QUERIES: IntCounter,
    pub EXTERNAL_PREFIX_CACHE_HITS: IntCounter,
    pub EXTERNAL_PREFIX_CACHE_QUERIES: IntCounter,
    pub CPU_CACHE_USAGE: Gauge,
    pub ITERATION_TOKENS_TOTAL: ShardedHistogram,
}

impl VllmMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let vllm_latency = vec![
            0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0,
        ];
        let vllm_itl = vec![
            0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
            10.0, 20.0, 40.0, 80.0,
        ];
        let vllm_iter = vec![
            1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0,
            16384.0,
        ];

        let m = Self {
            E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:e2e_request_latency_seconds",
                    "Histogram of e2e request latency in seconds.",
                )
                .buckets(vllm_latency.clone()),
            )?,
            TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:time_to_first_token_seconds",
                    "Histogram of time to first token in seconds.",
                )
                .buckets(vllm_latency.clone()),
            )?,
            INTER_TOKEN_LATENCY_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:inter_token_latency_seconds",
                    "Histogram of inter-token latency in seconds.",
                )
                .buckets(vllm_itl),
            )?,
            REQUEST_PREFILL_TIME_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:request_prefill_time_seconds",
                    "Histogram of time spent in the PREFILL phase for request.",
                )
                .buckets(vllm_latency.clone()),
            )?,
            PROMPT_TOKENS: IntCounter::with_opts(Opts::new(
                "vllm:prompt_tokens",
                "Number of prefill tokens processed.",
            ))?,
            GENERATION_TOKENS: IntCounter::with_opts(Opts::new(
                "vllm:generation_tokens",
                "Number of generation tokens processed.",
            ))?,
            REQUEST_QUEUE_TIME_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:request_queue_time_seconds",
                    "Histogram of time spent in WAITING phase for request.",
                )
                .buckets(vllm_latency.clone()),
            )?,
            REQUEST_SUCCESS: IntCounter::with_opts(Opts::new(
                "vllm:request_success",
                "Count of successfully processed requests.",
            ))?,
            NUM_REQUESTS_RUNNING: IntGauge::with_opts(Opts::new(
                "vllm:num_requests_running",
                "Number of requests in model execution batches.",
            ))?,
            NUM_REQUESTS_WAITING: IntGauge::with_opts(Opts::new(
                "vllm:num_requests_waiting",
                "Number of requests waiting to be processed.",
            ))?,
            KV_CACHE_USAGE: Gauge::with_opts(Opts::new(
                "vllm:kv_cache_usage_perc",
                "KV-cache usage. 1 means 100 percent usage.",
            ))?,
            NUM_PREEMPTIONS: IntCounter::with_opts(Opts::new(
                "vllm:num_preemptions",
                "Cumulative number of preemption from the engine.",
            ))?,
            PREFIX_CACHE_HITS: IntCounter::with_opts(Opts::new(
                "vllm:prefix_cache_hits",
                "Prefix cache hits, in terms of number of cached tokens.",
            ))?,
            PREFIX_CACHE_QUERIES: IntCounter::with_opts(Opts::new(
                "vllm:prefix_cache_queries",
                "Prefix cache queries, in terms of number of queried tokens.",
            ))?,
            EXTERNAL_PREFIX_CACHE_HITS: IntCounter::with_opts(Opts::new(
                "vllm:external_prefix_cache_hits",
                "External prefix cache hits, in terms of number of cached tokens.",
            ))?,
            EXTERNAL_PREFIX_CACHE_QUERIES: IntCounter::with_opts(Opts::new(
                "vllm:external_prefix_cache_queries",
                "External prefix cache queries, in terms of number of queried tokens.",
            ))?,
            CPU_CACHE_USAGE: Gauge::with_opts(Opts::new(
                "vllm:cpu_cache_usage_perc",
                "CPU KV-cache usage. 1 means 100 percent usage.",
            ))?,
            ITERATION_TOKENS_TOTAL: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "vllm:iteration_tokens_total",
                    "Histogram of number of tokens per engine_step.",
                )
                .buckets(vllm_iter),
            )?,
            registry,
        };
        register_all!(
            m.registry,
            m.E2E_REQUEST_LATENCY_SECONDS,
            m.TIME_TO_FIRST_TOKEN_SECONDS,
            m.INTER_TOKEN_LATENCY_SECONDS,
            m.REQUEST_PREFILL_TIME_SECONDS,
            m.PROMPT_TOKENS,
            m.GENERATION_TOKENS,
            m.REQUEST_QUEUE_TIME_SECONDS,
            m.REQUEST_SUCCESS,
            m.NUM_REQUESTS_RUNNING,
            m.NUM_REQUESTS_WAITING,
            m.KV_CACHE_USAGE,
            m.NUM_PREEMPTIONS,
            m.PREFIX_CACHE_HITS,
            m.PREFIX_CACHE_QUERIES,
            m.EXTERNAL_PREFIX_CACHE_HITS,
            m.EXTERNAL_PREFIX_CACHE_QUERIES,
            m.CPU_CACHE_USAGE,
            m.ITERATION_TOKENS_TOTAL,
        );
        Ok(m)
    }
}

#[allow(non_snake_case)]
pub struct SglangMetrics {
    pub registry: Registry,
    pub GEN_THROUGHPUT: Gauge,
    pub NUM_QUEUE_REQS: IntGauge,
    pub NUM_RUNNING_REQS: IntGauge,
    pub CACHE_HIT_RATE: Gauge,
    pub NUM_USED_TOKENS: IntGauge,
    pub TOKEN_USAGE: Gauge,
    pub SPEC_ACCEPT_RATE: GaugeVec,
    pub SPEC_ACCEPT_LENGTH: GaugeVec,
    pub CACHED_TOKENS: IntCounter,
    pub PROMPT_TOKENS: IntCounter,
    pub GENERATION_TOKENS: IntCounter,
    pub NUM_RETRACTED_REQS: IntCounter,
    pub QUEUE_TIME_SECONDS: ShardedHistogram,
    pub E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram,
    pub TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram,
}

impl SglangMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let expo = vec![
            0.001, 0.00162, 0.002624, 0.004252, 0.006887, 0.011158, 0.018075, 0.029282, 0.047437,
            0.076848, 0.124494, 0.201681, 0.326723, 0.529292, 0.857453, 1.389073, 2.250299,
            3.645484, 5.905685, 9.567209, 15.498879, 25.108184, 40.675258, 65.893919, 106.748148,
        ];
        let sglang_ttft = vec![
            0.0, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            70.0, 80.0, 90.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0,
        ];

        let m = Self {
            GEN_THROUGHPUT: Gauge::with_opts(Opts::new(
                "sglang:gen_throughput",
                "The generation throughput (token/s).",
            ))?,
            NUM_QUEUE_REQS: IntGauge::with_opts(Opts::new(
                "sglang:num_queue_reqs",
                "The number of requests in the waiting queue.",
            ))?,
            NUM_RUNNING_REQS: IntGauge::with_opts(Opts::new(
                "sglang:num_running_reqs",
                "The number of running requests.",
            ))?,
            CACHE_HIT_RATE: Gauge::with_opts(Opts::new(
                "sglang:cache_hit_rate",
                "The prefix cache hit rate.",
            ))?,
            NUM_USED_TOKENS: IntGauge::with_opts(Opts::new(
                "sglang:num_used_tokens",
                "The number of used tokens.",
            ))?,
            TOKEN_USAGE: Gauge::with_opts(Opts::new("sglang:token_usage", "The token usage."))?,
            SPEC_ACCEPT_RATE: GaugeVec::new(
                Opts::new(
                    "sglang:spec_accept_rate",
                    "The speculative decoding draft acceptance rate.",
                ),
                &["model_name", "pp_rank", "tp_rank"],
            )?,
            SPEC_ACCEPT_LENGTH: GaugeVec::new(
                Opts::new(
                    "sglang:spec_accept_length",
                    "The speculative decoding accepted draft length.",
                ),
                &["model_name", "pp_rank", "tp_rank"],
            )?,
            CACHED_TOKENS: IntCounter::with_opts(Opts::new(
                "sglang:cached_tokens",
                "The number of cached prefix tokens (prefix cache hits).",
            ))?,
            PROMPT_TOKENS: IntCounter::with_opts(Opts::new(
                "sglang:prompt_tokens",
                "The number of prompt (prefill) tokens processed.",
            ))?,
            GENERATION_TOKENS: IntCounter::with_opts(Opts::new(
                "sglang:generation_tokens",
                "The number of generation tokens processed.",
            ))?,
            NUM_RETRACTED_REQS: IntCounter::with_opts(Opts::new(
                "sglang:num_retracted_reqs",
                "The number of retracted (preempted) requests.",
            ))?,
            QUEUE_TIME_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "sglang:queue_time_seconds",
                    "Histogram of queueing time in seconds.",
                )
                .buckets(expo.clone()),
            )?,
            E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "sglang:e2e_request_latency_seconds",
                    "Histogram of end to end request latency in seconds.",
                )
                .buckets(expo),
            )?,
            TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "sglang:time_to_first_token_seconds",
                    "Histogram of time to first token in seconds.",
                )
                .buckets(sglang_ttft),
            )?,
            registry,
        };
        register_all!(
            m.registry,
            m.GEN_THROUGHPUT,
            m.NUM_QUEUE_REQS,
            m.NUM_RUNNING_REQS,
            m.CACHE_HIT_RATE,
            m.NUM_USED_TOKENS,
            m.TOKEN_USAGE,
            m.SPEC_ACCEPT_RATE,
            m.SPEC_ACCEPT_LENGTH,
            m.CACHED_TOKENS,
            m.PROMPT_TOKENS,
            m.GENERATION_TOKENS,
            m.NUM_RETRACTED_REQS,
            m.QUEUE_TIME_SECONDS,
            m.E2E_REQUEST_LATENCY_SECONDS,
            m.TIME_TO_FIRST_TOKEN_SECONDS,
        );
        m.SPEC_ACCEPT_RATE
            .get_metric_with_label_values(&["mock-model", "0", "0"])?
            .set(0.75);
        m.SPEC_ACCEPT_LENGTH
            .get_metric_with_label_values(&["mock-model", "0", "0"])?
            .set(2.5);
        Ok(m)
    }
}

#[allow(non_snake_case)]
pub struct TrtllmMetrics {
    pub registry: Registry,
    pub E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram,
    pub TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram,
    pub TIME_PER_OUTPUT_TOKEN_SECONDS: ShardedHistogram,
    pub REQUEST_QUEUE_TIME_SECONDS: ShardedHistogram,
    pub REQUEST_SUCCESS: IntCounter,
}

impl TrtllmMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let trtllm_latency = vec![
            0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0,
            120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0,
        ];
        let trtllm_ttft = vec![
            0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
            10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
        ];
        let trtllm_tpot = vec![
            0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
            10.0, 20.0, 40.0, 80.0,
        ];
        let m = Self {
            E2E_REQUEST_LATENCY_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "trtllm:e2e_request_latency_seconds",
                    "Histogram of end to end request latency in seconds.",
                )
                .buckets(trtllm_latency.clone()),
            )?,
            TIME_TO_FIRST_TOKEN_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "trtllm:time_to_first_token_seconds",
                    "Histogram of time to first token in seconds.",
                )
                .buckets(trtllm_ttft),
            )?,
            TIME_PER_OUTPUT_TOKEN_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "trtllm:time_per_output_token_seconds",
                    "Histogram of time per output token in seconds.",
                )
                .buckets(trtllm_tpot),
            )?,
            REQUEST_QUEUE_TIME_SECONDS: ShardedHistogram::with_opts(
                HistogramOpts::new(
                    "trtllm:request_queue_time_seconds",
                    "Histogram of time spent in WAITING phase for request.",
                )
                .buckets(trtllm_latency),
            )?,
            REQUEST_SUCCESS: IntCounter::with_opts(Opts::new(
                "trtllm:request_success",
                "Count of successfully processed requests.",
            ))?,
            registry,
        };
        register_all!(
            m.registry,
            m.E2E_REQUEST_LATENCY_SECONDS,
            m.TIME_TO_FIRST_TOKEN_SECONDS,
            m.TIME_PER_OUTPUT_TOKEN_SECONDS,
            m.REQUEST_QUEUE_TIME_SECONDS,
            m.REQUEST_SUCCESS,
        );
        Ok(m)
    }
}

#[allow(non_snake_case)]
pub struct DynamoFrontendMetrics {
    pub registry: Registry,
    pub REQUEST_DURATION_SECONDS: HistogramVec,
    pub TIME_TO_FIRST_TOKEN_SECONDS: HistogramVec,
    pub INTER_TOKEN_LATENCY_SECONDS: HistogramVec,
    pub REQUESTS: IntCounterVec,
    pub INPUT_SEQUENCE_TOKENS: IntCounterVec,
    pub OUTPUT_SEQUENCE_TOKENS: IntCounterVec,
    pub OUTPUT_TOKENS: IntCounterVec,
    pub QUEUED_REQUESTS: IntGaugeVec,
    pub INFLIGHT_REQUESTS: IntGaugeVec,
    pub DISCONNECTED_CLIENTS: IntCounterVec,
    pub MODEL_CONTEXT_LENGTH: GaugeVec,
    pub MODEL_KV_CACHE_BLOCK_SIZE: GaugeVec,
    pub MODEL_TOTAL_KV_BLOCKS: GaugeVec,
}

impl DynamoFrontendMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let duration = vec![
            0.0, 1.9, 3.4, 6.3, 12.0, 22.0, 40.0, 75.0, 140.0, 260.0, 480.0, 900.0,
        ];
        let ttft = vec![
            0.0, 0.0022, 0.0047, 0.01, 0.022, 0.047, 0.1, 0.22, 0.47, 1.0, 2.2, 4.7, 10.0, 22.0,
            48.0, 100.0, 220.0, 480.0,
        ];
        let itl = vec![
            0.0, 0.0019, 0.0035, 0.0067, 0.013, 0.024, 0.045, 0.084, 0.16, 0.3, 0.56, 1.1, 2.0,
        ];
        let m = Self {
            REQUEST_DURATION_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "dynamo_frontend_request_duration_seconds",
                    "Duration of LLM requests",
                )
                .buckets(duration),
                &["model"],
            )?,
            TIME_TO_FIRST_TOKEN_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "dynamo_frontend_time_to_first_token_seconds",
                    "Time to first token in seconds",
                )
                .buckets(ttft),
                &["model"],
            )?,
            INTER_TOKEN_LATENCY_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "dynamo_frontend_inter_token_latency_seconds",
                    "Inter-token latency in seconds",
                )
                .buckets(itl),
                &["model"],
            )?,
            REQUESTS: IntCounterVec::new(
                Opts::new("dynamo_frontend_requests", "Total number of requests"),
                &["model"],
            )?,
            INPUT_SEQUENCE_TOKENS: IntCounterVec::new(
                Opts::new(
                    "dynamo_frontend_input_sequence_tokens",
                    "Total input sequence tokens",
                ),
                &["model"],
            )?,
            OUTPUT_SEQUENCE_TOKENS: IntCounterVec::new(
                Opts::new(
                    "dynamo_frontend_output_sequence_tokens",
                    "Total output sequence tokens",
                ),
                &["model"],
            )?,
            OUTPUT_TOKENS: IntCounterVec::new(
                Opts::new("dynamo_frontend_output_tokens", "Total output tokens"),
                &["model"],
            )?,
            QUEUED_REQUESTS: IntGaugeVec::new(
                Opts::new(
                    "dynamo_frontend_queued_requests",
                    "Number of requests in the queue",
                ),
                &["model"],
            )?,
            INFLIGHT_REQUESTS: IntGaugeVec::new(
                Opts::new(
                    "dynamo_frontend_inflight_requests",
                    "Number of requests currently being processed",
                ),
                &["model"],
            )?,
            DISCONNECTED_CLIENTS: IntCounterVec::new(
                Opts::new(
                    "dynamo_frontend_disconnected_clients",
                    "Total number of disconnected clients",
                ),
                &["model"],
            )?,
            MODEL_CONTEXT_LENGTH: GaugeVec::new(
                Opts::new(
                    "dynamo_frontend_model_context_length",
                    "Maximum context length in tokens for a worker serving the model",
                ),
                &["model"],
            )?,
            MODEL_KV_CACHE_BLOCK_SIZE: GaugeVec::new(
                Opts::new(
                    "dynamo_frontend_model_kv_cache_block_size",
                    "KV cache block size",
                ),
                &["model"],
            )?,
            MODEL_TOTAL_KV_BLOCKS: GaugeVec::new(
                Opts::new(
                    "dynamo_frontend_model_total_kv_blocks",
                    "Total number of KV cache blocks",
                ),
                &["model"],
            )?,
            registry,
        };
        register_all!(
            m.registry,
            m.REQUEST_DURATION_SECONDS,
            m.TIME_TO_FIRST_TOKEN_SECONDS,
            m.INTER_TOKEN_LATENCY_SECONDS,
            m.REQUESTS,
            m.INPUT_SEQUENCE_TOKENS,
            m.OUTPUT_SEQUENCE_TOKENS,
            m.OUTPUT_TOKENS,
            m.QUEUED_REQUESTS,
            m.INFLIGHT_REQUESTS,
            m.DISCONNECTED_CLIENTS,
            m.MODEL_CONTEXT_LENGTH,
            m.MODEL_KV_CACHE_BLOCK_SIZE,
            m.MODEL_TOTAL_KV_BLOCKS,
        );
        Ok(m)
    }
}

#[allow(non_snake_case)]
pub struct DynamoComponentMetrics {
    pub registry: Registry,
    pub REQUEST_DURATION_SECONDS: HistogramVec,
    pub REQUESTS: IntCounterVec,
    pub INFLIGHT_REQUESTS: IntGaugeVec,
    pub KVSTATS_ACTIVE_BLOCKS: IntGauge,
    pub KVSTATS_TOTAL_BLOCKS: IntGauge,
    pub KVSTATS_GPU_CACHE_USAGE_PERCENT: Gauge,
}

impl DynamoComponentMetrics {
    pub fn new() -> Result<Self, prometheus::Error> {
        let registry = Registry::new();
        let buckets = vec![
            0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
        ];
        let m = Self {
            REQUEST_DURATION_SECONDS: HistogramVec::new(
                HistogramOpts::new(
                    "dynamo_component_request_duration_seconds",
                    "Time spent processing requests by work handler",
                )
                .buckets(buckets),
                &["dynamo_endpoint", "model"],
            )?,
            REQUESTS: IntCounterVec::new(
                Opts::new(
                    "dynamo_component_requests",
                    "Total number of requests processed by work handler",
                ),
                &["dynamo_endpoint", "model"],
            )?,
            INFLIGHT_REQUESTS: IntGaugeVec::new(
                Opts::new(
                    "dynamo_component_inflight_requests",
                    "Number of requests currently being processed by work handler",
                ),
                &["dynamo_endpoint", "model"],
            )?,
            KVSTATS_ACTIVE_BLOCKS: IntGauge::with_opts(Opts::new(
                "dynamo_component_kvstats_active_blocks",
                "Number of active KV cache blocks currently in use",
            ))?,
            KVSTATS_TOTAL_BLOCKS: IntGauge::with_opts(Opts::new(
                "dynamo_component_kvstats_total_blocks",
                "Total number of KV cache blocks available",
            ))?,
            KVSTATS_GPU_CACHE_USAGE_PERCENT: Gauge::with_opts(Opts::new(
                "dynamo_component_kvstats_gpu_cache_usage_percent",
                "GPU cache usage as a percentage (0.0-1.0)",
            ))?,
            registry,
        };
        register_all!(
            m.registry,
            m.REQUEST_DURATION_SECONDS,
            m.REQUESTS,
            m.INFLIGHT_REQUESTS,
            m.KVSTATS_ACTIVE_BLOCKS,
            m.KVSTATS_TOTAL_BLOCKS,
            m.KVSTATS_GPU_CACHE_USAGE_PERCENT,
        );
        Ok(m)
    }
}

pub struct AllMetrics {
    pub aiperf: AIPerfMockMetrics,
    pub vllm: VllmMetrics,
    pub sglang: SglangMetrics,
    pub trtllm: TrtllmMetrics,
    pub dynamo_frontend: DynamoFrontendMetrics,
    pub dynamo_prefill: DynamoComponentMetrics,
    pub dynamo_decode: DynamoComponentMetrics,
}

impl AllMetrics {
    /// Build every exposition registry. Fails only on an invalid or duplicate
    /// metric descriptor, which surfaces as a startup error.
    pub fn new() -> Result<Self, prometheus::Error> {
        Ok(Self {
            aiperf: AIPerfMockMetrics::new()?,
            vllm: VllmMetrics::new()?,
            sglang: SglangMetrics::new()?,
            trtllm: TrtllmMetrics::new()?,
            dynamo_frontend: DynamoFrontendMetrics::new()?,
            dynamo_prefill: DynamoComponentMetrics::new()?,
            dynamo_decode: DynamoComponentMetrics::new()?,
        })
    }
}

#[expect(
    clippy::expect_used,
    reason = "invariant: `Registry::gather` drops empty families and every registered \
              collector is named, so the text encoder's only checks pass, and writing \
              into a Vec<u8> cannot fail"
)]
pub fn encode(registry: &Registry) -> Vec<u8> {
    let encoder = TextEncoder::new();
    let mut buf = Vec::new();
    encoder
        .encode(&registry.gather(), &mut buf)
        .expect("prometheus encode cannot fail");
    buf
}

/// OpenMetrics exposition content-type, matching what the vLLM Rust frontend's
/// `/metrics` route serves (`prometheus_client` encoder + this header). The mock
/// server otherwise emits classic Prometheus text (`text/plain; version=0.0.4`).
pub const OPENMETRICS_CONTENT_TYPE: &str =
    "application/openmetrics-text; version=1.0.0; charset=utf-8";

/// Convert a classic Prometheus text exposition (as produced by [`encode`] and
/// [`append_accuracy_metrics`]) into OpenMetrics text in place, so the mock can
/// present its `/metrics` family like the vLLM Rust frontend does.
///
/// Two differences matter to a strict OpenMetrics parser and are handled here:
///
/// 1. A counter MetricFamily name must NOT carry the `_total` suffix — the
///    suffix belongs on the sample line only. The tikv `TextEncoder` emits
///    `# TYPE foo_total counter` / `# HELP foo_total ...`; we rewrite those
///    metadata lines to the suffix-less family name while leaving the
///    `foo_total{...} N` sample lines untouched.
/// 2. The body must be terminated by a lone `# EOF` line.
///
/// Sample values, labels, histogram/gauge families, and ordering are otherwise
/// already valid OpenMetrics, so they pass through unchanged.
pub fn to_openmetrics(buf: &mut Vec<u8>) {
    let text = String::from_utf8_lossy(buf);

    // First pass: collect the `_total`-suffixed names declared as counters.
    let mut counter_totals: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            // `<name> <type>`
            if let Some((name, kind)) = rest.rsplit_once(' ')
                && kind == "counter"
                && name.ends_with("_total")
            {
                counter_totals.insert(name);
            }
        }
    }

    // Second pass: strip `_total` from the family name on `# TYPE`/`# HELP`
    // metadata lines for those counters; leave everything else verbatim.
    let mut out = String::with_capacity(text.len() + 8);
    for line in text.lines() {
        let rewritten = rewrite_counter_meta(line, &counter_totals);
        out.push_str(&rewritten);
        out.push('\n');
    }
    out.push_str("# EOF\n");

    *buf = out.into_bytes();
}

/// If `line` is a `# TYPE`/`# HELP` metadata line for a `_total`-named counter,
/// return it with the `_total` suffix removed from the family name; otherwise
/// return the line unchanged.
fn rewrite_counter_meta(line: &str, counter_totals: &std::collections::HashSet<&str>) -> String {
    for prefix in ["# TYPE ", "# HELP "] {
        if let Some(rest) = line.strip_prefix(prefix) {
            // `<name>` is the first whitespace-delimited token.
            let name = rest.split(' ').next().unwrap_or("");
            if counter_totals.contains(name) {
                let base = &name[..name.len() - "_total".len()];
                return format!("{prefix}{base}{}", &rest[name.len()..]);
            }
        }
    }
    line.to_string()
}

/// Escape a Prometheus label value (backslash, double-quote, newline).
fn escape_label(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Families the pin declares as prometheus_client `Summary`
/// (the oracle's metrics module). The Python client emits no
/// quantile samples — only `_count`, `_sum`, and `_created` — while the tikv
/// stack can only collect a histogram. The exposition rewrite drops the
/// `_bucket` samples and retags the family so the wire shape matches the pin;
/// the collected `_count`/`_sum` values are identical either way.
const SUMMARY_SHAPED_FAMILIES: &[&str] = &["aiperf_mock_tokens_per_request"];

/// Split a sample line into its metric name and label text (braces included,
/// or empty). Label values can contain spaces, so the value is located from
/// the LAST `}` rather than the first space after the braces.
fn sample_name_labels(line: &str) -> (&str, &str) {
    if let Some(open) = line.find('{')
        && line.find(' ').is_none_or(|space| open < space)
    {
        let close = line.rfind('}').unwrap_or(open);
        return (&line[..open], &line[open..=close]);
    }
    match line.find(' ') {
        Some(space) => (&line[..space], ""),
        None => (line, ""),
    }
}

/// Rewrite a classic Prometheus text exposition to the pinned
/// prometheus_client shape (`_use_created` default), which
/// the tikv encoder never emits:
///
/// 1. After every counter/histogram/summary family with at least one series,
///    append the family's `_created` gauge block: same help text, one
///    `<base>_created{...} <epoch>` sample per series (counter bases drop the
///    `_total` suffix, e.g. `aiperf_mock_requests_total` →
///    `aiperf_mock_requests_created`). The pin stamps each series with its
///    own child-creation epoch; the value is volatile by design, so every
///    series is stamped with `created_epoch` (the server-start wallclock).
/// 2. `SUMMARY_SHAPED_FAMILIES` render as summaries (no `_bucket` samples),
///    matching the pin's `Summary` declaration.
///
/// Gauges and untyped families pass through untouched (the Python client
/// emits no `_created` for them).
pub fn apply_prometheus_client_shape(buf: &mut Vec<u8>, created_epoch: f64) {
    use std::fmt::Write as _;
    let text = String::from_utf8_lossy(buf);
    let mut out = String::with_capacity(text.len() + 256);

    // The current family block: transformed lines plus the collected series
    // label sets. `# HELP` opens the next block; the encoder guarantees
    // HELP/TYPE precede a family's samples, and families are contiguous.
    let mut fam_name = String::new();
    let mut fam_help = String::new();
    let mut fam_kind = String::new();
    let mut fam_summary_shaped = false;
    let mut series: Vec<String> = Vec::new();
    let mut block: Vec<String> = Vec::new();

    let finish_family = |out: &mut String,
                         name: &str,
                         help: &str,
                         kind: &str,
                         series: &[String],
                         block: &[String],
                         epoch: f64| {
        for line in block {
            out.push_str(line);
            out.push('\n');
        }
        if series.is_empty() {
            return;
        }
        let created = match kind {
            "counter" => format!("{}_created", name.strip_suffix("_total").unwrap_or(name)),
            "histogram" | "summary" => format!("{name}_created"),
            _ => return,
        };
        let _ = writeln!(out, "# HELP {created} {help}");
        let _ = writeln!(out, "# TYPE {created} gauge");
        for labels in series {
            let _ = writeln!(out, "{created}{labels} {epoch:?}");
        }
    };

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            finish_family(
                &mut out,
                &fam_name,
                &fam_help,
                &fam_kind,
                &series,
                &block,
                created_epoch,
            );
            fam_name.clear();
            fam_kind.clear();
            fam_help = rest
                .split_once(' ')
                .map(|(_, help)| help.to_string())
                .unwrap_or_default();
            series.clear();
            block.clear();
            block.push(line.to_string());
            continue;
        }
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let mut parts = rest.split(' ');
            fam_name = parts.next().unwrap_or("").to_string();
            fam_kind = parts.next().unwrap_or("").to_string();
            fam_summary_shaped =
                fam_kind == "histogram" && SUMMARY_SHAPED_FAMILIES.contains(&fam_name.as_str());
            if fam_summary_shaped {
                block.push(format!("# TYPE {} summary", fam_name));
            } else {
                block.push(line.to_string());
            }
            continue;
        }
        // Sample line (or a comment other than HELP/TYPE, passed through).
        if line.starts_with('#') {
            block.push(line.to_string());
            continue;
        }
        let (sample, labels) = sample_name_labels(line);
        if fam_summary_shaped && sample == format!("{fam_name}_bucket") {
            continue;
        }
        let is_identity = if fam_kind == "histogram" || fam_kind == "summary" {
            sample == format!("{fam_name}_count")
        } else {
            sample == fam_name
        };
        if is_identity && !fam_name.is_empty() && !series.iter().any(|s| s == labels) {
            series.push(labels.to_string());
        }
        block.push(line.to_string());
    }
    finish_family(
        &mut out,
        &fam_name,
        &fam_help,
        &fam_kind,
        &series,
        &block,
        created_epoch,
    );

    *buf = out.into_bytes();
}
/// Append the accuracy tally to `buf` as exposition text. The accuracy
/// metric names are not registered in the `prometheus` `Registry` (the tally is
/// a set of plain atomics read at scrape time), so appending them as exposition
/// text is valid — each name carries its own single `# HELP`/`# TYPE` block.
pub fn append_accuracy_metrics(buf: &mut Vec<u8>, snap: &crate::accuracy::AccuracyLiveSnapshot) {
    use std::fmt::Write as _;
    let mut s = String::new();
    let mut scalar = |name: &str, kind: &str, help: &str, value: String| {
        let _ = writeln!(s, "# HELP aiperf_mock_{name} {help}");
        let _ = writeln!(s, "# TYPE aiperf_mock_{name} {kind}");
        let _ = writeln!(s, "aiperf_mock_{name} {value}");
    };
    scalar(
        "accuracy_matched_total",
        "counter",
        "Requests matched to a dataset prompt and answered.",
        snap.matched.to_string(),
    );
    scalar(
        "accuracy_correct_total",
        "counter",
        "Matched requests answered correctly.",
        snap.correct.to_string(),
    );
    scalar(
        "accuracy_incorrect_total",
        "counter",
        "Matched requests answered incorrectly.",
        snap.incorrect.to_string(),
    );
    scalar(
        "accuracy_unmatched_total",
        "counter",
        "Accuracy-enabled requests whose prompt matched no dataset row.",
        snap.unmatched.to_string(),
    );
    scalar(
        "accuracy_adversarial_total",
        "counter",
        "Answered responses rendered as an adversarial parser-choke shape.",
        snap.adversarial.to_string(),
    );
    scalar(
        "accuracy_cot_total",
        "counter",
        "Answered responses rendered as chain-of-thought.",
        snap.cot.to_string(),
    );
    scalar(
        "accuracy_ratio",
        "gauge",
        "Live correct/matched accuracy for the run.",
        format!("{:.6}", snap.accuracy),
    );

    if !snap.tasks.is_empty() {
        let _ = writeln!(
            s,
            "# HELP aiperf_mock_accuracy_task_matched_total Per-task matched requests."
        );
        let _ = writeln!(s, "# TYPE aiperf_mock_accuracy_task_matched_total counter");
        for (task, t) in &snap.tasks {
            let _ = writeln!(
                s,
                "aiperf_mock_accuracy_task_matched_total{{task=\"{}\"}} {}",
                escape_label(task),
                t.matched
            );
        }
        let _ = writeln!(
            s,
            "# HELP aiperf_mock_accuracy_task_correct_total Per-task correct answers."
        );
        let _ = writeln!(s, "# TYPE aiperf_mock_accuracy_task_correct_total counter");
        for (task, t) in &snap.tasks {
            let _ = writeln!(
                s,
                "aiperf_mock_accuracy_task_correct_total{{task=\"{}\"}} {}",
                escape_label(task),
                t.correct
            );
        }
        let _ = writeln!(
            s,
            "# HELP aiperf_mock_accuracy_task_ratio Per-task live correct/matched accuracy."
        );
        let _ = writeln!(s, "# TYPE aiperf_mock_accuracy_task_ratio gauge");
        for (task, t) in &snap.tasks {
            let _ = writeln!(
                s,
                "aiperf_mock_accuracy_task_ratio{{task=\"{}\"}} {:.6}",
                escape_label(task),
                t.accuracy
            );
        }
    }
    buf.extend_from_slice(s.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn created_series_follow_each_counter_histogram_and_summary() {
        let mut body = br#"# HELP aiperf_mock_requests_total Total number of requests
# TYPE aiperf_mock_requests_total counter
aiperf_mock_requests_total{endpoint="/v1/chat/completions",method="POST",status="200"} 2
# HELP aiperf_mock_request_latency_seconds Request latency
# TYPE aiperf_mock_request_latency_seconds histogram
aiperf_mock_request_latency_seconds_bucket{endpoint="/x",le="0.1"} 1
aiperf_mock_request_latency_seconds_bucket{endpoint="/x",le="+Inf"} 2
aiperf_mock_request_latency_seconds_sum{endpoint="/x"} 0.5
aiperf_mock_request_latency_seconds_count{endpoint="/x"} 2
aiperf_mock_request_latency_seconds_bucket{endpoint="/y",le="0.1"} 0
aiperf_mock_request_latency_seconds_bucket{endpoint="/y",le="+Inf"} 1
aiperf_mock_request_latency_seconds_sum{endpoint="/y"} 0.2
aiperf_mock_request_latency_seconds_count{endpoint="/y"} 1
# HELP aiperf_mock_uptime_seconds Uptime
# TYPE aiperf_mock_uptime_seconds gauge
aiperf_mock_uptime_seconds 12.5
"#
        .to_vec();
        apply_prometheus_client_shape(&mut body, 1_793_049_381.750_337_1_f64);
        let text = String::from_utf8(body).unwrap();
        // Counter: `_created` block right after the family's samples, base
        // name without `_total`, one sample per series.
        assert!(
            text.contains(
                "aiperf_mock_requests_total{endpoint=\"/v1/chat/completions\",method=\"POST\",status=\"200\"} 2\n\
                 # HELP aiperf_mock_requests_created Total number of requests\n\
                 # TYPE aiperf_mock_requests_created gauge\n\
                 aiperf_mock_requests_created{endpoint=\"/v1/chat/completions\",method=\"POST\",status=\"200\"} 1793049381.7503371\n"
            ),
            "counter created block: {text}"
        );
        // Histogram: one created series per label set (le labels excluded),
        // buckets untouched.
        let created_lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("aiperf_mock_request_latency_seconds_created"))
            .collect();
        assert_eq!(
            created_lines,
            vec![
                "aiperf_mock_request_latency_seconds_created{endpoint=\"/x\"} 1793049381.7503371",
                "aiperf_mock_request_latency_seconds_created{endpoint=\"/y\"} 1793049381.7503371",
            ],
            "one created series per histogram label set: {text}"
        );
        assert!(text.contains("le=\"0.1\""), "buckets are kept: {text}");
        // Gauges get no created series.
        assert!(
            !text.contains("aiperf_mock_uptime_seconds_created"),
            "gauges carry no _created: {text}"
        );
    }

    #[test]
    fn summary_shaped_family_renders_like_the_pins_summary() {
        // The pin declares `aiperf_mock_tokens_per_request` as a Summary
        // (the oracle's metrics module): the exposition carries `_count`/`_sum`/
        // `_created` only — no `_bucket` samples, `summary` type.
        let mut body = br#"# HELP aiperf_mock_tokens_per_request Tokens per request
# TYPE aiperf_mock_tokens_per_request histogram
aiperf_mock_tokens_per_request_bucket{endpoint="/x",token_type="prompt",le="1"} 0
aiperf_mock_tokens_per_request_bucket{endpoint="/x",token_type="prompt",le="+Inf"} 2
aiperf_mock_tokens_per_request_sum{endpoint="/x",token_type="prompt"} 5
aiperf_mock_tokens_per_request_count{endpoint="/x",token_type="prompt"} 2
"#
        .to_vec();
        apply_prometheus_client_shape(&mut body, 1000.0_f64);
        let text = String::from_utf8(body).unwrap();
        assert!(
            text.contains("# TYPE aiperf_mock_tokens_per_request summary"),
            "histogram retagged as summary: {text}"
        );
        assert!(!text.contains("_bucket"), "buckets dropped: {text}");
        assert!(
            text.contains(
                "aiperf_mock_tokens_per_request_created{endpoint=\"/x\",token_type=\"prompt\"} 1000.0"
            ),
            "created series kept: {text}"
        );
    }

    #[test]
    fn empty_families_and_comments_pass_through() {
        let mut body = br#"# HELP aiperf_mock_errors_total Errors
# TYPE aiperf_mock_errors_total counter
# HELP aiperf_mock_uptime_seconds Uptime
# TYPE aiperf_mock_uptime_seconds gauge
aiperf_mock_uptime_seconds 3
"#
        .to_vec();
        apply_prometheus_client_shape(&mut body, 5.0_f64);
        let text = String::from_utf8(body).unwrap();
        // A counter with no series gets no dangling created block.
        assert!(
            !text.contains("aiperf_mock_errors_created"),
            "no series, no created block: {text}"
        );
        assert!(text.contains("aiperf_mock_uptime_seconds 3"));
    }

    #[test]
    fn all_metrics_build() {
        let m = AllMetrics::new().unwrap();
        m.aiperf
            .REQUESTS_TOTAL
            .with_label_values(&["/x", "POST", "200"])
            .inc();
        m.vllm.REQUEST_SUCCESS.inc();
        m.sglang.GEN_THROUGHPUT.set(42.0);
        m.trtllm.REQUEST_SUCCESS.inc();
        m.dynamo_frontend
            .REQUESTS
            .with_label_values(&["model"])
            .inc();
        let body = encode(&m.aiperf.registry);
        assert!(!body.is_empty());
        let text = String::from_utf8(body).unwrap();
        assert!(text.contains("aiperf_mock_requests_total"));
    }

    #[test]
    fn encode_vllm_emits_kv_cache() {
        let m = VllmMetrics::new().unwrap();
        m.KV_CACHE_USAGE.set(0.5);
        let body = encode(&m.registry);
        let text = String::from_utf8(body).unwrap();
        assert!(text.contains("vllm:kv_cache_usage_perc"));
        assert!(text.contains("0.5"));
    }

    #[test]
    fn to_openmetrics_strips_counter_total_and_appends_eof() {
        let m = AIPerfMockMetrics::new().unwrap();
        m.REQUESTS_TOTAL
            .with_label_values(&["/v1/chat/completions", "POST", "200"])
            .inc();
        let mut body = encode(&m.registry);
        // Classic exposition: counter family metadata carries the `_total`
        // suffix and there is no `# EOF` terminator.
        let classic = String::from_utf8(body.clone()).unwrap();
        assert!(classic.contains("# TYPE aiperf_mock_requests_total counter"));
        assert!(!classic.contains("# EOF"));

        to_openmetrics(&mut body);
        let om = String::from_utf8(body).unwrap();
        // OpenMetrics: suffix-less counter family in metadata, `_total` retained
        // on the sample line, and a trailing `# EOF`.
        assert!(om.contains("# TYPE aiperf_mock_requests counter"));
        assert!(!om.contains("# TYPE aiperf_mock_requests_total counter"));
        assert!(om.contains("aiperf_mock_requests_total{"));
        assert!(om.ends_with("# EOF\n"));
    }
}
