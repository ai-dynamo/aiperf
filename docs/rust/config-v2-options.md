---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Config v2 Options
---

# Config v2 Options

This file is generated from the canonical option declarations by `make generate-cli-docs`.
Do not edit it by hand; update the declarations and regenerate.

Every key also accepts its snake_case/camelCase twin. `[]` marks a list item; a CLI flag
or environment variable authors the same option. Only declared options appear below:
the hand-authored Config v2 keys outside the declaration grammar (`dataset`,
`dataset_streams`, `shadow_replay`, `agent`, `slos`, `agentx_fast`) have no rows here;
the schema (`aiperf-config.schema.json`) is their reference.

## `accuracy`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.accuracy.benchmark` | `benchmark` | `--accuracy-benchmark` |  | required |
| `benchmark.accuracy.enable_cot` | `enableCot`, `enable_cot` | `--accuracy-enable-cot` |  | default |
| `benchmark.accuracy.grader` | `grader` | `--accuracy-grader` |  | default |
| `benchmark.accuracy.grader_engine` | `graderEngine`, `grader_engine` | `--accuracy-grader-engine` |  | default |
| `benchmark.accuracy.n_shots` | `nShots`, `n_shots` | `--accuracy-n-shots` |  | default |
| `benchmark.accuracy.system_prompt` | `systemPrompt`, `system_prompt` | `--accuracy-system-prompt` |  | default |
| `benchmark.accuracy.tasks` | `tasks` | `--accuracy-tasks` |  | default |
| `benchmark.accuracy.verbose` | `verbose` | `--accuracy-verbose` |  | default |

## `artifacts`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.artifacts.auto_plot` | `auto_plot`, `autoPlot` | `--auto-plot` |  | default |
| `benchmark.artifacts.dir` | `dir` |  |  | default |
| `benchmark.artifacts.export_level` | `export_level`, `exportLevel` | `--export-level` |  | default |
| `benchmark.artifacts.plot_required` | `plot_required`, `plotRequired` | `--plot-required` |  | default |
| `benchmark.artifacts.prefix` | `prefix` | `--profile-export-prefix` |  | default |
| `benchmark.artifacts.records` | `records` |  |  | default |
| `benchmark.artifacts.show_trace_timing` | `show_trace_timing`, `showTraceTiming` | `--show-trace-timing` |  | default |
| `benchmark.artifacts.slice_duration` | `slice_duration`, `sliceDuration` |  |  | default |
| `benchmark.artifacts.summary` | `summary` |  |  | default |
| `benchmark.artifacts.trace` | `trace` | `--export-http-trace` |  | default |
| `benchmark.artifacts.user_files` | `user_files`, `userFiles` |  |  | default |

## `burst_phase_starts`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.burst_phase_starts` | `burst_phase_starts`, `burstPhaseStarts` | `--burst-phase-starts` |  | grouped default |

## `content_server`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.content_server` | `content_server`, `contentServer` |  |  | default |
| `benchmark.content_server.content_dir` | `content_dir`, `contentDir` |  |  | default |
| `benchmark.content_server.enabled` | `enabled` |  |  | default |
| `benchmark.content_server.host` | `host` |  |  | default |
| `benchmark.content_server.max_tracked_records` | `max_tracked_records`, `maxTrackedRecords` |  |  | default |
| `benchmark.content_server.port` | `port` |  |  | default |

## `datasets[]`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.datasets[].audio` | `audio` |  |  | derived |
| `benchmark.datasets[].audio_batch_size` | `audio_batch_size`, `audioBatchSize` |  |  | derived |
| `benchmark.datasets[].block_size` | `block_size`, `blockSize` |  |  | derived |
| `benchmark.datasets[].cache_bust` | `cache_bust`, `cacheBust` |  |  | derived |
| `benchmark.datasets[].context_mode` | `context_mode`, `contextMode` |  |  | derived |
| `benchmark.datasets[].dataset` | `dataset` |  |  | derived |
| `benchmark.datasets[].end_conversation_on_truncation` | `end_conversation_on_truncation`, `endConversationOnTruncation` | `--end-conversation-on-truncation` |  | derived |
| `benchmark.datasets[].entries` | `entries` |  |  | derived |
| `benchmark.datasets[].filters` | `filters` |  |  | derived |
| `benchmark.datasets[].force_min_tokens` | `force_min_tokens`, `forceMinTokens` | `--force-min-tokens` |  | derived |
| `benchmark.datasets[].format` | `format` |  |  | derived |
| `benchmark.datasets[].graph` | `graph` |  |  | derived |
| `benchmark.datasets[].hf_mooncake_dataset` | `hf_mooncake_dataset`, `hfMooncakeDataset` |  |  | derived |
| `benchmark.datasets[].hf_mooncake_split` | `hf_mooncake_split`, `hfMooncakeSplit` |  |  | derived |
| `benchmark.datasets[].hf_subset` | `hf_subset`, `hfSubset` |  |  | derived |
| `benchmark.datasets[].hf_weka_dataset` | `hf_weka_dataset`, `hfWekaDataset` |  |  | derived |
| `benchmark.datasets[].ignore_trace_delays` | `ignore_trace_delays`, `ignoreTraceDelays` | `--ignore-trace-delays` |  | derived |
| `benchmark.datasets[].image_batch_size` | `image_batch_size`, `imageBatchSize` |  |  | derived |
| `benchmark.datasets[].images` | `images` |  |  | derived |
| `benchmark.datasets[].inter_turn_delay_cap_seconds` | `inter_turn_delay_cap_seconds`, `interTurnDelayCapSeconds` | `--inter-turn-delay-cap-seconds` |  | derived |
| `benchmark.datasets[].isl` | `isl` |  |  | derived |
| `benchmark.datasets[].max_idle_gap_cap_seconds` | `max_idle_gap_cap_seconds`, `maxIdleGapCapSeconds` | `--max-idle-gap-cap-seconds` |  | derived |
| `benchmark.datasets[].mooncake_trace_to_hf_mapping` | `mooncake_trace_to_hf_mapping`, `mooncakeTraceToHfMapping` |  |  | derived |
| `benchmark.datasets[].name` | `name` |  |  | derived |
| `benchmark.datasets[].omit_kv_hints` | `omit_kv_hints`, `omitKvHints` | `--omit-kv-hints` |  | derived |
| `benchmark.datasets[].open_loop_replay` | `open_loop_replay`, `openLoopReplay` | `--open-loop-replay` |  | derived |
| `benchmark.datasets[].open_loop_strict` | `open_loop_strict`, `openLoopStrict` | `--open-loop-strict` |  | derived |
| `benchmark.datasets[].options` | `options` |  |  | derived |
| `benchmark.datasets[].osl` | `osl` |  |  | derived |
| `benchmark.datasets[].path` | `path` |  |  | derived |
| `benchmark.datasets[].prefetch_media_urls` | `prefetch_media_urls`, `prefetchMediaUrls` | `--prefetch-media-urls` |  | derived |
| `benchmark.datasets[].prefix_prompts` | `prefix_prompts`, `prefixPrompts` |  |  | derived |
| `benchmark.datasets[].prompt_batch_size` | `prompt_batch_size`, `promptBatchSize` |  |  | derived |
| `benchmark.datasets[].prompts` | `prompts` |  |  | derived |
| `benchmark.datasets[].random_seed` | `randomSeed`, `random_seed` |  |  | derived |
| `benchmark.datasets[].records` | `records` |  |  | derived |
| `benchmark.datasets[].replay_speedup` | `replay_speedup`, `replaySpeedup` | `--replay-speedup` |  | derived |
| `benchmark.datasets[].sampling` | `sampling` |  |  | derived |
| `benchmark.datasets[].source` | `source` |  |  | derived |
| `benchmark.datasets[].synthesis` | `synthesis` |  |  | derived |
| `benchmark.datasets[].system_prompt` | `system_prompt`, `systemPrompt` | `--system-prompt` |  | derived |
| `benchmark.datasets[].system_prompt_file` | `system_prompt_file`, `systemPromptFile` | `--system-prompt-file` |  | derived |
| `benchmark.datasets[].trace_session_sample_ratio` | `trace_session_sample_ratio`, `traceSessionSampleRatio` | `--trace-session-sample-ratio` |  | derived |
| `benchmark.datasets[].turn_delay_ms` | `turn_delay_ms`, `turnDelay`, `turn_delay`, `turnDelayMs` |  |  | derived |
| `benchmark.datasets[].turn_delay_ratio` | `turn_delay_ratio`, `turnDelayRatio` |  |  | derived |
| `benchmark.datasets[].turns` | `turns` |  |  | derived |
| `benchmark.datasets[].type` | `type` |  |  | derived |
| `benchmark.datasets[].video` | `video` |  |  | derived |
| `benchmark.datasets[].video_batch_size` | `video_batch_size`, `videoBatchSize` |  |  | derived |
| `benchmark.datasets[].weka_nested_timestamp_basis` | `weka_nested_timestamp_basis`, `wekaNestedTimestampBasis` | `--weka-nested-timestamp-basis` |  | derived |

## `endpoint`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.endpoint.allow_empty_content` | `allow_empty_content`, `allowEmptyContent` | `--allow-empty-content` |  | default |
| `benchmark.endpoint.api_key` | `apiKey`, `api_key` | `--api-key` |  | default |
| `benchmark.endpoint.auth_type` | `auth_type`, `authType` | `--auth-type` |  | default |
| `benchmark.endpoint.aws_profile` | `aws_profile`, `awsProfile` | `--aws-profile` |  | default |
| `benchmark.endpoint.aws_region` | `aws_region`, `awsRegion` | `--aws-region` |  | default |
| `benchmark.endpoint.aws_service` | `aws_service`, `awsService` | `--aws-service` |  | default |
| `benchmark.endpoint.connect_retry_backoff_seconds` | `connect_retry_backoff_seconds`, `connectRetryBackoffSeconds` |  |  | default |
| `benchmark.endpoint.connection_limit` | `connection_limit`, `connectionLimit` |  |  | default |
| `benchmark.endpoint.connection_reuse` | `connection_reuse`, `connectionReuse` | `--connection-reuse-strategy` | `AIPERF_ENDPOINT__CONNECTION_REUSE` | default |
| `benchmark.endpoint.download_video_content` | `downloadVideoContent`, `download_video_content` | `--download-video-content` |  | default |
| `benchmark.endpoint.dry_run` | `dryRun`, `dry_run` |  |  | grouped default |
| `benchmark.endpoint.dry_run.clock` | `dryRun.clock` |  |  | grouped default |
| `benchmark.endpoint.dry_run.itl_concurrency_lin_ms` | `dryRun.itlConcurrencyLinMs`, `itl_concurrency_lin_ms` |  |  | grouped default |
| `benchmark.endpoint.dry_run.itl_jitter_cv` | `dryRun.itlJitterCv`, `itl_jitter_cv` |  |  | grouped default |
| `benchmark.endpoint.dry_run.itl_ms` | `dryRun.itlMs`, `itl_ms` |  |  | grouped default |
| `benchmark.endpoint.dry_run.itl_per_osl_token_ms` | `dryRun.itlPerOslTokenMs`, `itl_per_osl_token_ms` |  |  | grouped default |
| `benchmark.endpoint.dry_run.kv_utilization` | `dryRun.kvUtilization`, `kv_utilization` |  |  | grouped default |
| `benchmark.endpoint.dry_run.latency_model` | `dryRun.latencyModel`, `latency_model` |  |  | grouped default |
| `benchmark.endpoint.dry_run.seed` | `dryRun.seed` |  |  | grouped default |
| `benchmark.endpoint.dry_run.ttft_concurrency_quad_ms` | `dryRun.ttftConcurrencyQuadMs`, `ttft_concurrency_quad_ms` |  |  | grouped default |
| `benchmark.endpoint.dry_run.ttft_jitter_cv` | `dryRun.ttftJitterCv`, `ttft_jitter_cv` |  |  | grouped default |
| `benchmark.endpoint.dry_run.ttft_ms` | `dryRun.ttftMs`, `ttft_ms` |  |  | grouped default |
| `benchmark.endpoint.dry_run.ttft_per_isl_token_ms` | `dryRun.ttftPerIslTokenMs`, `ttft_per_isl_token_ms` |  |  | grouped default |
| `benchmark.endpoint.http2` | `http2` |  |  | default |
| `benchmark.endpoint.keepalive_timeout` | `keepalive_timeout`, `keepaliveTimeout` |  |  | default |
| `benchmark.endpoint.max_connect_retries` | `max_connect_retries`, `maxConnectRetries` |  |  | default |
| `benchmark.endpoint.max_response_body_bytes` | `maxResponseBodyBytes`, `max_response_body_bytes` |  |  | default |
| `benchmark.endpoint.path` | `path` | `--custom-endpoint` |  | default |
| `benchmark.endpoint.per_chunk_usage` | `per_chunk_usage`, `perChunkUsage` | `--per-chunk-usage` |  | default |
| `benchmark.endpoint.polling_interval_seconds` | `pollingIntervalSeconds`, `polling_interval_seconds` |  |  | default |
| `benchmark.endpoint.proxy` | `proxy` |  |  | default |
| `benchmark.endpoint.proxy_from_env` | `proxy_from_env`, `proxyFromEnv` |  | `AIPERF_HTTP_TRUST_ENV` | default |
| `benchmark.endpoint.read_idle_timeout` | `readIdleTimeout`, `read_idle_timeout` | `--read-idle-timeout-seconds` |  | default |
| `benchmark.endpoint.readiness_path` | `readinessPath`, `readiness_path` |  |  | default |
| `benchmark.endpoint.request_content_type` | `request_content_type`, `requestContentType` | `--request-content-type` |  | default |
| `benchmark.endpoint.reset_kv_cache` | `resetKvCache`, `reset_kv_cache` | `--reset-kv-cache` |  | grouped default |
| `benchmark.endpoint.reset_kv_cache.max_retry_seconds` | `resetKvCache.maxRetrySeconds`, `max_retry_seconds` |  |  | grouped default |
| `benchmark.endpoint.reset_kv_cache.path` | `resetKvCache.path` | `--reset-kv-cache-path` |  | grouped default |
| `benchmark.endpoint.reset_kv_cache.timeout_seconds` | `resetKvCache.timeoutSeconds`, `timeout_seconds` | `--reset-kv-cache-timeout-seconds` |  | grouped default |
| `benchmark.endpoint.sagemaker` | `sagemaker` |  |  | grouped default |
| `benchmark.endpoint.sagemaker.endpoint_name` | `sagemaker.endpointName`, `endpoint_name` |  |  | grouped default |
| `benchmark.endpoint.sagemaker.inference_component_name` | `sagemaker.inferenceComponentName`, `inference_component_name` |  |  | grouped default |
| `benchmark.endpoint.sagemaker.target_model` | `sagemaker.targetModel`, `target_model` |  |  | grouped default |
| `benchmark.endpoint.sagemaker.target_variant` | `sagemaker.targetVariant`, `target_variant` |  |  | grouped default |
| `benchmark.endpoint.server_profiler` | `serverProfiler`, `server_profiler` | `--server-profiler` |  | grouped default |
| `benchmark.endpoint.server_profiler.start_body` | `serverProfiler.startBody`, `start_body` | `--server-profiler-start-body` |  | grouped default |
| `benchmark.endpoint.server_profiler.start_path` | `serverProfiler.startPath`, `start_path` | `--server-profiler-start-path` |  | grouped default |
| `benchmark.endpoint.server_profiler.stop_path` | `serverProfiler.stopPath`, `stop_path` | `--server-profiler-stop-path` |  | grouped default |
| `benchmark.endpoint.server_profiler.timeout_seconds` | `serverProfiler.timeoutSeconds`, `timeout_seconds` | `--server-profiler-timeout-seconds` |  | grouped default |
| `benchmark.endpoint.server_profiler.urls` | `serverProfiler.urls` | `--server-profiler-url` |  | grouped default |
| `benchmark.endpoint.session_header` | `session_header`, `sessionHeader` | `--session-header` |  | default |
| `benchmark.endpoint.ssl_ca_bundle_path` | `ssl_ca_bundle_path`, `sslCaBundlePath` |  |  | default |
| `benchmark.endpoint.ssl_client_cert_path` | `ssl_client_cert_path`, `sslClientCertPath` |  |  | default |
| `benchmark.endpoint.ssl_client_key_path` | `ssl_client_key_path`, `sslClientKeyPath` |  |  | default |
| `benchmark.endpoint.ssl_verify` | `ssl_verify`, `sslVerify` |  | `AIPERF_HTTP_SSL_VERIFY` | default |
| `benchmark.endpoint.streaming` | `streaming` | `--streaming` | `AIPERF_ENDPOINT__STREAMING` | default |
| `benchmark.endpoint.template` | `template` |  |  | grouped default |
| `benchmark.endpoint.template.body` | `template.body` |  |  | required |
| `benchmark.endpoint.template.response_field` | `template.responseField`, `response_field` |  |  | default |
| `benchmark.endpoint.timeout` | `timeout` | `--request-timeout-seconds` |  | default |
| `benchmark.endpoint.transport` | `transport` |  |  | default |
| `benchmark.endpoint.type` | `type` | `--endpoint-type` |  | default |
| `benchmark.endpoint.uds_path` | `uds_path`, `udsPath` |  |  | default |
| `benchmark.endpoint.url` | `url` | `--url` |  | grouped default |
| `benchmark.endpoint.url_strategy` | `url_strategy`, `urlStrategy` | `--url-strategy` |  | default |
| `benchmark.endpoint.urls` | `urls` |  |  | default |
| `benchmark.endpoint.use_legacy_max_tokens` | `use_legacy_max_tokens`, `useLegacyMaxTokens` | `--use-legacy-max-tokens` |  | default |
| `benchmark.endpoint.use_server_token_count` | `use_server_token_count`, `useServerTokenCount` | `--use-server-token-count` |  | default |
| `benchmark.endpoint.uuid_and_strip` | `uuid_and_strip`, `uuidAndStrip` | `--uuid-and-strip` |  | default |
| `benchmark.endpoint.wait_for_model_interval` | `waitForModelInterval`, `wait_for_model_interval` | `--wait-for-model-interval` |  | default |
| `benchmark.endpoint.wait_for_model_mode` | `waitForModelMode`, `wait_for_model_mode` | `--wait-for-model-mode` |  | default |
| `benchmark.endpoint.wait_for_model_timeout` | `waitForModelTimeout`, `wait_for_model_timeout` | `--wait-for-model-timeout` | `AIPERF_ENDPOINT__WAIT_FOR_MODEL_TIMEOUT` | default |

## `finite_replay`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.finite_replay` | `finite_replay`, `finiteReplay` | `--finite-replay` |  | grouped default |

## `gpu_telemetry`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.gpu_telemetry` | `gpu_telemetry`, `gpuTelemetry` |  |  | grouped default |
| `benchmark.gpu_telemetry.collector` | `gpu_telemetry.collector` |  |  | default |
| `benchmark.gpu_telemetry.enabled` | `gpu_telemetry.enabled` |  |  | default |
| `benchmark.gpu_telemetry.metrics_file` | `gpu_telemetry.metrics_file`, `metricsFile` |  |  | default |
| `benchmark.gpu_telemetry.mode` | `gpu_telemetry.mode` |  |  | default |
| `benchmark.gpu_telemetry.urls` | `gpu_telemetry.urls` |  |  | default |

## `ignore_trace_delays`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.ignore_trace_delays` | `ignore_trace_delays`, `ignoreTraceDelays` |  |  | default |

## `logging`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.logging` | `logging` |  |  | grouped default |
| `benchmark.logging.level` | `logging.level` |  |  | default |

## `metadata`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.metadata` | `metadata` |  |  | grouped default |
| `benchmark.metadata.endpoint_placement` | `metadata.endpoint_placement`, `endpointPlacement` |  |  | default |
| `benchmark.metadata.hardware` | `metadata.hardware` |  |  | grouped default |

## `metrics`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.metrics.osl_mismatch_max_tokens` | `oslMismatchMaxTokens`, `osl_mismatch_max_tokens` | `--osl-mismatch-max-tokens` | `AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD` | default |
| `benchmark.metrics.osl_mismatch_threshold_pct` | `oslMismatchThresholdPct`, `osl_mismatch_threshold_pct` | `--osl-mismatch-threshold-pct` | `AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD` | default |
| `benchmark.metrics.sketch` | `sketch` | `--sketch-metrics` |  | default |
| `benchmark.metrics.steady_state.enabled` | `steadyState.enabled` | `--steady-state` |  | grouped default |
| `benchmark.metrics.steady_state.fraction` | `steadyState.fraction` |  |  | grouped default |
| `benchmark.metrics.steady_state.hybrid_latency` | `steadyState.hybridLatency`, `hybrid_latency` |  |  | grouped default |
| `benchmark.metrics.usage_diff_threshold_pct` | `usageDiffThresholdPct`, `usage_diff_threshold_pct` | `--usage-diff-threshold-pct` | `AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD` | default |

## `mlflow`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.mlflow.artifact_globs` | `artifactGlobs`, `artifact_globs` | `--mlflow-artifact-glob` |  | default |
| `benchmark.mlflow.experiment` | `experiment` | `--mlflow-experiment` |  | default |
| `benchmark.mlflow.parent_run_id` | `parentRunId`, `parent_run_id` | `--mlflow-parent-run-id` |  | default |
| `benchmark.mlflow.run_name` | `runName`, `run_name` | `--mlflow-run-name` |  | default |
| `benchmark.mlflow.tracking_uri` | `trackingUri`, `tracking_uri` | `--mlflow-tracking-uri` |  | default |

## `model`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.model` | `model` | `--model` |  | default |

## `models`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.models` | `models` | `--model-names` |  | default |

## `network_latency`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.network_latency` | `network_latency`, `networkLatency` |  |  | default |

## `otel`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.otel.buffer_capacity` | `bufferCapacity`, `buffer_capacity` | `--otel-buffer-capacity` |  | default |
| `benchmark.otel.flush_interval_seconds` | `flushIntervalSeconds`, `flush_interval_seconds` | `--otel-flush-interval-seconds` |  | default |
| `benchmark.otel.gen_ai_provider` | `genAiProvider`, `gen_ai_provider` | `--gen-ai-provider` |  | default |
| `benchmark.otel.max_batch_records` | `maxBatchRecords`, `max_batch_records` | `--otel-max-batch-records` |  | default |
| `benchmark.otel.metrics_url` | `metricsUrl`, `metrics_url` | `--otel-url` |  | required |
| `benchmark.otel.stream_metrics_enabled` | `streamMetricsEnabled`, `stream_metrics_enabled` | `--stream` |  | default |
| `benchmark.otel.stream_timing_enabled` | `streamTimingEnabled`, `stream_timing_enabled` |  |  | default |

## `phases[]`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.phases[].adaptive_scale` | `adaptive_scale`, `adaptiveScale` |  |  | derived |
| `benchmark.phases[].agentic_cache_warmup_duration` | `agentic_cache_warmup_duration`, `agenticCacheWarmupDuration` | `--agentic-cache-warmup-duration` |  | derived |
| `benchmark.phases[].agentic_warmup_grace_period` | `agentic_warmup_grace_period`, `agenticWarmupGracePeriod` | `--agentic-warmup-grace-period` |  | derived |
| `benchmark.phases[].auto_offset` | `auto_offset`, `autoOffset` | `--fixed-schedule-auto-offset` |  | derived |
| `benchmark.phases[].burst_phase_starts` | `burst_phase_starts`, `burstPhaseStarts` |  |  | derived |
| `benchmark.phases[].cancellation` | `cancellation` |  |  | derived |
| `benchmark.phases[].cluster_size` | `cluster_size`, `clusterSize` | `--arrival-cluster-size`, `--warmup-arrival-cluster-size` |  | derived |
| `benchmark.phases[].cluster_span` | `cluster_span`, `clusterSpan` | `--arrival-cluster-span`, `--warmup-arrival-cluster-span` |  | derived |
| `benchmark.phases[].concurrency` | `concurrency` | `--concurrency`, `--warmup-concurrency` |  | derived |
| `benchmark.phases[].concurrency_ramp` | `concurrency_ramp`, `concurrencyRamp` | `--warmup-concurrency-ramp-duration`, `--concurrency-ramp-duration` |  | derived |
| `benchmark.phases[].duration` | `duration` | `--warmup-duration`, `--benchmark-duration` |  | derived |
| `benchmark.phases[].end_offset` | `end_offset`, `endOffset` | `--fixed-schedule-end-offset` |  | derived |
| `benchmark.phases[].exclude_from_results` | `exclude_from_results`, `excludeFromResults` |  |  | derived |
| `benchmark.phases[].failed_request_threshold` | `failed_request_threshold`, `failedRequestThreshold` | `--failed-request-threshold` |  | derived |
| `benchmark.phases[].finite_replay` | `finite_replay`, `finiteReplay` |  |  | derived |
| `benchmark.phases[].grace_period` | `grace_period`, `gracePeriod` | `--warmup-grace-period`, `--benchmark-grace-period` |  | derived |
| `benchmark.phases[].intensity_interval` | `intensity_interval`, `intensityInterval` | `--arrival-intensity-interval`, `--warmup-arrival-intensity-interval` |  | derived |
| `benchmark.phases[].intensity_shape` | `intensity_shape`, `intensityShape` | `--arrival-intensity-shape`, `--warmup-arrival-intensity-shape` |  | derived |
| `benchmark.phases[].kind` | `kind` |  |  | derived |
| `benchmark.phases[].name` | `name` |  |  | derived |
| `benchmark.phases[].prefill_concurrency` | `prefill_concurrency`, `prefillConcurrency` | `--warmup-prefill-concurrency`, `--prefill-concurrency` |  | derived |
| `benchmark.phases[].prefill_ramp` | `prefill_ramp`, `prefillRamp` | `--warmup-prefill-concurrency-ramp-duration`, `--prefill-concurrency-ramp-duration` |  | derived |
| `benchmark.phases[].rate` | `rate` | `--warmup-request-rate`, `--request-rate` |  | derived |
| `benchmark.phases[].rate_ramp` | `rate_ramp`, `rateRamp` | `--warmup-request-rate-ramp-duration`, `--request-rate-ramp-duration` |  | derived |
| `benchmark.phases[].rate_series` | `rate_series`, `rateSeries` | `--request-rate-series` |  | derived |
| `benchmark.phases[].requests` | `requests` | `--request-count`, `--warmup-request-count` |  | derived |
| `benchmark.phases[].seamless` | `seamless` |  |  | derived |
| `benchmark.phases[].sessions` | `sessions` | `--num-warmup-sessions`, `--num-conversations` |  | derived |
| `benchmark.phases[].sla` | `sla` |  |  | derived |
| `benchmark.phases[].smoothness` | `smoothness` | `--arrival-smoothness` |  | derived |
| `benchmark.phases[].start_offset` | `start_offset`, `startOffset` | `--fixed-schedule-start-offset` |  | derived |
| `benchmark.phases[].system_idle_gap_cap_seconds` | `system_idle_gap_cap_seconds`, `systemIdleGapCapSeconds` |  |  | derived |
| `benchmark.phases[].timing_mode` | `timing_mode`, `timingMode` |  |  | derived |
| `benchmark.phases[].trajectory_start_max_ratio` | `trajectory_start_max_ratio`, `trajectoryStartMaxRatio` |  |  | derived |
| `benchmark.phases[].trajectory_start_min_ratio` | `trajectory_start_min_ratio`, `trajectoryStartMinRatio` |  |  | derived |
| `benchmark.phases[].type` | `type` |  |  | default |
| `benchmark.phases[].users` | `users` | `--num-users` |  | derived |
| `benchmark.phases[].warmup_requests_per_lane` | `warmup_requests_per_lane`, `warmupRequestsPerLane` | `--warmup-requests-per-lane` |  | derived |

## `replay_engine`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.replay_engine` | `replay_engine`, `replayEngine` | `--replay-engine` |  | default |

## `scenario`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.scenario` | `scenario` | `--scenario` |  | default |

## `server_metrics`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.server_metrics.formats` | `formats` | `--server-metrics-formats` |  | default |
| `benchmark.server_metrics.urls` | `urls` | `--server-metrics` |  | default |

## `tokenizer`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.tokenizer` | `tokenizer` |  |  | default |

## `trajectory_start_max_ratio`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.trajectory_start_max_ratio` | `trajectory_start_max_ratio`, `trajectoryStartMaxRatio` | `--trajectory-start-max-ratio` |  | grouped default |

## `trajectory_start_min_ratio`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.trajectory_start_min_ratio` | `trajectory_start_min_ratio`, `trajectoryStartMinRatio` | `--trajectory-start-min-ratio` |  | grouped default |

## `transport`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.transport` | `transport` |  |  | default |

## `unsafe_override`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.unsafe_override` | `unsafe_override`, `unsafeOverride` | `--unsafe-override` |  | default |

## `wandb`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `benchmark.wandb.entity` | `entity` | `--wandb-entity` |  | default |
| `benchmark.wandb.online` | `online` | `--wandb-online` |  | default |
| `benchmark.wandb.project` | `project` | `--wandb-project` |  | default |
| `benchmark.wandb.run_name` | `runName`, `run_name` | `--wandb-run-name` |  | default |
| `benchmark.wandb.sync_url` | `syncUrl`, `sync_url` | `--wandb-sync-url` |  | default |
| `benchmark.wandb.tags` | `tags` | `--wandb-tag` |  | default |

## `multi_run`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `multi_run.confidence_level` | `confidenceLevel`, `confidence_level` | `--confidence-level` |  | default |
| `multi_run.convergence.metric` | `convergence.metric` | `--convergence-metric` |  | required |
| `multi_run.convergence.min_runs` | `convergence.minRuns`, `min_runs` |  |  | grouped default |
| `multi_run.convergence.mode` | `convergence.mode` | `--convergence-mode` |  | grouped default |
| `multi_run.convergence.stat` | `convergence.stat` | `--convergence-stat` |  | grouped default |
| `multi_run.convergence.threshold` | `convergence.threshold` | `--convergence-threshold` |  | grouped default |
| `multi_run.cooldown_seconds` | `cooldownSeconds`, `cooldown_seconds` | `--profile-run-cooldown-seconds` |  | default |
| `multi_run.disable_warmup_after_first` | `disableWarmupAfterFirst`, `disable_warmup_after_first` | `--profile-run-disable-warmup-after-first` |  | default |
| `multi_run.num_runs` | `numRuns`, `num_runs` | `--num-profile-runs` |  | default |
| `multi_run.set_consistent_seed` | `setConsistentSeed`, `set_consistent_seed` | `--set-consistent-seed` |  | default |
| `multi_run.vary_seed_per_trial` | `varySeedPerTrial`, `vary_seed_per_trial` | `--vary-seed-per-trial` |  | default |

## `random_seed`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `random_seed` | `randomSeed`, `random_seed` | `--random-seed` | `AIPERF_RANDOM_SEED` | grouped default |

## `runtime`

| Option | Keys | CLI | Env | When omitted |
| --- | --- | --- | --- | --- |
| `runtime.api_host` | `api_host`, `apiHost` | `--api-host` | `AIPERF_API_SERVER_HOST` | default |
| `runtime.api_port` | `api_port`, `apiPort` | `--api-port` | `AIPERF_API_SERVER_PORT` | default |
| `runtime.dispatch` | `dispatch` | `--dispatch` |  | default |
| `runtime.prepared_corpus_base_url` | `prepared_corpus_base_url`, `preparedCorpusBaseUrl` |  |  | default |
| `runtime.stats_interval` | `stats_interval`, `statsInterval` | `--stats-interval` | `AIPERF_UI_REALTIME_METRICS_INTERVAL` | default |
| `runtime.ui` | `ui` | `--ui` |  | default |
| `runtime.worker_groups` | `worker_groups`, `workerGroups` | `--worker-groups` |  | default |
| `runtime.workers` | `workers` | `--workers-max` |  | default |
| `runtime.workers_min` | `workers_min`, `workersMin` |  |  | default |
