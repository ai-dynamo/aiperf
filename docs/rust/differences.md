---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Differences from the Python Guides
---

# Differences from the Python Guides

Most guides on this site describe the Python version of AIPerf and also apply to
the native build. This page lists the known places where the native build
behaves differently from a guide that has no native version. The generated
[Command Line Options](cli-options.md) and [Config v2 Options](config-v2-options.md)
references are authoritative for native flags and keys.

## Command line and configuration

- **Request concurrency.** The native binary does not accept `--request-concurrency`,
  `--warmup-request-concurrency`, or the `request_concurrency` phase key. Use
  `--prefill-concurrency` and `--warmup-prefill-concurrency`.
  Affects [Prefill Concurrency](../tutorials/prefill-concurrency.md),
  [Warmup](../tutorials/warmup.md) and [YAML Config](../tutorials/yaml-config.md).
- **Continuation dispatch.** `--continuation-dispatch` and `continuation_dispatch`
  are not native options. Affects [Multi-Turn Conversations](../tutorials/multi-turn.md).
- **Trace replay engine.** Weka traces select a replay engine with
  `--replay-engine trajectory|graph`; `--agentic-replay-lifecycle` is not a native
  option. See the native [Weka trace guide](tutorials/weka-trace.md). Affects
  [Trace Replay](../benchmark-modes/trace-replay.md).
- **Dataset wrap.** `--no-allow-dataset-wrap` is rejected for `single_turn`,
  `multi_turn` and `random_pool` datasets before any request is sent. Affects the
  [Custom Dataset Guide](../tutorials/custom-dataset.md).
- **Service options.** `--record-processors` and `--record-processor-service-count`
  are accepted and ignored. `--zmq-host` and `--zmq-ipc-path` are not native options.
  Affects the [GenAI-Perf comparison](../genai-perf-feature-comparison.md).
- **Server metrics.** There is no `--server-metrics-header` option or
  `server_metrics.headers` key, and `server_metrics.discovery.timeout_seconds` is
  rejected. Affects [Server Metrics](../server-metrics/server-metrics.md).
- **Config expansion.** `aiperf config expand` on an `adaptive_search` sweep reports
  that adaptive search has no static expansion and exits with code 2. Affects
  [Adaptive Search](../tutorials/adaptive-search.md).
- **Kubernetes previews.** `aiperf kube profile` and `aiperf kube sweep` preview
  manifests with `--manifest-dry-run`. `aiperf kube sweep` has no `--total-workers`
  option; set `benchmark.runtime.workers` in the config. Affects
  [Kubernetes Getting Started](../kubernetes/getting-started.md).

## Datasets

- **Fixed schedule.** Mooncake-style rows carry exact request text in `text_input`.
  Affects [Fixed Schedule](../tutorials/fixed-schedule.md).
- **Synthetic media defaults.** When no value is set, synthetic video clips are
  1.0 s long, synthetic images are 512 x 512 px, and synthetic audio is 10.0 s long.
  Affects [Synthetic Dataset Generation](../tutorials/synthetic-dataset.md) and
  [Synthetic Video](../tutorials/synthetic-video.md).
- **DAG datasets.** A `dag_jsonl` run has no per-root default for
  `--num-conversations`; pass one conversation per root for a complete run. DAG
  turns accept an optional per-turn `timestamp` in milliseconds, which a
  `--fixed-schedule` profiling phase replays. `aiperf graph validate`, `explain` and
  `visualize` inspect a DAG file without contacting an endpoint. Affects
  [DAG Benchmarks](../benchmark-modes/dag.md).
- **BurstGPT.** Request token counts must fit an unsigned 64-bit integer and
  response token counts an unsigned 32-bit integer. A trace with no valid rows
  fails after the skip summary. Affects [BurstGPT Traces](../tutorials/burst-gpt-trace.md).
- **Dataset timeouts.** `AIPERF_DATASET_CONFIGURATION_TIMEOUT` and
  `AIPERF_SERVICE_PROFILE_CONFIGURE_TIMEOUT` are validated but do not bound dataset
  preparation, so a first ShareGPT download needs no timeout change. Affects
  [ShareGPT](../tutorials/sharegpt.md) and [AgentX MVP](../tutorials/agentx-mvp.md).
- **Public datasets.** The native catalog also includes `agentperf_v2`; see
  [AgentPerf v2](tutorials/agentperf-v2.md).

## Endpoints and tokenizers

- **Cache-bust markers.** RID targets give each session its own marker, so warmup
  primes profiling only where a session's marker carries across the phase boundary
  (`agentic_replay`, or `fixed_schedule` in both phases on the ordinary scheduled
  path); sampled modes start profiling with new markers. `--cache-bust-media-uuids`
  also suffixes media `uuid`s. See the native [Cache-Bust Targets](reference/cache-bust.md)
  page. Affects the [Cache-Bust Targets](../reference/cache-bust.md) guide.
- **Mooncake live tool calls.** Live assistant-response tool-call remapping supports
  the Chat endpoint only; other endpoints refuse the session before dispatch.
  Affects [Conversation Context Mode](../reference/conversation-context-mode.md).
- **Anthropic DAG replay.** DAG and fork replay sends the parent's assistant turn as
  plain response text, not the structured thinking, text and tool-use content array.
  Affects the [Anthropic Messages guide](../tutorials/anthropic-messages-endpoint.md).
- **Control hooks.** With a `grpc://` or `grpcs://` inference URL, control hooks need
  explicit HTTP(S) `server_profiler.urls`. KV-cache reset uses the inference URLs, so
  it requires HTTP(S) inference URLs. Affects
  [Benchmark Control Hooks](../tutorials/benchmark-control-hooks.md).
- **Interactive chat TLS.** `aiperf chat` verifies TLS against the platform trust
  store. `SSL_CERT_FILE` or `SSL_CERT_DIR` replace that store, and
  `AIPERF_HTTP_SSL_VERIFY=false` disables verification with a one-time warning.
  Affects [Interactive Chat](../tutorials/interactive-chat.md).
- **Tokenizers.** The `builtin` tokenizer ships inside the binary and never downloads
  data. Hugging Face tokenizers are cached under
  `${AIPERF_CACHE_DIR:-.cache/aiperf}/tokenizers-rust`. Only a full 40-character
  commit revision loads from cache with no network call. A local `--tokenizer` path
  must be a directory, not a bare `tokenizer.json`. Affects
  [Tokenizer Auto-Detection](../reference/tokenizer-auto-detection.md).

## Outputs

- **Profile export JSON.** `profile_export_aiperf.json` also carries top-level
  `accuracy` and `steady_state` objects. Affects the
  [JSON Export Schema](../reference/json-export-schema.md).
- **Parquet.** Parquet exports use Zstd compression and do not carry the
  `aiperf.python_version` or `aiperf.pyarrow_version` footer keys. Affects the
  [Server Metrics Parquet Schema](../server-metrics/server-metrics-parquet-schema.md).
- **Sweep aggregates.** Re-running a sweep moves the aggregate directories it will
  rewrite into `<base>/.aiperf-history/run-NNNN/` before trials start. When a metric's
  running mean overflows, `mean`, `std`, `cv`, `ci_low` and `ci_high` are `null` while
  finite `min` and `max` are kept. Affects [Sweep Aggregates](../api/sweep-aggregates.md).
- **Search history.** `non_monotonic_warning` is derived for any single-dimension
  search, whatever the planner. A local adaptive search resumes from its journal and
  re-measures the interrupted point. Affects [Search History](../api/search-history.md).
- **Dashboard with multi-run.** `--ui dashboard` works with multi-run, sweeps and
  adaptive search; see [User Interface](tutorials/ui-types.md). Affects
  [Multi-Run Confidence](../tutorials/multi-run-confidence.md).
