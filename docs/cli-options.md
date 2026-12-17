---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Command Line Options
---

# Command Line Options

## `aiperf` Commands

### [`--install-completion`](#aiperf---install-completion)

Install shell completion for this application.

### [`analyze swim-lane`](#aiperf-analyze-swim-lane)

Render a per-session swim-lane PNG with concurrency curve underneath.

### [`analyze turn-messages`](#aiperf-analyze-turn-messages)

Render a collapsible HTML viewer of per-turn input messages (needs --export-level raw).

### [`analyze-trace`](#aiperf-analyze-trace)

Analyze a mooncake trace file for ISL/OSL distributions and cache hit rates.

### [`chat`](#aiperf-chat)

Chat interactively with an endpoint, printing per-turn speed stats.

### [`config init`](#aiperf-config-init)

Generate, list, or search bundled AIPerf config templates.

### [`config expand`](#aiperf-config-expand)

Expand a sweep config and print the resulting variations.

### [`config validate`](#aiperf-config-validate)

Validate an AIPerf config file.

### [`kube init`](#aiperf-kube-init)

Generate a starter configuration template

### [`kube validate`](#aiperf-kube-validate)

Validate AIPerfJob and AIPerfSweep YAML files against the CRD schema

### [`kube profile`](#aiperf-kube-profile)

Run a benchmark in Kubernetes

[Endpoint](#endpoint) • [Tokenizer](#tokenizer) • [Input](#input) • [Fixed Schedule](#fixed-schedule) • [Goodput](#goodput) • [Conversation Input](#conversation-input) • [Prompt](#prompt) • [Cache Bust](#cache-bust) • [Prefix Prompt](#prefix-prompt) • [Input Sequence Length (ISL)](#input-sequence-length-isl) • [Output Sequence Length (OSL)](#output-sequence-length-osl) • [Audio Input](#audio-input) • [Image Input](#image-input) • [Video Input](#video-input) • [Rankings](#rankings) • [Synthesis](#synthesis) • [Load Generator](#load-generator) • [Scenario](#scenario) • [Warmup](#warmup) • [User-Centric Rate](#user-centric-rate) • [Request Cancellation](#request-cancellation) • [Output](#output) • [HTTP Trace](#http-trace) • [Server Metrics](#server-metrics) • [Network Latency](#network-latency) • [GPU Telemetry](#gpu-telemetry) • [UI](#ui) • [Multi-Run](#multi-run) • [Accuracy](#accuracy) • [Service](#service) • [ZMQ Communication](#zmq-communication) • [Kubernetes](#kubernetes) • [Kubernetes Node Placement](#kubernetes-node-placement) • [Kubernetes Scheduling](#kubernetes-scheduling) • [Kubernetes Metadata](#kubernetes-metadata) • [Kubernetes Secrets](#kubernetes-secrets) • [Parameters](#parameters)

### [`kube sweep`](#aiperf-kube-sweep)

Run a parameter sweep or multi-run benchmark in Kubernetes

[Endpoint](#endpoint) • [Tokenizer](#tokenizer) • [Input](#input) • [Fixed Schedule](#fixed-schedule) • [Goodput](#goodput) • [Conversation Input](#conversation-input) • [Prompt](#prompt) • [Cache Bust](#cache-bust) • [Prefix Prompt](#prefix-prompt) • [Input Sequence Length (ISL)](#input-sequence-length-isl) • [Output Sequence Length (OSL)](#output-sequence-length-osl) • [Audio Input](#audio-input) • [Image Input](#image-input) • [Video Input](#video-input) • [Rankings](#rankings) • [Synthesis](#synthesis) • [Load Generator](#load-generator) • [Scenario](#scenario) • [Warmup](#warmup) • [User-Centric Rate](#user-centric-rate) • [Request Cancellation](#request-cancellation) • [Output](#output) • [HTTP Trace](#http-trace) • [Server Metrics](#server-metrics) • [Network Latency](#network-latency) • [GPU Telemetry](#gpu-telemetry) • [UI](#ui) • [Multi-Run](#multi-run) • [Accuracy](#accuracy) • [Service](#service) • [ZMQ Communication](#zmq-communication) • [Kubernetes](#kubernetes) • [Kubernetes Node Placement](#kubernetes-node-placement) • [Kubernetes Scheduling](#kubernetes-scheduling) • [Kubernetes Metadata](#kubernetes-metadata) • [Kubernetes Secrets](#kubernetes-secrets) • [Parameters](#parameters)

### [`kube generate`](#aiperf-kube-generate)

Generate Kubernetes YAML manifests

[Endpoint](#endpoint) • [Tokenizer](#tokenizer) • [Input](#input) • [Fixed Schedule](#fixed-schedule) • [Goodput](#goodput) • [Conversation Input](#conversation-input) • [Prompt](#prompt) • [Cache Bust](#cache-bust) • [Prefix Prompt](#prefix-prompt) • [Input Sequence Length (ISL)](#input-sequence-length-isl) • [Output Sequence Length (OSL)](#output-sequence-length-osl) • [Audio Input](#audio-input) • [Image Input](#image-input) • [Video Input](#video-input) • [Rankings](#rankings) • [Synthesis](#synthesis) • [Load Generator](#load-generator) • [Scenario](#scenario) • [Warmup](#warmup) • [User-Centric Rate](#user-centric-rate) • [Request Cancellation](#request-cancellation) • [Output](#output) • [HTTP Trace](#http-trace) • [Server Metrics](#server-metrics) • [Network Latency](#network-latency) • [GPU Telemetry](#gpu-telemetry) • [UI](#ui) • [Multi-Run](#multi-run) • [Accuracy](#accuracy) • [Service](#service) • [ZMQ Communication](#zmq-communication) • [Kubernetes](#kubernetes) • [Kubernetes Node Placement](#kubernetes-node-placement) • [Kubernetes Scheduling](#kubernetes-scheduling) • [Kubernetes Metadata](#kubernetes-metadata) • [Kubernetes Secrets](#kubernetes-secrets) • [Parameters](#parameters)

### [`kube delete`](#aiperf-kube-delete)

Delete a benchmark and its backing Kubernetes resources

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube cleanup`](#aiperf-kube-cleanup)

Bulk-remove finished benchmarks from a namespace

[Kubernetes](#kubernetes) • [Parameters](#parameters)

### [`kube shutdown`](#aiperf-kube-shutdown)

Retire a finished benchmark's controller pod

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube cancel`](#aiperf-kube-cancel)

Cancel a running benchmark (patches spec.cancel on the CR)

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube attach`](#aiperf-kube-attach)

Attach to a running benchmark and stream progress

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube list`](#aiperf-kube-list)

List benchmark jobs and their status

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube logs`](#aiperf-kube-logs)

Retrieve logs from benchmark pods

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube results`](#aiperf-kube-results)

Retrieve benchmark results

[Parameters](#parameters) • [Kubernetes](#kubernetes)

### [`kube show`](#aiperf-kube-show)

Render an AIPerfJob CR with Jinja2/env-vars resolved

### [`kube debug`](#aiperf-kube-debug)

Run diagnostic analysis on a deployment

[Kubernetes](#kubernetes) • [Parameters](#parameters)

### [`kube preflight`](#aiperf-kube-preflight)

Run pre-flight checks against the target Kubernetes cluster

[Kubernetes](#kubernetes) • [Parameters](#parameters)

### [`kube dashboard`](#aiperf-kube-dashboard)

Open the operator results server UI in your browser

[Kubernetes](#kubernetes) • [Parameters](#parameters)

### [`profile`](#aiperf-profile)

Run the Profile subcommand.

[Endpoint](#endpoint) • [Tokenizer](#tokenizer) • [Input](#input) • [Fixed Schedule](#fixed-schedule) • [Goodput](#goodput) • [Conversation Input](#conversation-input) • [Prompt](#prompt) • [Cache Bust](#cache-bust) • [Prefix Prompt](#prefix-prompt) • [Input Sequence Length (ISL)](#input-sequence-length-isl) • [Output Sequence Length (OSL)](#output-sequence-length-osl) • [Audio Input](#audio-input) • [Image Input](#image-input) • [Video Input](#video-input) • [Rankings](#rankings) • [Synthesis](#synthesis) • [Load Generator](#load-generator) • [Scenario](#scenario) • [Warmup](#warmup) • [User-Centric Rate](#user-centric-rate) • [Request Cancellation](#request-cancellation) • [Output](#output) • [HTTP Trace](#http-trace) • [Server Metrics](#server-metrics) • [Network Latency](#network-latency) • [GPU Telemetry](#gpu-telemetry) • [UI](#ui) • [Multi-Run](#multi-run) • [Accuracy](#accuracy) • [Service](#service) • [Workers](#workers) • [ZMQ Communication](#zmq-communication)

### [`plot`](#aiperf-plot)

Generate visualizations from AIPerf profiling data.

### [`plugins`](#aiperf-plugins)

Explore AIPerf plugins: aiperf plugins [category] [type]

### [`proxy`](#aiperf-proxy)

Run a single ZMQ proxy in this process until SIGTERM/SIGINT.

### [`service`](#aiperf-service)

Run an AIPerf service in a single process.

### [`speed-bench-report`](#aiperf-speed-bench-report)

Assemble SPEED-Bench aiperf results into a matrix report.

### [`synthesize`](#aiperf-synthesize)

Synthesize a dataset workload.

### [`validate`](#aiperf-validate)

Validate a benchmark artifact.

<hr/>

## `aiperf --install-completion`

Install shell completion for this application.

This command generates and installs the completion script to the appropriate location for your shell. After installation, you may need to restart your shell or source your shell configuration file.

### `--shell` `<str>`

Shell type for completion. If not specified, attempts to auto-detect current shell.

### `-o`, `--output` `<str>`

Output path for the completion script. If not specified, uses shell-specific default.

<hr/>

## `aiperf analyze swim-lane`

Render a per-session swim-lane PNG with concurrency curve underneath.

### `--run-dirs`, `--empty-run-dirs` `<list>` _(Required)_

One or more AIPerf run directories.

### `-o`, `--out` `<str>`

Output PNG path. Only valid when a single run directory is given.

### `-c`, `--concurrency` `<int>`

Target concurrency to draw as a reference line in the concurrency panel.

### `--ramp` `<float>`

Ramp duration in seconds for the ramp-done marker; overrides the value read from ``profile_export_aiperf.json`` (useful when only the jsonl was exported).

### `--html`, `--no-html`

Also write an interactive HTML trace viewer (``swim_lane.html``, or the ``--out`` path with an ``.html`` suffix).

<hr/>

## `aiperf analyze turn-messages`

Render a collapsible HTML viewer of per-turn input messages (needs --export-level raw).

### `--run-dirs`, `--empty-run-dirs` `<list>` _(Required)_

One or more AIPerf run directories.

### `-o`, `--out` `<str>`

Output HTML path. Only valid when a single run directory is given.

### `-n`, `--limit-conversations` `<int>`

Max conversations to render (roots first, then by earliest request time).
<br/>_Default: `40`_

### `--max-turns` `<int>`

Max turns rendered per conversation; the rest are summarized as a hidden count.
<br/>_Default: `60`_

### `--content-cap` `<int>`

Max characters kept per unique message body; longer bodies are truncated with a remaining-chars note. Raise for full fidelity.
<br/>_Default: `8000`_

<hr/>

## `aiperf analyze-trace`

Analyze a mooncake trace file for ISL/OSL distributions and cache hit rates.

### `--input-file` `<str>` _(Required)_

Path to input mooncake trace JSONL file.

### `--block-size` `<int>`

KV cache block size for analysis (default: 512).
<br/>_Default: `512`_

### `--output-file` `<str>`

Optional output path for analysis report (JSON).

<hr/>

## `aiperf chat`

Chat interactively with an endpoint, printing per-turn speed stats.

A lightweight sanity-check sibling of ``aiperf profile``: send one message at a time and see TTFT, TPS, generated tokens, and end-to-end latency for each reply. Multi-turn by default (history retained and resent each turn); pass ``--no-history`` for stateless turns, or ``--quick`` for a single request. For full benchmarking, use ``aiperf profile``.

**Examples:**

```bash
# Interactive multi-turn chat
aiperf chat --model Qwen/Qwen3-0.6B --url http://localhost:8000

# Stateless turns (no history retained between messages)
aiperf chat --model Qwen/Qwen3-0.6B --no-history

# Single-shot sanity check
aiperf chat --model Qwen/Qwen3-0.6B --quick "hello, who are you?"
```

### `-m`, `--model` `<str>` _(Required)_

Model name served by the endpoint.

### `-u`, `--url` `<str>`

Base URL of the OpenAI-compatible server (e.g. http://localhost:8000), matching `aiperf profile`.
<br/>_Default: `http://localhost:8000`_

### `--system-prompt` `<str>`

Optional system prompt prepended to the conversation.

### `-q`, `--quick` `<str>`

Send a single MESSAGE and print the response + stats, then exit.

### `--history`, `--no-history`

Retain and resend conversation history each turn (default). Pass --no-history for stateless, completion-style turns. Ignored with --quick.
<br/>_Default: `True`_

### `--api-key` `<str>`

API key sent as a Bearer token. Defaults to the OPENAI_API_KEY environment variable.

### `--tokenizer` `<str>`

Tokenizer for client-side token counts. Defaults to the model name. Pass `builtin` for a zero-network tokenizer.

<hr/>

## `aiperf config init`

Generate, list, or search bundled AIPerf config templates.

Without ``--output``, selected template YAML is printed to stdout. With ``--output``, the customized template is written to that path after applying ``--model`` and ``--url`` overrides.

### `-t`, `--template` `<str>`

Template name to generate (e.g. 'minimal', 'goodput_slo').

### `-l`, `--list`, `--no-list`

List bundled templates and exit.

### `-s`, `--search` `<str>`

Filter templates by keyword.

### `-c`, `--category` `<str>`

Filter --list by category.

### `-v`, `--verbose`, `--no-verbose`

Show tags and difficulty columns.

### `-m`, `--model` `<str>`

Override the template's model name.

### `-u`, `--url` `<str>`

Override the template's endpoint URL.

### `-o`, `--output` `<str>`

Write to file instead of stdout.

<hr/>

## `aiperf config expand`

Expand a sweep config and print the resulting variations.

Drives the same `load_config` -> `build_benchmark_plan` pipeline that `aiperf profile` uses, then prints what the orchestrator would have iterated over - without launching any benchmarks. Useful for verifying sweep paths, dir_name conventions, and per-variation merges before spending compute.

### `--config-file` `<str>` _(Required)_

Path to an AIPerf YAML config containing a `sweep:` block.

### `-F`, `--full`, `--no-full`

Also emit each variation's fully-merged BenchmarkConfig body.

### `-i`, `--index` `<int>`

Show only the variation at this zero-based index (implies --full).

### `-f`, `--format` `<str>`

Output format: text (default human-readable), yaml, or json.
<br/>_Default: `text`_

<hr/>

## `aiperf config validate`

Validate an AIPerf config file.

Loads the config through the same pipeline as `aiperf profile`, surfacing fatal errors (exit 1) and non-fatal warnings (printed to stderr; exit 0). Useful as a pre-flight check or in CI before kicking off a benchmark.

### `--config-file` `<str>` _(Required)_

Path to an AIPerf YAML config to validate.

<hr/>

## `aiperf kube init`

Generate a starter configuration template

### `-t`, `--template` `<str>`

Template name to use (e.g. 'minimal', 'goodput_slo'). Run with --list to see all available templates.

### `-l`, `--list`, `--no-list`

List all available templates grouped by category.

### `-s`, `--search` `<str>`

Search templates by keyword (matches name, description, tags, features).

### `-c`, `--category` `<str>`

Filter templates by category (substring match).

### `-v`, `--verbose`, `--no-verbose`

Show tags, features, and difficulty in template listings.

### `--model` `<str>`

Override model name in the generated config.

### `--url` `<str>`

Override endpoint URL in the generated config.

### `-o`, `--output` `<str>`

Output file path. If not specified, prints to stdout.

### `--job-name` `<str>`

Value for metadata.name on the generated AIPerfJob.
<br/>_Default: `my-benchmark`_

<hr/>

## `aiperf kube validate`

Validate AIPerfJob and AIPerfSweep YAML files against the CRD schema

### `--files` `<list>` _(Required)_

One or more AIPerfJob or AIPerfSweep YAML file paths to validate.

### `-s`, `--strict`, `--no-strict`

Fail on warnings such as unknown spec fields.

### `-o`, `--output` `<str>`

Output format: "text" for human-readable, "json" for machine-parseable.
<br/>_Default: `text`_

<hr/>

## `aiperf kube profile`

Run a benchmark in Kubernetes

### Endpoint

#### `-m`, `--model-names`, `--model` `<list>`

Model name(s) to be benchmarked. Can be a comma-separated list or a single model name.

#### `--model-selection-strategy` `<str>`

When multiple models are specified, this is how a specific model should be assigned to a prompt. round_robin: nth prompt in the list gets assigned to n-mod len(models). random: assignment is uniformly random.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `round_robin` | _default_ | Cycle through models in order. The nth prompt is assigned to model at index (n mod number_of_models). |
| `random` |  | Randomly select a model for each prompt using uniform distribution. |
| `weighted` |  | Select a model with probability proportional to a per-model weight. |

#### `--custom-endpoint`, `--endpoint` `<str>`

Set a custom API endpoint path (e.g., `/v1/custom`, `/my-api/chat`). By default, endpoints follow OpenAI-compatible paths like `/v1/chat/completions`. Use this option to override the default path for non-standard API implementations.

#### `--endpoint-type` `<str>`

The API endpoint type to benchmark. Determines request/response format and supported features. Common types: `chat` (multi-modal conversations), `embeddings` (vector generation), `completions` (text completion). See enum documentation for all supported endpoint types.
<br/>_Choices: [`audio_transcription`, `chat`, `cohere_rankings`, `completions`, `responses`, `messages`, `chat_embeddings`, `embeddings`, `hf_tei_rankings`, `huggingface_generate`, `image_generation`, `image_edit`, `video_generation`, `image_retrieval`, `nim_embeddings`, `nim_rankings`, `solido_rag`, `raw`, `template`]_
<br/>_Default: `chat`_

#### `--streaming`

Enable streaming responses. When enabled, the server streams tokens incrementally as they are generated. Automatically disabled if the selected endpoint type does not support streaming. Enables measurement of time-to-first-token (TTFT) and inter-token latency (ITL) metrics.
<br/>_Flag (no value required)_

#### `--allow-empty-content`

Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.
<br/>_Flag (no value required)_

#### `-u`, `--url` `<list>`

Base URL(s) of the API server(s) to benchmark. Multiple URLs can be specified for load balancing across multiple instances (e.g., `--url http://server1:8000 --url http://server2:8000`). The endpoint path is automatically appended based on `--endpoint-type` (e.g., `/v1/chat/completions` for `chat`). URLs that do not include a scheme (no `://`) have `http://` prepended automatically.
<br/>_Constraints: min: 1_
<br/>_Default: `['http://localhost:8000']`_

#### `--url-strategy` `<str>`

Strategy for selecting URLs when multiple `--url` values are provided. 'round_robin' (default): distribute requests evenly across URLs in sequential order.
<br/>_Choices: [`round_robin`]_
<br/>_Default: `round_robin`_

#### `--url-header` `<list>`

HTTP header to send only to one `--url` target, as `INDEX:Header:Value`, where `INDEX` is the 0-based position of the URL in the `--url` list. Can be specified multiple times. Global `--header` values still apply to every target; on a name clash (case-insensitive) the per-URL value wins. Repeated identical URLs stay distinct targets, so `--url http://localhost:8000 --url http://localhost:8000 --url-header 0:X-data-parallel-rank:0 --url-header 1:X-data-parallel-rank:1` pins each round-robin target to a vLLM data-parallel rank. Values are sent as given (never coerced). Credential-bearing header names are rejected here; pass credentials with `--header` or `--api-key`.

#### `--request-timeout-seconds` `<float>`

Maximum time in seconds to wait for each HTTP request to complete, including connection establishment, request transmission, and response receipt. Applies to both streaming and non-streaming requests. Requests exceeding this timeout are cancelled and recorded as failures.
<br/>_Constraints: > 0_
<br/>_Default: `21600`_

#### `--wait-for-model-timeout` `<float>`

Seconds to wait for endpoint readiness before benchmarking (0 = skip). Sends a real inference request to verify the model is loaded and can generate output.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--wait-for-model-mode` `<str>`

How readiness probes the endpoint: 'models' checks /v1/models, 'inference' sends a canned one-token inference request, and 'both' runs the models check before inference.
<br/>_Default: `inference`_

#### `--wait-for-model-interval` `<float>`

Seconds between endpoint readiness probe attempts.
<br/>_Constraints: > 0.0_
<br/>_Default: `5.0`_

#### `--reset-kv-cache`

Enable once-per-cell KV-cache reset via POST to the endpoint.
<br/>_Flag (no value required)_

#### `--reset-kv-cache-timeout-seconds` `<float>`

Timeout seconds for reset_kv_cache control requests.
<br/>_Constraints: > 0_

#### `--reset-kv-cache-path` `<str>`

Relative path for reset_kv_cache (default /reset_prefix_cache).

#### `--server-profiler`

Enable server profiler start/stop around profiling phases.
<br/>_Flag (no value required)_

#### `--server-profiler-url` `<list>`

Profiler control server URL(s), separate from inference URLs. Repeat for multiple servers. Defaults to the inference endpoint origins.
<br/>_Constraints: min: 1_

#### `--server-profiler-start-body` `<str>`

JSON object sent with profiler start requests, such as '{"num_steps":20,"output_dir":"/tmp/profiles"}'. Defaults to an empty request body.

#### `--server-profiler-timeout-seconds` `<float>`

Timeout seconds for server_profiler control requests.
<br/>_Constraints: > 0_

#### `--server-profiler-start-path` `<str>`

Relative path for profiler start (default /start_profile).

#### `--server-profiler-stop-path` `<str>`

Relative path for profiler stop (default /stop_profile).

#### `--api-key` `<str>`

API authentication key for the endpoint. When provided, automatically included in request headers as `Authorization: Bearer <api_key>`.

#### `--transport`, `--transport-type` `<str>`

Transport protocol to use for API requests. If not specified, auto-detected from the URL scheme (`http`/`https` -> `TransportType.HTTP`). `http` uses aiohttp with connection pooling, TCP optimization, and Server-Sent Events (SSE) for streaming. `sagemaker` invokes AWS SageMaker Runtime and is normally derived from `--sagemaker-endpoint-name` rather than set here. Explicit override rarely needed.
<br/>_Choices: [`http`, `sagemaker`]_

#### `--aws-region` `<str>`

AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4`.

#### `--aws-profile` `<str>`

Named AWS credentials profile. Unset uses botocore's default credential chain (environment variables, EC2/ECS instance role, `~/.aws/credentials` default profile).

#### `--auth-type` `<str>`

Request signing method for authentication. When set, the selected `request_signer` plugin signs every HTTP request. Replaces Bearer token auth (`--api-key` is ignored when `--auth-type` is set).
<br/>_Choices: [`sigv4`]_

#### `--aws-service` `<str>`

SigV4 signing name -- the credential scope the signature is bound to (e.g. `execute-api`, `sagemaker`, `bedrock`). This is the service's *signing name*, which is not always its API id: the `sagemaker-runtime` API signs as `sagemaker`, and `bedrock-runtime` signs as `bedrock`. Required when `--auth-type sigv4`, unless the selected transport declares which AWS API it speaks -- then the scope is resolved from botocore's own service model and this flag is only an override.

#### `--sagemaker-endpoint-name` `<str>`

Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.

#### `--sagemaker-target-model` `<str>`

SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.

#### `--sagemaker-inference-component-name` `<str>`

SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.

#### `--sagemaker-target-variant` `<str>`

SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.

#### `--use-legacy-max-tokens`

Use the legacy 'max_tokens' field instead of 'max_completion_tokens' in request payloads. The OpenAI API now prefers 'max_completion_tokens', but some older APIs or implementations may require 'max_tokens'.
<br/>_Flag (no value required)_

#### `--use-server-token-count`

Use server-reported token counts from API usage fields instead of client-side tokenization. When enabled, tokenizers are still loaded (needed for dataset generation) but tokenizer.encode() is not called for computing metrics. Token count fields will be None if the server does not provide usage information. For OpenAI-compatible streaming endpoints (chat/completions), stream_options.include_usage is automatically configured when this flag is enabled.
<br/>_Flag (no value required)_

#### `--per-chunk-usage`

Request per-chunk token usage on streaming responses by setting stream_options.continuous_usage_stats, so the server reports cumulative usage on every chunk instead of only the final one. This lets inter-token latency subtract the first content chunk's real token count (fixing TPS/user inflation when a server bundles multiple tokens into the first streamed chunk). Requires a server that supports continuous_usage_stats (e.g. vLLM, TRT-LLM); strict OpenAI rejects it. Requires --use-server-token-count.
<br/>_Flag (no value required)_

#### `--connection-reuse-strategy` `<str>`

Transport connection reuse strategy. 'pooled' (default): connections are pooled and reused across all requests. 'never': new connection for each request, closed after response. 'sticky-user-sessions': connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `pooled` | _default_ | Connections are pooled and reused across all requests |
| `never` |  | New connection for each request, closed after response |
| `sticky-user-sessions` |  | Connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing) |

#### `--download-video-content`

For video generation endpoints, download the video content after generation completes. When enabled, request latency includes the video download time. When disabled (default), only generation time is measured.
<br/>_Flag (no value required)_

#### `--request-content-type` `<str>`

Content type for request body serialization. By default, requests are sent as 'application/json'. Set to 'multipart/form-data' for servers that require form-encoded requests (e.g., vLLM video generation endpoints).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `application/json` |  | Standard JSON encoding. Default for all endpoints. |
| `multipart/form-data` |  | Multipart form encoding. Required by some video generation servers (e.g., vLLM). |

#### `--session-header` `<str>`

HTTP header name used to carry the per-session affinity identifier. When set, replaces the default `X-Correlation-ID` header with the provided name (e.g., `--session-header X-Session-ID`).

#### `--uuid-and-strip`

Enable AIPerf-managed image stripping for vLLM's multimodal processor cache. Dataset-authored image UUIDs, including UUID-only cache references, always pass through on the chat endpoint; this flag only strips repeated content after AIPerf observes it in the same session. Automatic stripping supports only single_turn datasets with session_id-grouped rows; multi_turn is rejected. The server cache must cover the working set, and requests in a session must reach a replica that retains earlier UUIDs.
<br/>_Flag (no value required)_

### Tokenizer

#### `--tokenizer` `<str>`

HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses. Accepts model names (e.g., `meta-llama/Llama-2-7b-hf`), filesystem paths to tokenizer files, or `builtin` for a zero-network-access tokenizer backed by tiktoken (o200k_base encoding). If not specified, defaults to the value of `--model-names`. If `--tokenizer` is not set and the model name looks like an obvious placeholder (e.g. `mock-model`, `test-model`, `fake-model`), AIPerf substitutes `builtin` automatically and emits a warning. Essential for accurate token-based metrics (input/output token counts, token throughput).

#### `--tokenizer-revision` `<str>`

Specific tokenizer version to load from HuggingFace Hub. Can be a branch name (e.g., `main`), tag name (e.g., `v1.0`), or full commit hash. Ensures reproducible tokenization across runs by pinning to a specific version. Defaults to `main` branch if not specified.
<br/>_Default: `main`_

#### `--tokenizer-trust-remote-code`

Allow execution of custom Python code from HuggingFace Hub tokenizer repositories. Required for tokenizers with custom implementations not in the standard `transformers` library. **Security Warning**: Only enable for trusted repositories, as this executes arbitrary code. Unnecessary for standard tokenizers.
<br/>_Flag (no value required)_

#### `--apply-chat-template`

Apply the HuggingFace tokenizer's chat template when counting input tokens. When enabled: synthetic ISL is compensated for chat-template wrapping (BOS, role headers, EOT, generation-prompt suffix) and the record processor reports ISL using `apply_chat_template(tokenize=True, add_generation_prompt=True)` for chat-shape payloads. When disabled (default), both paths use bare-text encoding, so reported ISL matches the prompt content the user asked for and ignores template overhead. Requires an HF tokenizer with a chat template configured; no-ops on tiktoken / un-templated models.
<br/>_Flag (no value required)_

### Input

#### `--extra-inputs` `<list>`

Additional input parameters to include in every API request payload. Specify as `key:value` pairs (e.g., `--extra-inputs temperature:0.7 top_p:0.9`) or as JSON string (e.g., `'{"temperature": 0.7}'`). These parameters are merged with request-specific inputs and sent directly to the endpoint API.

#### `-H`, `--header` `<list>`

Custom HTTP headers to include with every request. Specify as `Header:Value` pairs (e.g., `--header X-Custom-Header:value`) or as JSON string. Can be specified multiple times. Useful for custom authentication, tracking, or API-specific requirements. Combined with auto-generated headers (e.g., `Authorization` from `--api-key`).

#### `--input-file` `<str>`

Path to file or directory containing benchmark dataset, or a remote reference (`hf://<org>/<repo>[@<rev>][/<path>]`, `s3://<bucket>/<key>`, `https://...`) downloaded into a local cache before the run. Required when using `--custom-dataset-type`. Supported formats depend on dataset type: JSONL for `single_turn`/`multi_turn`, JSONL for `mooncake_trace`/`bailian_trace` (timestamped traces), Parquet for `baseten_trace`, directories for `random_pool`. File is parsed according to `--custom-dataset-type` specification.

#### `--public-dataset` `<str>`

Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`). AIPerf automatically downloads and parses these datasets. Mutually exclusive with `--custom-dataset-type`. Run `aiperf plugins public_dataset_loader` to list available datasets. Use `--hf-subset` to override the HuggingFace subset/config for HF-backed datasets.
<br/>_Choices: [`exgentic_v2`, `exgentic`, `sharegpt`, `aimo`, `mmstar`, `mmvu`, `vision_arena`, `llava_onevision`, `aimo_aime`, `aimo_numina_cot`, `aimo_numina_1_5`, `spec_bench`, `spec_al_gsm8k`, `spec_al_math500`, `spec_al_humaneval`, `spec_al_mbpp`, `spec_al_mtbench`, `instruct_coder`, `blazedit_5k`, `blazedit_10k`, `librispeech`, `voxpopuli`, `gigaspeech`, `ami`, `spgispeech`, `semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents`, `semianalysis_cc_traces_weka_with_subagents`, `semianalysis_cc_traces_weka_with_subagents_256k`, `semianalysis_cc_traces_weka_with_subagents_060226`, `semianalysis_cc_traces_weka_with_subagents_060226_256k`, `semianalysis_cc_traces_weka_with_subagents_060526`, `semianalysis_cc_traces_weka_with_subagents_060526_256k`, `semianalysis_cc_traces_weka_with_subagents_060826`, `semianalysis_cc_traces_weka_with_subagents_060826_256k`, `semianalysis_cc_traces_weka_061326`, `semianalysis_cc_traces_weka_061326_256k`, `semianalysis_cc_traces_weka_061526`, `semianalysis_cc_traces_weka_061526_256k`, `semianalysis_cc_traces_weka_062126`, `semianalysis_cc_traces_weka_062126_256k`, `weka_hf`, `mooncake_hf`, `speed_bench_qualitative`, `speed_bench_coding`, `speed_bench_humanities`, `speed_bench_math`, `speed_bench_multilingual`, `speed_bench_qa`, `speed_bench_rag`, `speed_bench_reasoning`, `speed_bench_roleplay`, `speed_bench_stem`, `speed_bench_summarization`, `speed_bench_writing`, `speed_bench_throughput_1k`, `speed_bench_throughput_1k_low_entropy`, `speed_bench_throughput_1k_mixed`, `speed_bench_throughput_1k_high_entropy`, `speed_bench_throughput_2k`, `speed_bench_throughput_2k_low_entropy`, `speed_bench_throughput_2k_mixed`, `speed_bench_throughput_2k_high_entropy`, `speed_bench_throughput_8k`, `speed_bench_throughput_8k_low_entropy`, `speed_bench_throughput_8k_mixed`, `speed_bench_throughput_8k_high_entropy`, `speed_bench_throughput_16k`, `speed_bench_throughput_16k_low_entropy`, `speed_bench_throughput_16k_mixed`, `speed_bench_throughput_16k_high_entropy`, `speed_bench_throughput_32k`, `speed_bench_throughput_32k_low_entropy`, `speed_bench_throughput_32k_mixed`, `speed_bench_throughput_32k_high_entropy`, `speed_bench_throughput_100k`, `speed_bench_throughput_100k_low_entropy`, `speed_bench_throughput_100k_mixed`, `speed_bench_throughput_100k_high_entropy`, `h_cua_perf`]_

#### `--hf-subset` `<str>`

HuggingFace dataset subset/config name to override the plugin default (e.g. `sharegpt4o`). Only applies when using `--public-dataset` with a HuggingFace-backed loader. Takes priority over the subset defined in the plugin registry.

#### `--hf-mooncake-dataset` `<str>`

HuggingFace repository for the Mooncake trajectory loader. Auto-selects --public-dataset mooncake_hf. Cannot be combined with another public dataset or a custom dataset. With --config, set the repository in YAML.

#### `--hf-mooncake-split` `<str>`

HuggingFace split for mooncake_hf (e.g. train or test). Defaults to test. Only supported by --public-dataset mooncake_hf.

#### `--mooncake-trace-to-hf-mapping` `<list>`

Map a Mooncake trace field to a dotted HuggingFace column path: MOONCAKE_FIELD=HF_COLUMN. Repeat for messages, session_id, tools, output_length, extra, or extra.PARAMETER. Only supported by mooncake_hf. Unmapped fields use canonical column names.

#### `--hf-weka-dataset` `<str>`

HuggingFace dataset repo for the generic Weka loader (e.g. `semianalysisai/cc-traces-weka-061526`). Passing this auto-selects `--public-dataset weka_hf`, so the repo flag works on its own; setting it alongside any other `--public-dataset` or `--custom-dataset-type` is an error. Pinned Weka public dataset aliases keep their registry-defined repo names.

#### `--weka-nested-timestamp-basis` `<str>`

Interpretation of timestamps inside Weka subagent entries. 'absolute' treats them as root-trace timestamps, 'relative' adds the subagent marker timestamp, and 'auto' selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known.
<br/>_Default: `auto`_

#### `--dataset-filter` `<list>`

Dataset-specific filter in key=value form. Repeat for multiple filters. Only supported by public datasets that declare filter support.

#### `--custom-dataset-type` `<str>`

Format specification for custom dataset provided via `--input-file`. Determines parsing logic and expected file structure. Options: `single_turn` (JSONL with single exchanges), `multi_turn` (JSONL with conversation history), `tracelab` (TraceLab agentic-coding corpus, JSONL or gzipped JSONL), `mooncake_trace`/`bailian_trace`/`baseten_trace` (timestamped trace files), `random_pool` (directory of reusable prompts; when using `random_pool`, `--conversation-num` defaults to 100 if not specified; batch sizes > 1 sample each modality independently from a flat pool and do not preserve per-entry associations - use `single_turn` if paired modalities must stay together). Requires `--input-file`. Mutually exclusive with `--public-dataset`.
<br/>_Choices: [`burst_gpt_trace`, `bailian_trace`, `baseten_trace`, `mooncake_trace`, `h_cua_perf`, `raw_payload`, `inputs_json`, `dag_jsonl`, `sagemaker_data_capture`, `multi_turn`, `random_pool`, `single_turn`, `speed_bench_qualitative`, `speed_bench_throughput_1k`, `speed_bench_throughput_2k`, `speed_bench_throughput_8k`, `speed_bench_throughput_16k`, `speed_bench_throughput_32k`, `speed_bench_throughput_100k`, `tracelab`, `weka_trace`]_

#### `--ignore-trace-delays`

Strip per-turn timestamps and inter-turn delays from trace datasets at load time. With this flag, Turn.timestamp and Turn.delay are emitted as None so concurrency / request-rate timing modes dispatch turns back-to-back instead of reproducing the recorded user think-time gaps. No effect under `--fixed-schedule` (timestamps drive that mode before they could be ignored -- combine with `--no-fixed-schedule` if you want both behaviors).
<br/>_Flag (no value required)_

#### `--use-think-time-only`

For weka_trace inputs, emit Turn.delay using only the recorded per-request `think_time` (client-side delay before each request) instead of the full `t_curr - t_prev` inter-request delta. Compresses replay wall time against zero-latency mocks because the recorded `api_time` portion of each gap is dropped. Mirrors kv-cache-tester's default `--timing-strategy think-only`. Falls back to the full delta for turns whose recorded `think_time` is null. Mutually exclusive with `--ignore-trace-delays`. No effect on non-weka trace loaders. Under fixed-schedule replay the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace it therefore suppresses fixed-schedule auto-promotion, and passing an explicit --fixed-schedule alongside it wins and the flag is ignored.
<br/>_Flag (no value required)_

#### `--max-context-length` `<int>`

Maximum peak prompt+output context length (tokens) per Weka root trace. Weka loaders (--custom-dataset-type weka_trace or a weka --public-dataset) drop whole traces whose *recorded* peak exceeds this ceiling at load time (filter-then-cap before --num-dataset-entries). Not a DatasetManager tokenize filter; rejected for non-Weka formats.
<br/>_Constraints: ≥ 1_

#### `--dataset-sampling-strategy` `<str>`

Strategy for selecting entries from dataset during benchmarking. `sequential`: Iterate through dataset in order, wrapping to start after end. `random`: Randomly sample with replacement (entries may repeat before all are used). `shuffle`: Shuffle dataset and iterate without replacement, re-shuffling after exhaustion. Default behavior depends on dataset type (e.g., `sequential` for traces, `shuffle` for synthetic).
<br/>_Choices: [`random`, `sequential`, `shuffle`]_

#### `--allow-dataset-wrap`, `--no-allow-dataset-wrap`

Allow weka/agentic replay to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool. Defaults to False: over-subscription fails unless wrapping is explicitly enabled or an active --cache-bust target already keeps repeated-trace traffic distinct.

#### `--random-seed` `<int>`

Random seed for deterministic data generation. When set, makes synthetic prompts, sampling, delays, and other random operations reproducible across runs. Essential for A/B testing and debugging. Uses system entropy if not specified. Initialized globally at config creation.
<br/>_Constraints: ≥ 0_

#### `--trace-session-sample-ratio` `<float>`

Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set. Only supported by the baseten_trace loader.
<br/>_Constraints: > 0.0, ≤ 1.0_

#### `-f`, `--config` `<str>`

Path to a YAML configuration file. CLI flags override values from the config file. A flag that cannot be applied on top of a config file is rejected by name rather than ignored, so a run never silently differs from what was asked for.

### Fixed Schedule

#### `--fixed-schedule`

Run requests according to timestamps specified in the input dataset. When enabled, AIPerf replays the exact timing pattern from the dataset. This mode is automatically enabled for trace datasets.
<br/>_Flag (no value required)_

#### `--no-fixed-schedule`

Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps. By default a trace input (e.g. mooncake_trace) with timestamps in the first record auto-promotes the profiling phase to fixed_schedule; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. --ignore-trace-delays and --use-think-time-only also suppress promotion, because both say the recorded timeline should not be replayed. Pass --no-fixed-schedule to keep the user-selected timing mode (e.g. concurrency, request_rate) and ignore the trace timestamps.

#### `--fixed-schedule-auto-offset`

Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0. When enabled, benchmark starts immediately with the timing pattern preserved. When disabled, timestamps are used as absolute offsets from benchmark start. Mutually exclusive with `--fixed-schedule-start-offset`.
<br/>_Flag (no value required)_

#### `--fixed-schedule-start-offset` `<int>`

Start offset in milliseconds for fixed schedule replay. Skips all requests before this timestamp, allowing benchmark to start from a specific point in the trace. Requests at exactly the start offset are included. Useful for analyzing specific time windows. Mutually exclusive with `--fixed-schedule-auto-offset`. Must be ≤ `--fixed-schedule-end-offset` if both specified.
<br/>_Constraints: ≥ 0_

#### `--fixed-schedule-end-offset` `<int>`

End offset in milliseconds for fixed schedule replay. Stops issuing requests after this timestamp, allowing benchmark of specific trace subsets. Requests at exactly the end offset are included. Defaults to last timestamp in dataset. Must be ≥ `--fixed-schedule-start-offset` if both specified.
<br/>_Constraints: ≥ 0_

### Goodput

#### `--goodput` `<str>`

Specify service level objectives (SLOs) for goodput as space-separated 'KEY:VALUE' pairs, where KEY is a metric tag and VALUE is a number in the metric's display unit (falls back to its base unit if no display unit is defined). Examples: 'request_latency:250' (ms), 'inter_token_latency:10' (ms), `output_token_throughput_per_user:600` (tokens/s). Only metrics applicable to the current endpoint/config are considered. For more context on the definition of goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 and the blog: https://hao-ai-lab.github.io/blogs/distserve.

### Conversation Input

#### `--conversation-num`, `--num-conversations`, `--num-sessions` `<str>`

The total number of unique conversations to generate. Each conversation represents a single request session between client and server. Supported on synthetic mode and the custom random_pool dataset. The number of conversations will be used to determine the number of entries in both the custom random_pool and synthetic datasets and will be reused until benchmarking is complete. Pass a comma-separated list (e.g. `--num-conversations 50,100,200`) to sweep over session-bounded run lengths; the converter promotes the list to a sweep on phases.profiling.sessions before AIPerfConfig validation. The synthetic dataset pool is sized to max(list) so every variation has its full unique-session set.

#### `--num-dataset-entries`, `--num-prompts` `<int>`

Total number of unique entries to generate for the dataset. Each entry represents one user message that can be used as a turn in conversations. Entries are reused across conversations and turns according to `--dataset-sampling-strategy`. Higher values provide more diversity.
<br/>_Constraints: ≥ 1_
<br/>_Default: `100`_

#### `--conversation-turn-mean`, `--session-turns-mean` `<int>`

Mean number of request-response turns per conversation. Each turn consists of a user message and model response. Turn counts follow normal distribution around this mean (±`--conversation-turn-stddev`). Set to 1 for single-turn interactions. Multi-turn conversations enable testing of context retention and conversation history handling. Pass a comma-separated list (e.g. `--conversation-turn-mean 1,3,8`) to sweep over multiple turn-mean values; the converter promotes the list to a sweep on datasets.main.turns.mean before AIPerfConfig validation.
<br/>_Default: `1`_

#### `--conversation-turn-stddev`, `--session-turns-stddev` `<int>`

Standard deviation for number of turns per conversation. Creates variability in conversation lengths, simulating diverse interaction patterns (quick questions vs. extended dialogues). Turn counts follow normal distribution. Set to 0 for uniform conversation lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--conversation-turn-delay-mean`, `--session-turn-delay-mean` `<float>`

Mean parameter in milliseconds for the normal distribution of delays between consecutive turns. Simulates user think time between receiving a response and sending the next message. Negative draws are resampled. Only applies to multi-turn conversations (`--conversation-turn-mean` > 1). Set both this value and `--conversation-turn-delay-stddev` to 0 for back-to-back turns. With positive stddev, a mean of 0 still produces positive delays.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-stddev`, `--session-turn-delay-stddev` `<float>`

Standard deviation for turn delays in milliseconds. Creates variability in user think time between conversation turns. Delays follow normal distribution. Set to 0 for deterministic delays. Models realistic human interaction patterns with variable response times.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-ratio`, `--session-delay-ratio` `<float>`

Multiplier for scaling all turn delays within conversations. Applied after mean/stddev calculation: `actual_delay = calculated_delay × ratio`. Use to proportionally adjust timing without changing distribution shape. Values &lt; 1 speed up conversations, > 1 slow them down. Set to 0 to eliminate delays entirely.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1.0`_

#### `--inter-turn-delay-cap-seconds` `<float>`

Clamp per-turn replay delays to at most this many seconds; ``None`` disables the cap. Honored by the DAG JSONL loader and the baseten_trace loader's closed-loop think-times; the clamp count is reported at end of load. Maps to FileDataset ``inter_turn_delay_cap_seconds``.
<br/>_Constraints: ≥ 0.0_

#### `--end-conversation-on-truncation`, `--no-end-conversation-on-truncation`

End a multi-turn conversation after any turn the server truncated at the output-token cap (`finish_reason=length`, Anthropic `stop_reason=max_tokens`, or an incomplete Responses API reply) and skip its remaining turns. The truncated turn is still measured. Follow-up prompts assume a complete prior answer, so sending them after a cut-off reply measures off-distribution generations. Default: on for SPEED-Bench qualitative datasets (public `speed_bench_qualitative` and `speed_bench_<category>`, custom `speed_bench_qualitative`) and `spec_al_mtbench`, off otherwise. Counts of ended conversations and skipped turns (per conversation session) are logged and written to `profile_export_aiperf.json`. Conflicts with `--extra-inputs ignore_eos:true`, which truncates every turn. Rejected at startup for DAG datasets and agentic replay. Maps to the dataset's ``end_conversation_on_truncation``.

#### `--max-idle-gap-cap-seconds` `<float>`

Collapse idle gaps between consecutive requests (across all sessions) to at most this many seconds, so a sparse or session-sampled trace does not replay dead air; ``None`` disables the cap. The cap is in replay wall-clock seconds, applied after --replay-speedup compression, so it bounds actual benchmark idle time regardless of speedup. Only supported by the baseten_trace loader. Maps to FileDataset ``max_idle_gap_cap_seconds``.
<br/>_Constraints: > 0.0_

#### `--replay-speedup` `<float>`

Trace replay wall-clock compression (10 = 10x faster than recorded): divides normalized timestamps and inter-turn delays; ``None`` = real time. Unlike synthesis speedup_ratio, hash_ids stay untouched (KV-cache fidelity). Only supported by the baseten_trace loader. Maps to FileDataset ``replay_speedup``.
<br/>_Constraints: > 0.0_

#### `--open-loop-replay`, `--no-open-loop-replay`

Open-loop replay (the default): each session starts at its absolute, speedup-scaled recorded timestamp; continuation turns fire at max(recorded timestamp, prior-turn completion). Pass `--no-open-loop-replay` for closed-loop back-pressure: continuation turns fire a think-time (recorded start-to-start gap minus recorded e2e duration) after the prior turn completes, keeping sessions causally ordered when replayed service times differ from recorded (e.g. A/A comparisons). Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_replay``.
<br/>_Default: `True`_

#### `--open-loop-strict`

In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics. Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_strict``.
<br/>_Flag (no value required)_

#### `--omit-kv-hints`

Drop recorded KV-cache hints (``hash_ids``, ``block_size``) from replayed request bodies, for strict frontends that reject unknown parameters. Only honored by the baseten_trace loader. Maps to FileDataset ``omit_kv_hints``.
<br/>_Flag (no value required)_

#### `--force-min-tokens`, `--no-force-min-tokens`

Pin ``min_tokens`` to the recorded output length so replayed generations match recorded lengths; pass `--no-force-min-tokens` to let EOS end generations naturally (some servers reject ``min_tokens``). Only honored by the baseten_trace loader. Maps to FileDataset ``force_min_tokens``.
<br/>_Default: `True`_

### Prompt

#### `-b`, `--prompt-batch-size`, `--batch-size-text`, `--batch-size` `<int>`

Number of text inputs to include in each request for batch processing endpoints. Supported by `embeddings` and `rankings` endpoint types where models can process multiple inputs simultaneously for efficiency. Set to 1 for single-input requests. Not applicable to `chat` or `completions` endpoints.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--prompt-corpus` `<str>`

Source corpus for synthetic prompt text generation. 'sonnet' uses Shakespeare sonnets. 'coding' uses realistic coding content (code, bash output, JSON, error tracebacks, git diffs). Honored only for synthesized content (synthetic datasets and count/hash-id trace loaders); verbatim formats ignore it. When unset, the active dataset loader's default applies (most loaders default to 'sonnet'; agentic-coding loaders such as weka_trace default to 'coding').

**Choices:**

| | | |
|-------|:-------:|-------------|
| `sonnet` |  | Shakespeare sonnets (default). Classic prose for filler text. |
| `coding` |  | Realistic coding content: code, bash output, JSON, error tracebacks, git diffs. |
| `random` |  | Random tokens drawn from the full tokenizer vocabulary minus special tokens. Matches vLLM bench's RandomDataset token-generation strategy. |

### Cache Bust

#### `--cache-bust` `<str>`

Where (and how) to inject a cache-bust marker. Two families: (1) RID targets (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix) — inject a per-trajectory unique SHA-256 digest marker that is identical across warmup and profiling, so warmup KV-cache work transfers to profiling while preventing cross-trajectory cache sharing. Prefix variants prepend at token 0; suffix variants append after existing content. (2) Warmup-isolation targets (warmup_isolation_system, warmup_isolation_first_turn) — inject a constant '[warmup]' marker only during the WARMUP phase; profiling sees no marker (fully cold start or system-pre-warmed). Incompatible with agentic_replay timing mode. 'none' disables the feature (default). See [cache-bust.md](reference/cache-bust.md) for detailed semantics, trade-offs, and examples.
<br/>_Choices: [`none`, `system_prefix`, `system_suffix`, `first_turn_prefix`, `first_turn_suffix`, `warmup_isolation_system`, `warmup_isolation_first_turn`]_
<br/>_Default: `none`_

#### `--cache-bust-media-uuids`

Append the trajectory's RID digest to every media `uuid`, so a replay cannot hit vLLM's multimodal cache entries from an earlier play. Requires a RID --cache-bust target and --endpoint-type chat. See [cache-bust.md](reference/cache-bust.md).
<br/>_Flag (no value required)_

### Prefix Prompt

#### `--system-prompt` `<str>`

Verbatim system prompt text, identical across every conversation. Sent as a system-role message ahead of all turns. Works with both synthetic and file/public datasets; when the dataset already carries its own system message, this text is prepended to it. Tokens are additive: `--isl` continues to size the generated user prompt only. Mutually exclusive with `--system-prompt-file`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--system-prompt-file` `<str>`

Path to a UTF-8 text file holding the verbatim system prompt. Preferred over `--system-prompt` for real production prompts, which are long enough that shell quoting mangles them. Read once at startup, so a missing or unreadable file fails immediately rather than mid-run. Mutually exclusive with `--system-prompt`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--prompt-prefix-pool-size`, `--prefix-prompt-pool-size`, `--num-prefix-prompts` `<int>`

Number of distinct prefix prompts to generate for K-V cache testing. Each prefix is prepended to user prompts, simulating cached context scenarios. Prefixes randomly selected from pool per request. Set to 0 to disable prefix prompts. Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--prompt-prefix-length`, `--prefix-prompt-length` `<int>`

The number of tokens in each prefix prompt. This is only used if `--num-prefix-prompts` is greater than zero. Note that due to the prefix and user prompts being concatenated, the number of tokens in the final prompt may be off by one.Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--shared-system-prompt-length` `<int>`

Length of shared system prompt in tokens. This prompt is identical across all sessions and appears as a system message. Mutually exclusive with `--prefix-prompt-length`/`--prefix-prompt-pool-size`.
<br/>_Constraints: ≥ 1_

#### `--user-context-prompt-length` `<int>`

Length of per-session user context prompt in tokens. Each dataset entry gets a unique user context prompt. Requires --num-dataset-entries to be specified. Mutually exclusive with --prefix-prompt-length/--prefix-prompt-pool-size.
<br/>_Constraints: ≥ 1_

### Input Sequence Length (ISL)

#### `--prompt-input-tokens-mean`, `--synthetic-input-tokens-mean`, `--isl` `<int>`

Mean number of tokens for synthetically generated input prompts. AIPerf generates prompts with lengths following a normal distribution around this mean (±`--prompt-input-tokens-stddev`). Applies only to synthetic datasets, not custom or public datasets. Pass a comma-separated list (e.g. `--isl 128,512,2048`) to sweep over multiple input lengths; the converter promotes the list to a sweep on datasets.main.prompts.isl.mean before AIPerfConfig validation.
<br/>_Default: `550`_

#### `--prompt-input-tokens-stddev`, `--synthetic-input-tokens-stddev`, `--isl-stddev` `<float>`

Standard deviation for synthetic input prompt token lengths. Creates variability in prompt sizes when > 0, simulating realistic workloads with mixed request sizes. Lengths follow normal distribution. Set to 0 for uniform prompt lengths. Applies only to synthetic data generation. Pass a comma-separated list (e.g. `--isl-stddev 10,50,200`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode `--isl` sweep to model realistic small/medium/large traffic shapes.
<br/>_Default: `0.0`_

#### `--prompt-input-tokens-block-size`, `--synthetic-input-tokens-block-size`, `--isl-block-size` `<int>`

Token block size for hash-based prompt synthesis when dataset entries carry `hash_ids`: each `hash_id` maps to a cached block of `block_size` tokens, enabling simulation of KV-cache sharing patterns from production workloads. The total prompt length equals `(num_hash_ids - 1) * block_size + final_block_size`. With `--input-file` this overrides the trace loader's `default_block_size` plugin metadata (16 for `bailian_trace`, 512 for `mooncake_trace`) for loaders that reconstruct prompts from `hash_ids`; it has no effect on `baseten_trace`, which replays literal recorded prompts. Set it when a trace was recorded at a block size different from its loader default (e.g. a Mooncake-format trace recorded at 16).
<br/>_Constraints: ≥ 1_

#### `--seq-dist`, `--sequence-distribution` `<str>`

Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation. Format: `ISL,OSL:prob;ISL,OSL:prob` (semicolons separate pairs, probabilities are percentages 0-100 that must sum to 100). Supports optional stddev: `ISL|stddev,OSL|stddev:prob`. Examples: `128,64:25;512,128:50;1024,256:25` or with variance: `256|10,128|5:40;512|20,256|10:60`. Also supports bracket `[(256,128):40,(512,256):60]` and JSON formats.

#### `--random-range-ratio` `<str>`

Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means. The window is computed from `--random-corpus-style` (defaults to `vllm`): vllm style → `[floor(mean*(1-r)), ceil(mean*(1+r))]` (symmetric); sglang style → `[max(1, int(mean*r)), mean]` (lower-bounded). Accepts a single float applied to both ISL and OSL. The JSON object form `{"input": 0.3, "output": 0.5}` for independent values is accepted only under vllm style; sglang style applies one ratio to both and requires a plain float. Requires both `--isl` and `--osl` to be set explicitly — there is no default mean for either. Mutually exclusive with `--seq-dist`. Under vllm style with a tokenizer configured, the ISL mean is automatically reduced by `tokenizer.num_special_tokens_to_add(pair=False)` so `--isl` represents total server-side input tokens, matching `vllm bench serve` semantics; sglang style applies no such adjustment.

#### `--random-corpus-style` `<str>`

Benchmark style for RANDOM corpus generation. Controls range ratio formula, token pool composition, and other per-tool behaviors. `vllm` (default) mirrors `vllm bench serve`: symmetric range window, non-special token pool (special tokens excluded). `sglang` mirrors `sglang.benchmark.serving` run with `--dataset-name random-ids`: lower-bounded range window, full `range(vocab_size)` token pool (no exclusion). Applies in two independent places: token-pool selection whenever `--prompt-corpus random` is set (including with no `--random-range-ratio`, where the pool is the only thing the style selects), and the range-window formula, special-token accounting and RNG algorithm whenever `--random-range-ratio` is set — the latter regardless of corpus.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `vllm` | _default_ | vllm bench serve semantics: symmetric window ``[floor(mean*(1-r)), ceil(mean*(1+r))]``. r=0 is fixed at mean; larger r widens the window on both sides. r must be in [0, 1). Special tokens excluded from the sampling pool. BOS subtracted from ISL mean. |
| `sglang` |  | sglang ``benchmark.serving`` semantics under ``--dataset-name random-ids``: lower-bounded window ``[max(1, int(mean*r)), mean]``. r=0 allows full variability [1, mean]; r=1 fixes length at mean. Full vocab_size range used for token sampling (no special-token exclusion). No BOS adjustment. The default ``--dataset-name random`` is a different algorithm upstream (repeat/truncate ShareGPT token ids) and is not what this style mirrors. |

### Output Sequence Length (OSL)

#### `--prompt-output-tokens-mean`, `--output-tokens-mean`, `--osl` `<str>`

Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets. If specified, included in request payload to limit generation length. When not set, model determines output length. Pass a comma-separated list (e.g. `--osl 128,256,512`) to sweep over multiple output lengths; the converter promotes the list to a sweep on datasets.main.prompts.osl.mean before AIPerfConfig validation.

#### `--prompt-output-tokens-stddev`, `--output-tokens-stddev`, `--osl-stddev` `<int>`

Standard deviation for output token length requests. Creates variability in `max_completion_tokens` field across requests, simulating mixed response length requirements. Lengths follow normal distribution. Only applies when `--prompt-output-tokens-mean` is set. Pass a comma-separated list (e.g. `--osl-stddev 5,25,100`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.osl.stddev. Pair with a zip-mode `--osl` sweep to model realistic output-length variance across traffic tiers.
<br/>_Default: `0`_

### Audio Input

#### `--audio-batch-size`, `--batch-size-audio` `<int>`

The number of audio inputs to include in each request. Supported with the `chat` endpoint type for multimodal models.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--audio-length-mean` `<float>`

Mean duration in seconds for synthetically generated audio files. Audio lengths follow a normal distribution around this mean (±`--audio-length-stddev`). Used when `--audio-batch-size` > 0 for multimodal benchmarking. Generated audio is random noise with specified sample rate, bit depth, and format.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-length-stddev` `<float>`

Standard deviation for synthetic audio duration in seconds. Creates variability in audio lengths when > 0, simulating mixed-duration audio inputs. Durations follow normal distribution. Set to 0 for uniform audio lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-format` `<str>`

File format for generated audio files. Supports `wav` (uncompressed PCM, larger files) and `mp3` (compressed, smaller files). Format choice affects file size in multimodal requests but not audio characteristics (sample rate, bit depth, duration).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `wav` | _default_ | WAV format. Uncompressed audio, larger file sizes, best quality. |
| `mp3` |  | MP3 format. Compressed audio, smaller file sizes, good quality. |

#### `--audio-depths` `<list>`

List of audio bit depths in bits to randomly select from when generating audio files. Each audio file is assigned a random depth from this list. Common values: `8` (low quality), `16` (CD quality), `24` (professional), `32` (high-end). Specify multiple values (e.g., `--audio-depths 16 24`) for mixed-quality testing.
<br/>_Constraints: min: 1_
<br/>_Default: `[16]`_

#### `--audio-sample-rates` `<list>`

A list of audio sample rates to randomly select from in kHz. Common sample rates are 16, 44.1, 48, 96, etc.
<br/>_Constraints: min: 1_
<br/>_Default: `[16.0]`_

#### `--audio-num-channels` `<int>`

Number of audio channels for synthetic audio generation. `1` = mono (single channel), `2` = stereo (left/right channels). Stereo doubles file size but simulates realistic audio for models supporting spatial audio processing. Most speech models use mono.
<br/>_Constraints: ≥ 1, ≤ 2_
<br/>_Default: `1`_

### Image Input

#### `--image-width-mean` `<float>`

Mean width in pixels for synthetically generated images. Image widths follow a normal distribution around this mean (±`--image-width-stddev`). Combined with `--image-height-mean` to determine image dimensions and file sizes for multimodal benchmarking.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-width-stddev` `<float>`

Standard deviation for synthetic image widths in pixels. Creates variability in horizontal resolution when > 0, simulating mixed-resolution image inputs. Widths follow normal distribution. Set to 0 for uniform image widths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-mean` `<float>`

Mean height in pixels for synthetically generated images. Image heights follow a normal distribution around this mean (±`--image-height-stddev`). Used when `--image-batch-size` > 0 for multimodal vision benchmarking. Generated images are resized from source images in `assets/source_images` directory.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-stddev` `<float>`

Standard deviation for synthetic image heights in pixels. Creates variability in vertical resolution when > 0, simulating mixed-resolution image inputs. Heights follow normal distribution. Set to 0 for uniform image heights.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-batch-size`, `--batch-size-image` `<int>`

Number of images to include in each multimodal request. Supported with `chat` endpoint type for vision-language models. Each image is generated by randomly sampling and resizing source images from `assets/source_images` directory to specified dimensions. Set to 0 to disable image inputs. Higher batch sizes test multi-image understanding and increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--image-format` `<str>`

Image file format for generated images. Choose `png` for lossless compression (larger files, best quality), `jpeg` for lossy compression (smaller files, good quality), or `random` to randomly select between PNG and JPEG for each image. Format affects file size in multimodal requests and encoding overhead.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `png` | _default_ | PNG format. Lossless compression, larger file sizes, best quality. |
| `jpeg` |  | JPEG format. Lossy compression, smaller file sizes, good for photos. |
| `random` |  | Randomly select PNG or JPEG for each image. |

#### `--image-source` `<str>`

Source image generation mode (default `noise`). `noise` generates random noise images on the fly at the requested dimensions — no files on disk required, and the pool is effectively unbounded so servers cannot dedupe on identical inputs. `assets` indexes images from the built-in `assets/source_images` directory (ships with a small set of 4 images) and lazily loads them at the requested dimensions. A path to a directory indexes images from the given directory (e.g. `--image-source ./source_images`). Note: random-noise images are roughly incompressible, so payload bytes are larger than equivalent natural images.
<br/>_Default: `noise`_

#### `--image-source-sampling` `<str>`

How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`. `random-with-replacement` draws each source image independently; repeats may occur immediately. `shuffle-cycle` draws every source image once per shuffled cycle, reshuffling after exhaustion. `sequential-cycle` walks source images in sorted load order and wraps after exhaustion. For `noise`, only `random-with-replacement` is valid because there is no finite source pool.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `random-with-replacement` | _default_ | Draw each source image independently; repeats may occur immediately. |
| `shuffle-cycle` |  | Draw every source image once per shuffled cycle; reshuffle after exhaustion. |
| `sequential-cycle` |  | Walk source images in sorted load order; wrap after exhaustion. |

### Video Input

#### `--video-batch-size`, `--batch-size-video` `<int>`

Number of video files to include in each multimodal request. Supported with `chat` endpoint type for video understanding models. Each video is generated synthetically with specified duration, FPS, resolution, and codec. Set to 0 to disable video inputs. Higher batch sizes test multi-video understanding and significantly increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--video-duration` `<float>`

Duration in seconds for each synthetically generated video clip. Combined with `--video-fps`, determines total frame count (frames = duration × FPS). Longer durations increase file size and processing time. Typical values: 1-10 seconds for testing. Requires FFmpeg for video generation.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `5.0`_

#### `--video-fps` `<int>`

Frames per second for generated video. Higher FPS creates smoother video but increases frame count and file size. Common values: `4` (minimal motion, recommended for Cosmos models), `24` (cinematic), `30` (standard video), `60` (high frame rate). Total frames = `--video-duration` × FPS.
<br/>_Constraints: ≥ 1_
<br/>_Default: `4`_

#### `--video-width` `<int>`

Video frame width in pixels. Must be specified together with `--video-height` (both or neither). Determines video resolution and file size. Common resolutions: `640×480` (SD), `1280×720` (HD), `1920×1080` (Full HD). If not specified, uses codec/format defaults.
<br/>_Constraints: ≥ 1_

#### `--video-height` `<int>`

Video frame height in pixels. Must be specified together with `--video-width` (both or neither). Combined with width determines aspect ratio and total pixel count per frame. Higher resolution increases processing demands and file size.
<br/>_Constraints: ≥ 1_

#### `--video-synth-type` `<str>`

Algorithm for generating synthetic video content. Different types produce different visual patterns for testing. Options: `moving_shapes` (animated geometric shapes), `grid_clock` (grid with rotating clock hands), `noise` (random pixel frames). Content doesn't affect semantic meaning but may impact encoding efficiency and file size.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `moving_shapes` | _default_ | Generate videos with animated geometric shapes moving across the frame |
| `grid_clock` |  | Generate videos with a grid pattern and frame number overlay for frame-accurate verification |
| `noise` |  | Generate videos with random noise frames |

#### `--video-format` `<str>`

Container format for generated video files. Supports `webm` (VP9, recommended, BSD-licensed) and `mp4` (widely compatible container, VP9 by default). Format choice affects compatibility, file size, and encoding options. `mp4` is the more portable container, but note that the default VP9 video and Opus audio are less widely supported by players than H.264/AAC would be.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `mp4` |  | MP4 container. Widely compatible, good for H.264/H.265 codecs. |
| `webm` | _default_ | WebM container. Open format, optimized for web, good for VP9 codec. |

#### `--video-codec` `<str>`

The video codec to use for encoding. Common options: libvpx-vp9 (CPU, BSD-licensed, default), libvpx (CPU, BSD-licensed, VP8). Any codec the local FFmpeg supports can be used, but the AIPerf container ships a minimal FFmpeg build limited to VP8/VP9 video with Vorbis/Opus audio; codecs such as libx264 or h264_nvenc require an FFmpeg build that includes them.
<br/>_Default: `libvpx-vp9`_

#### `--video-audio-sample-rate` `<float>`

Audio sample rate in Hz or kHz for the embedded audio track. Common values: 8/8000 (telephony), 16/16000 (speech), 44.1/44100 (CD quality), 48/48000 (professional). Higher sample rates increase audio fidelity and file size.
<br/>_Constraints: ≥ 8, ≤ 96000_
<br/>_Default: `44100`_

#### `--video-audio-num-channels` `<int>`

Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo. When set to 1 or 2, a Gaussian noise audio track matching the video duration is muxed into each video via FFmpeg.
<br/>_Constraints: ≥ 0, ≤ 2_
<br/>_Default: `0`_

#### `--video-audio-codec` `<str>`

Audio codec for the embedded audio track. If not specified, auto-selects based on video format: libopus for MP4, libvorbis for WebM. Options: libvorbis, libopus, aac. The AIPerf container ships only libvorbis and libopus; aac requires an FFmpeg build that includes an AAC encoder. libopus always encodes at 48 kHz, so any --video-audio-sample-rate is resampled during muxing.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `aac` |  | AAC codec. Not built into the AIPerf container's FFmpeg; selecting it requires an FFmpeg build that includes an AAC encoder. |
| `libvorbis` |  | Vorbis codec. Default for WebM containers. |
| `libopus` |  | Opus codec. Default for MP4 containers. Always encodes at 48 kHz regardless of the requested sample rate. |

#### `--video-audio-depth` `<str>`

Audio bit depth for the embedded audio track. Supported values: 8, 16, 24, or 32 bits. Higher bit depths provide greater dynamic range but increase file size.
<br/>_Default: `16`_

### Rankings

#### `--rankings-passages-mean` `<int>`

Mean number of passages to include per ranking request. For `rankings` endpoint type, each request contains a query and multiple passages to rank. Passages follow normal distribution around this mean (±`--rankings-passages-stddev`). Higher values test ranking at scale but increase request payload size and processing time.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--rankings-passages-stddev` `<int>`

Standard deviation for number of passages per ranking request. Creates variability in ranking workload complexity. Passage counts follow normal distribution. Set to 0 for uniform passage counts across all requests.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-passages-prompt-token-mean` `<int>`

Mean token length for each passage in ranking requests. Passages are synthetically generated text with lengths following normal distribution around this mean (±`--rankings-passages-prompt-token-stddev`). Longer passages increase input processing demands and request size.
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-passages-prompt-token-stddev` `<int>`

Standard deviation for passage token lengths in ranking requests. Creates variability in passage sizes, simulating realistic heterogeneous document collections. Token lengths follow normal distribution. Set to 0 for uniform passage lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-query-prompt-token-mean` `<int>`

Mean token length for query text in ranking requests. Each ranking request contains one query and multiple passages. Queries are synthetically generated with lengths following normal distribution around this mean (±`--rankings-query-prompt-token-stddev`).
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-query-prompt-token-stddev` `<int>`

Standard deviation for query token lengths in ranking requests. Creates variability in query complexity, simulating realistic user search patterns. Token lengths follow normal distribution. Set to 0 for uniform query lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

### Synthesis

#### `--synthesis-speedup-ratio` `<float>`

Multiplier for timestamp scaling in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-len-multiplier` `<float>`

Multiplier for core prefix branch lengths in radix tree.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-root-multiplier` `<int>`

Number of independent radix trees to distribute traces across.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--synthesis-prompt-len-multiplier` `<float>`

Multiplier for leaf path (unique prompt) lengths.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-output-len-multiplier` `<float>`

Multiplier for output lengths in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-max-isl` `<int>`

Maximum input sequence length for filtering. Traces with input_length > max_isl are skipped.
<br/>_Constraints: ≥ 1_

#### `--synthesis-max-osl` `<int>`

Maximum output sequence length cap for top-level (parent) turns. Turns with output_length > max_osl are capped to max_osl. Subagent child turns are intentionally uncapped so their decode load stays faithful; flat-chain sidecars still honor the cap.
<br/>_Constraints: ≥ 1_

### Load Generator

#### `--benchmark-duration` `<str>`

Maximum benchmark runtime in seconds. When set, AIPerf stops issuing new requests after this duration, Responses received within `--benchmark-grace-period` after duration ends are included in metrics. Pass a comma-separated list (e.g. `--benchmark-duration 30,60,120`) to sweep over multiple durations; the converter promotes the list to a sweep on phases.profiling.duration before AIPerfConfig validation.

#### `--benchmark-grace-period` `<float>`

The grace period in seconds to wait for responses after benchmark duration ends. Only applies when --benchmark-duration is set. Responses received within this period are included in metrics. Use 'inf' to wait indefinitely for all responses.
<br/>_Constraints: ≥ 0_
<br/>_Default: `30.0`_

#### `--concurrency` `<str>`

Number of concurrent requests to maintain. AIPerf issues a new request immediately when one completes, maintaining this level of in-flight requests. Can be combined with `--request-rate` to control the request rate. Pass a comma-separated list (e.g. `--concurrency 10,20,30`) to sweep over multiple concurrencies; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--prefill-concurrency` `<str>`

Max concurrent requests waiting for first token (prefill phase). Limits how many requests can be in the prefill/prompt-processing stage simultaneously. Pass a comma-separated list (e.g. `--prefill-concurrency 1,2,4`) to sweep over multiple values; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--request-concurrency` `<int>`

Max total in-flight requests (must be >= 1). Caps every wire request -- roots AND sub-agent forks -- from dispatch until the response returns, unlike --concurrency (which caps session trees and lets forks oversubscribe) and --prefill-concurrency (which releases at first token). Use it to bound the total in-flight requests an engine can see. If unset, total in-flight is unbounded.
<br/>_Constraints: ≥ 1_

#### `--request-rate` `<str>`

Target request rate in requests per second. AIPerf generates request timing according to `--request-rate-mode` to achieve this average rate. Can be combined with `--concurrency` to control the number of concurrent requests. Supports fractional rates (e.g., `0.5` = 1 request every 2 seconds). Pass a comma-separated list (e.g. `--request-rate 10,20,50`) to sweep over multiple rates; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--continuation-dispatch` `<str>`

Schedule profiling root continuation turns at the next rate slot (rate_slot, default), or after think time without consuming a session arrival slot (direct). Requires constant, poisson, or gamma request-rate scheduling; concurrency and request limits still apply. DAG children use their independent dispatch path.
<br/>_Default: `rate_slot`_

#### `--arrival-pattern`, `--request-rate-mode` `<str>`

Sets the arrival pattern for the load generated by AIPerf. Valid values: constant, poisson, gamma. `constant`: Generate requests at a fixed rate. `poisson`: Generate requests using a poisson distribution. `gamma`: Generate requests using a gamma distribution with tunable smoothness.
<br/>_Choices: [`concurrency_burst`, `constant`, `gamma`, `poisson`]_
<br/>_Default: `poisson`_

#### `--arrival-smoothness`, `--vllm-burstiness` `<float>`

Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma). Controls the shape of the arrival pattern: - 1.0: Poisson-like (exponential inter-arrivals, default) - &lt;1.0: Bursty/clustered arrivals (higher variance) - >1.0: Smooth/regular arrivals (lower variance) Compatible with vLLM's --burstiness parameter (same value = same distribution).
<br/>_Constraints: > 0_

#### `--request-count`, `--num-requests` `<str>`

The maximum number of requests to send. When none of `--request-count`, `--num-conversations`, or `--benchmark-duration` is set, the run is bounded automatically: trace datasets replay every record, `dag_jsonl` runs every root session, benchmark suites (SPEED-Bench, `spec_al_*`, `spec_bench`) run one full pass over every loaded conversation, concurrency runs send `max(10, 2 * concurrency)` requests (the largest value for a `--concurrency` sweep or `--search-space` concurrency range), and request-rate and user-centric runs send 10. Pass a comma-separated list (e.g. `--request-count 100,500,1000`) to sweep over multiple request counts; the converter promotes the list to a sweep on phases.profiling.requests before AIPerfConfig validation.

#### `--concurrency-ramp-duration` `<float>`

Duration in seconds to ramp session concurrency from 1 to target. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp prefill concurrency from 1 to target.
<br/>_Constraints: > 0_

#### `--request-rate-ramp-duration` `<float>`

Duration in seconds to ramp request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration), ensuring correct behavior for target rates below 1 QPS. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--request-rate-series` `<str>`

JSON file containing request-rate points for piecewise-linear request-rate control.

#### `--failed-request-threshold` `<float>`

Abort the run early when (failed_records / total_records) exceeds this ratio. Default None disables the check. Only PROFILING-phase records count toward the ratio. A grace floor of max(concurrency, 10) records must accumulate before the check is armed, so a single early failure cannot kill the run. When the threshold is exceeded a PROFILE_CANCEL is broadcast: in-flight requests drain via the normal cancel path, partial results are still aggregated, and the run exits non-zero. Pairs with the AGENTIC_REPLAY context-overflow drop in record_processor_service so the rate measures real failures only.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_

#### `--trajectory-start-min-ratio` `<float>`

AGENTIC_REPLAY only: lower bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. Sampled per trajectory at trajectory-build time; deterministic given --random-seed.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.25`_

#### `--trajectory-start-max-ratio` `<float>`

AGENTIC_REPLAY only: upper bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. The effective per-trace ceiling is min(int(max_ratio * n), n - 2) so at least one profile turn remains after warmup.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.75`_

#### `--trajectory-start-weighting` `<str>`

AGENTIC_REPLAY only: how the lanes the run starts with weight the traces they draw. 'none' (default) takes the next trace from the dataset sampler, whatever its length. 'request-count' draws each trace in proportion to its eligible start turns. 'output-tokens' draws each trace in proportion to the recorded output tokens of those turns, an estimate of the time lanes spend on it, so traces that take longer to replay hold more of the starting lanes, as in a long run. Both draw with replacement and need a cache-bust target or --allow-dataset-wrap. The start turn inside the trace stays uniform. Lanes started later always take the next trace from the sampler, from its first turn.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `none` | _default_ | No weighting: each starting lane takes the next trace from the dataset sampler, whatever its length. |
| `request-count` |  | Each starting lane draws a trace with probability proportional to its eligible start turns (about its request count), with replacement: every eligible start turn of the dataset is equally likely. Exact when every turn takes as long. Needs no recorded output length. |
| `output-tokens` |  | Each starting lane draws a trace with probability proportional to the recorded output tokens of its eligible start turns, with replacement. Output length stands for the time a turn holds its lane, so traces whose turns generate more hold more of the starting lanes, as in a long run. Needs a recorded output length on every turn. |

#### `--burst-phase-starts`

AGENTIC_REPLAY only: collapse the WARMUP-start and PROFILING-start dispatches into synchronized bursts instead of preserving recorded spacing. By default (False), WARMUP requests are aligned globally so every trajectory reaches t* together. PROFILING subtracts one phase-wide minimum from every first request offset: the earliest request starts immediately and all other trajectories retain their recorded spacing. Pass --burst-phase-starts to subtract a separate minimum per lane, making every lane start immediately. Subsequent inter-turn delays are timing-faithful in either mode.
<br/>_Flag (no value required)_

#### `--trace-idle-gap-cap-seconds` `<float>`

Hard ceiling (seconds) for observed runtime idle time within each AgentX trajectory tree. The idle clock covers initial future work and restarts when the final in-flight request across the root and all descendant streams completes. If no request from that tree reaches the wire before the cap, AIPerf uniformly advances only that tree's pending replay timers. Dataset timestamps are unchanged, and request order, spawn/join dependencies, and replay barriers remain authoritative. Defaults to None (no per-trace runtime idle cap).
<br/>_Constraints: ≥ 0.0_

#### `--agentic-replay-lifecycle` `<str>`

Agentic replay admission: steady-state recycles traces; finite selects agentic replay timing and runs each eligible root from turn 0 once, ending after all descendants finish. Finite requires HTTP and a profiling concurrency phase without warmup, stop conditions, cancellation, or trace-delay compression.
<br/>_Choices: [`steady-state`, `finite`]_
<br/>_Default: `steady-state`_

#### `--system-idle-gap-cap-seconds` `<float>`

AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled. When no requests are in flight or ready, all pending request timers shift earlier uniformly so the next request arrives within this limit. Per-trace timing is otherwise preserved. None disables the cap.
<br/>_Constraints: ≥ 0.0_

### Scenario

#### `--scenario` `<str>`

Lock all benchmark invariants for a named scenario ('agentx' or 'inferencex-agentx-mvp'). Conflicts with the locked invariants raise ScenarioLockError at startup unless --unsafe-override is also passed. Distinct from the sweep ``scenarios`` strategy (hand-picked named runs).

#### `--unsafe-override`

Convert scenario lock errors to warnings; stamps submission_valid=false in the aggregate output. No-op without --scenario.
<br/>_Flag (no value required)_

### Warmup

#### `--warmup-request-count`, `--num-warmup-requests` `<int>`

The maximum number of warmup requests to send before benchmarking. If not set and no --warmup-duration is set, then no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--warmup-duration` `<float>`

The maximum duration in seconds for the warmup phase. If not set, it will use the `--warmup-request-count` value. If neither are set, no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--agentic-cache-warmup-duration` `<float>`

Additional agentic replay warmup duration in seconds. After the normal snapshot warmup drains, AIPerf continues the live trajectories without recorded idle delays and with outputs capped at 10 tokens, then drains and resumes profiling from the resulting trajectory state using each live stream's full next-turn delay. Mutually exclusive with --warmup-requests-per-lane.
<br/>_Constraints: > 0_

#### `--warmup-requests-per-lane` `<int>`

Deterministic agentic cache-pressure warmup request budget per concurrency lane, additional to mandatory snapshot primers. For example, 10 with concurrency 16 sends 160 additional cache-pressure requests after the primers. Mutually exclusive with --agentic-cache-warmup-duration.
<br/>_Constraints: > 0_

#### `--agentic-warmup-grace-period` `<float>`

AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends. The agentic warmup is synthesized from the profiling phase rather than a user-declared warmup phase, so it does NOT honor `--warmup-grace-period` (which requires `--warmup-duration`). If not set, the warmup barrier waits indefinitely until every primed trajectory returns.
<br/>_Constraints: ≥ 0_

#### `--num-warmup-sessions` `<int>`

The number of sessions to use for the warmup phase. If not set, it will use the `--warmup-request-count` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-concurrency` `<int>`

The concurrency value to use for the warmup phase. If not set, it will use the `--concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-prefill-concurrency` `<int>`

The prefill concurrency value to use for the warmup phase. If not set, it will use the `--prefill-concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-request-concurrency` `<int>`

The total in-flight request cap to use for the warmup phase. Falls back to `--request-concurrency` only when that flag is given on the command line. A phase declared in a config file keeps its own `request_concurrency` (unset means uncapped).
<br/>_Constraints: ≥ 1_

#### `--warmup-request-rate` `<float>`

The request rate to use for the warmup phase. If not set, it will use the `--request-rate` value.
<br/>_Constraints: > 0_

#### `--warmup-arrival-pattern` `<str>`

The arrival pattern to use for the warmup phase. If not set, it will use the `--arrival-pattern` value. Valid values: constant, poisson, gamma.

#### `--warmup-grace-period` `<float>`

The grace period in seconds to wait for responses after warmup phase ends. Only applies when warmup is enabled. Responses received within this period are included in warmup completion. If not set, waits indefinitely for all warmup responses.
<br/>_Constraints: ≥ 0_

#### `--warmup-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup session concurrency from 1 to target. If not set, uses `--concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup prefill concurrency from 1 to target. If not set, uses `--prefill-concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-request-rate-ramp-duration` `<float>`

Duration in seconds to ramp warmup request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration). If not set, uses `--request-rate-ramp-duration` value.
<br/>_Constraints: > 0_

### User-Centric Rate

#### `--user-centric-rate` `<float>`

Enable user-centric rate limiting mode with the specified request rate (QPS). Each user has a gap = num_users / qps between turns. Users block on their previous turn (no interleaving within a user). New users are spawned on a fixed schedule to maintain steady-state throughput. Designed for KV cache benchmarking with realistic multi-user patterns. Requires --num-users to be set.
<br/>_Constraints: > 0_

#### `--num-users` `<str>`

The number of initial users to use for --user-centric-rate mode. Pass a comma-separated list (e.g. `--num-users 4,8,16`) to sweep over user counts; the converter promotes the list to a sweep on phases.profiling.users before AIPerfConfig validation.

### Request Cancellation

#### `--request-cancellation-rate` `<float>`

Percentage (0-100) of requests to cancel for testing cancellation handling. Cancelled requests are sent normally but aborted after `--request-cancellation-delay` seconds. Useful for testing graceful degradation and resource cleanup.
<br/>_Constraints: > 0.0, ≤ 100.0_

#### `--request-cancellation-delay` `<float>`

Seconds to wait after the request is fully sent before cancelling. A delay of 0 means 'send the full request, then immediately disconnect'. Requires --request-cancellation-rate to be set.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `0.0`_

### Output

#### `--output-artifact-dir`, `--artifact-dir` `<str>`

Output directory for all benchmark artifacts including metrics (`.csv`, `.json`, `.jsonl`), raw data (`_raw.jsonl`), GPU telemetry (`_gpu_telemetry.jsonl`), and time-sliced metrics (`_timeslices.csv/json`). Directory created if it doesn't exist. All output file paths are constructed relative to this directory.
<br/>_Default: `artifacts`_

#### `--profile-export-prefix`, `--profile-export-file` `<str>`

Base filename for ALL exported files. With prefix='foo' every output becomes `foo.csv`, `foo.json`, `foo_timeslices.{csv,json}`, `foo.jsonl`, `foo_raw.jsonl`, `foo_outputs.json`, `foo_gpu_telemetry.jsonl`, and `foo_server_metrics.{jsonl,json,csv,parquet}`. When unset (the default), historical per-file names are used: `profile_export_aiperf.{csv,json}` for the summary, `profile_export.jsonl` and `profile_export_raw.jsonl` for records, `outputs.json`, `gpu_telemetry_export.jsonl`, and `server_metrics_export.*`. Known suffixes (e.g. `_raw.jsonl`, `_outputs.json`, `_timeslices.csv`, `_server_metrics.parquet`) are stripped from the supplied value.

#### `--export-level`, `--profile-export-level` `<str>`

Controls which output files are generated. `summary`: Only aggregate metrics files (`.csv`, `.json`). `records`: Includes per-request metrics (`.jsonl`). `raw`: Includes raw request/response data (`_raw.jsonl`) and, unless `--no-export-outputs-json` is passed, the generated text (`_outputs.json`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `summary` |  | Export only aggregated/summarized metrics (most compact) |
| `records` | _default_ | Export per-record metrics after aggregation with display unit conversion (CLI default) |
| `raw` |  | Export raw parsed records with full request/response data (most detailed) |

#### `--slice-duration` `<float>`

Duration in seconds for time-sliced metric analysis. When set, AIPerf divides the benchmark timeline into fixed-length windows and computes metrics separately for each window. This enables analysis of performance trends and variations over time (e.g., warmup effects, degradation under sustained load).
<br/>_Constraints: > 0_

#### `--auto-plot`, `--no-auto-plot`

Auto-invoke `aiperf plot` against the artifact directory after the benchmark completes. None = defer to recipe default (False if no recipe). True/False = explicit override. Failures are logged but do not fail the command unless --plot-required is set.

#### `--plot-required`

Treat auto-plot failures as fatal: re-raise so `aiperf profile` exits non-zero. Only meaningful when auto-plot is on. Default False = warn and continue.
<br/>_Flag (no value required)_

#### `--export-outputs-json`, `--no-export-outputs-json`

Export generated response text after the run. When enabled, the raw generated-text payload for each request is written to `outputs.json` in the artifact directory, or to `<prefix>_outputs.json` when `--profile-export-prefix` is set (prefix `foo` gives `foo_outputs.json`). Implied by `--export-level raw`; pass `--no-export-outputs-json` to opt out of the extra file while keeping raw export.

#### `--otel-url` `<str>`

OTLP/HTTP metrics endpoint URL.

#### `--stream` `<list>`

Select which AIPerf telemetry domains to stream over OTel. Valid values: 'metrics', 'timing', or 'default'. 'default' streams both metrics and timing. Examples: --stream metrics | --stream timing | --stream metrics timing.

#### `--otel-resource-attributes` `<list>`

Custom OTel resource attributes as key=value pairs. Merged into the default resource attributes on every exported metric.

#### `--gen-ai-provider` `<str>`

GenAI semantic convention provider override.

#### `--mlflow-tracking-uri` `<str>`

MLflow tracking URI.

#### `--mlflow-experiment` `<str>`

MLflow experiment name.

#### `--mlflow-run-name` `<str>`

MLflow run name.

#### `--mlflow-tag` `<list>`

Additional MLflow run tags to attach on upload. Specify as key:value pairs (e.g., --mlflow-tag team:perf) or as JSON string.

#### `--mlflow-parent-run-id` `<str>`

Optional MLflow parent run ID.

#### `--mlflow-artifact-glob` `<list>`

Artifact glob overrides for MLflow upload. Can be specified multiple times or as a comma-separated list.

#### `--wandb-project` `<str>`

Weights & Biases project name. Setting this enables wandb export.

#### `--wandb-entity` `<str>`

Weights & Biases entity (team or user). Defaults to the API key's default entity.

#### `--wandb-run-name` `<str>`

Weights & Biases run name.

#### `--wandb-tag` `<list>`

Additional Weights & Biases run tags to attach on upload. Can be specified multiple times or as a comma-separated list.

### HTTP Trace

#### `--export-http-trace`

Include HTTP trace data (timestamps, chunks, headers, socket info) in profile_export.jsonl. Computed metrics (http_req_duration, http_req_waiting, etc.) are always included regardless of this setting. See the HTTP Trace Metrics guide for details on trace data fields.
<br/>_Flag (no value required)_

#### `--show-trace-timing`

Display HTTP trace timing metrics in the console at the end of the benchmark. Shows detailed timing breakdown: blocked, DNS, connecting, sending, waiting (TTFB), receiving, and total duration following k6 naming conventions.
<br/>_Flag (no value required)_

### Server Metrics

#### `--server-metrics` `<list>`

Server metrics collection (ENABLED BY DEFAULT). Automatically collects from inference endpoint base_url + `/metrics`. Optionally specify additional custom Prometheus-compatible endpoint URLs (e.g., http://node1:8081/metrics, https://node2/prometheus). Explicit URL paths are preserved; pathless URLs default to `/metrics`. Use `--no-server-metrics` to disable collection. Example: `--server-metrics node1:8081 node2:9090/metrics` for additional endpoints.

#### `--server-metrics-header` `<list>`

Custom HTTP headers for explicitly configured server-metrics URLs. Specify as `Header:Value` pairs (e.g., `--server-metrics-header "Authorization:Bearer <token>"`) or as a JSON string. Can be specified multiple times. These headers are independent of inference request headers from `--header` / `-H`.

#### `--no-server-metrics`

Disable server metrics collection entirely.

#### `--server-metrics-formats` `<list>`

Specify which output formats to generate for server metrics. Multiple formats can be specified (e.g., `--server-metrics-formats json csv parquet`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `json` | _default_ | Export aggregated statistics in JSON hybrid format with metrics keyed by name. Best for: Programmatic access, CI/CD pipelines, automated analysis. |
| `csv` | _default_ | Export aggregated statistics in CSV tabular format organized by metric type. Best for: Spreadsheet analysis, Excel/Google Sheets, pandas DataFrames. |
| `jsonl` |  | Export raw time-series records in line-delimited JSON format. Best for: Time-series analysis, debugging, visualizing metric evolution. Warning: Can generate very large files for long-running benchmarks. |
| `parquet` |  | Export raw time-series data with delta calculations in Parquet columnar format. Best for: Analytics with DuckDB/pandas/Polars, efficient storage, SQL queries. Includes cumulative deltas from reference point for counters and histograms. |

### Network Latency

#### `--network-latency-automatic`

Automatically measure network latency (DISABLED BY DEFAULT). Opens a fresh TCP connection to the endpoint throughout the run, measures the handshake RTT, and subtracts the mean from request-start-anchored latency metrics (request_latency, time_to_first_token, time_to_first_output_token). Raw metrics are preserved; adjusted values are emitted as separate network_adjusted_* metrics plus a network_rtt summary. Mutually exclusive with --network-latency-mean.
<br/>_Flag (no value required)_

#### `--network-latency-mean` `<float>`

Set a fixed mean network RTT in milliseconds to subtract, bypassing active probing. Implicitly enables network latency adjustment. Mutually exclusive with --network-latency-automatic.
<br/>_Constraints: ≥ 0.0_

#### `--network-latency-ping-interval` `<float>`

Seconds between TCP-handshake RTT probes during profiling (default: 1.0s). Only applies with --network-latency-automatic.
<br/>_Constraints: > 0.0_

### GPU Telemetry

#### `--gpu-telemetry` `<list>`

Enable GPU telemetry console display and optionally specify: (1) 'pynvml' or 'amdsmi' to use a local GPU library instead of DCGM HTTP endpoints, (2) 'dashboard' for realtime dashboard mode, (3) custom DCGM exporter URLs (e.g., http://node1:9401/metrics), (4) custom metrics CSV file (e.g., custom_gpu_metrics.csv). Default: DCGM mode with localhost:9400 and localhost:9401 endpoints. Examples: --gpu-telemetry pynvml | --gpu-telemetry amdsmi | --gpu-telemetry dashboard node1:9400.

#### `--no-gpu-telemetry`

Disable GPU telemetry collection entirely.

### UI

#### `--ui-type`, `--ui` `<str>`

Select the user interface type for displaying benchmark progress. `dashboard` shows real-time metrics in a Textual TUI, `simple` uses TQDM progress bars, `none` disables UI completely. Defaults to `dashboard` in interactive terminals, `none` when not a TTY (e.g., piped or redirected output). Automatically set to `simple` when using `--verbose` or `--extra-verbose` in a TTY.
<br/>_Choices: [`dashboard`, `none`, `simple`]_
<br/>_Default: `dashboard`_

### Multi-Run

#### `--num-profile-runs` `<int>`

Number of profile runs to execute for confidence reporting. Must be between 1 and 10. When set to 1 (default), runs a single benchmark. When set to >1, runs multiple benchmarks and computes aggregate statistics (mean, std, confidence intervals, coefficient of variation) across runs. Useful for quantifying variance and establishing confidence in results.
<br/>_Constraints: ≥ 1, ≤ 10_
<br/>_Default: `1`_

#### `--profile-run-cooldown-seconds` `<float>`

Cooldown duration in seconds between profile runs. Only applies when --num-profile-runs > 1. Allows the system to stabilize between runs (e.g., clear caches, cool down GPUs). Default is 0 (no cooldown).
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--confidence-level` `<float>`

Confidence level for computing confidence intervals (0-1). Only applies when --num-profile-runs > 1. Common values: 0.90 (90%), 0.95 (95%, default), 0.99 (99%). Higher values produce wider confidence intervals.
<br/>_Constraints: > 0, &lt; 1_
<br/>_Default: `0.95`_

#### `--profile-run-disable-warmup-after-first`, `--no-profile-run-disable-warmup-after-first`

Disable warmup for profile runs after the first. Only applies when --num-profile-runs > 1. When True (default), only the first run includes warmup, subsequent runs measure steady-state performance for more accurate aggregate statistics. When False, all runs include warmup (useful for long cooldown periods or when testing cold-start performance).
<br/>_Default: `True`_

#### `--set-consistent-seed`, `--no-set-consistent-seed`

Automatically set random seed for consistent workloads across runs. Only applies when --num-profile-runs > 1. When True (default), automatically sets --random-seed=42 if not specified, ensuring identical workloads across all runs for valid statistical comparison. When False, preserves None seed, resulting in different workloads per run (not recommended for confidence reporting as it produces invalid statistics). If --random-seed is explicitly set, that value is always used regardless of this setting.
<br/>_Default: `True`_

#### `--vary-seed-per-trial`, `--no-vary-seed-per-trial`

When True, derive a distinct seed for each trial of a variation via SHA-256 over (envelope_seed, variation.label, trial). When False (default), all trials of a variation share the same seed, giving pure-runtime variance for confidence intervals. Enable when you want trials to also sample different inputs (captures end-to-end variance at the cost of conflating input noise with runtime noise in the resulting confidence statistics).

#### `--convergence-metric` `<str>`

Target metric name for adaptive convergence stopping. When set with --num-profile-runs > 1, enables adaptive mode that stops early once the metric stabilizes according to --convergence-mode. Uses --num-profile-runs as the maximum run cap. Example metrics: time_to_first_token, request_latency, inter_token_latency.

#### `--convergence-stat` `<str>`

Statistic to evaluate for convergence when using ci_width or cv mode. Common values: avg, p50, p90, p95, p99. Only applies when --convergence-metric is set.
<br/>_Choices: [`avg`, `p50`, `p90`, `p95`, `p99`, `min`, `max`]_
<br/>_Default: `avg`_

#### `--convergence-threshold` `<float>`

Threshold for convergence detection. For ci_width mode: maximum CI width as a fraction of the mean. For cv mode: maximum coefficient of variation. For distribution mode: KS test p-value threshold. When unset, each mode uses its own algorithm-specific default. Only applies when --convergence-metric is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--convergence-mode` `<str>`

Statistical method for convergence detection. ci_width: Stop when Student's t confidence interval width relative to mean is below threshold. cv: Stop when coefficient of variation (std/mean) is below threshold. distribution: Stop when KS test p-value indicates latest run matches prior runs (requires --export-level records or --export-level raw; rejected with --export-level summary). Only applies when --convergence-metric is set.
<br/>_Choices: [`ci_width`, `cv`, `distribution`]_
<br/>_Default: `ci_width`_

#### `--parameter-sweep-cooldown-seconds` `<float>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20). Honored by MultiRunOrchestrator when iterating plan.configs. Default 0.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--parameter-sweep-same-seed`, `--no-parameter-sweep-same-seed`

If true, every sweep variation reuses the same random seed (correlated comparisons). If false (default), each variation derives a unique seed `base_seed + variation.index` so independent draws exercise different inputs. Requires --random-seed when true.

#### `--parameter-sweep-mode` `<str>`

Execution order for sweep + multi-trial composition. 'repeated' (default) iterates trials as the outer loop and variations as the inner loop, so all variations run within trial 1, then within trial 2, etc. 'independent' inverts the loops: all trials at one variation complete before the next variation starts. Both modes produce the same total runs, only the artifact-path layout and submit order differ.
<br/>_Choices: [`independent`, `repeated`]_
<br/>_Default: `repeated`_

#### `--sweep-type` `<str>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed.
<br/>_Default: `grid`_

#### `--no-sweep-table`

Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive, when the dashboard UI is active, or for single-cell sweeps.

#### `--search-space` `<list>`

Adaptive-search space dimensions. Repeatable. Each value is 'path:lo,hi[:kind]', e.g. 'phases.profiling.concurrency:1,1000:int'. Mutually exclusive with magic-list flags (--concurrency 10,20,30) and with explicit sweep blocks. See docs/sweeping/bayesian-optimization.md.

#### `--search-metric` `<str>`

Metric tag to optimize, e.g. 'output_token_throughput'. Required when --search-space is set. Must match a key in RunResult.summary_metrics produced by the run (NOT the flattened '_avg' / '_p99' aggregator-suffixed key).

#### `--search-stat` `<str>`

Statistic on the metric: avg / p50 / p90 / p95 / p99. Defaults to 'avg' when omitted (set by the CLIConfig -> AIPerfConfig converter).

#### `--search-direction` `<str>`

Optimization direction. Required when --search-space is set.

#### `--search-max-iterations` `<int>`

Maximum number of search iterations. Each iteration runs --num-profile-runs benchmarks. Required when --search-space is set.
<br/>_Constraints: ≥ 2, ≤ 200_

#### `--search-initial-points` `<int>`

Random Sobol points before fitting the GP. Defaults to 5 when omitted. Must be &lt; --search-max-iterations.
<br/>_Constraints: ≥ 1_

#### `--search-random-seed` `<int>`

Random seed for reproducible search trajectories. When unset, the planner uses non-deterministic randomness.
<br/>_Constraints: ≥ 0_

#### `--search-planner` `<str>`

Outer-loop search planner plugin. Default `bayesian` is a curated Optuna preset that uses BoTorch qLogNEI/qLogNEHVI when the optional `botorch` extra is installed and otherwise falls back to Optuna TPE with a warning. `optuna` is the expert-mode alternative exposing `--optuna-sampler` (tpe / gp / botorch) and `--optuna-acquisition`. Explicit unavailable optional samplers raise. Third-party planners registered under the `search_planner` plugin category are accepted here. Only applies when --search-space is set.
<br/>_Choices: [`bayesian`, `monotonic_sla`, `smooth_isotonic`, `optuna`]_

#### `--optuna-sampler` `<str>`

Optuna sampler selection. Only consulted when --search-planner=optuna. ``botorch`` is the preferred implicit default and requires the optional ``botorch`` extra; when the implicit default is unavailable, the planner warns and falls back to ``tpe``. Explicit ``botorch`` requests raise if the optional stack is unavailable. ``tpe`` is dep-light and ships with Optuna core. ``gp`` is Optuna's native GP-EI with inequality constraints (Optuna 4.2+) but requires ``torch``.

#### `--optuna-acquisition` `<str>`

Acquisition function override for the Optuna BoTorch sampler. Only consulted when --search-planner=optuna AND --optuna-sampler=botorch; rejected otherwise. ``None`` (default) lets Optuna pick (single-objective unconstrained -> LogEI per Optuna v4.x). ``logei``/``qlogei`` make that explicit. ``qnei`` selects plain noisy EI (Letham 2017). ``qlognei`` selects qLogNoisyExpectedImprovement (Ament 2023, https://arxiv.org/abs/2310.20708) -- BoTorch's strongly recommended modern noisy-EI default; requires ``botorch>=0.10``. Multi-objective variants (``qehvi``/``qnehvi``/``qlognehvi``) are accepted when ``objectives`` has length > 1; the planner rejects them on single-objective configs.

#### `--optuna-terminator` `<str>`

Optional posterior-regret stopping rule layered on top of the three-signal convergence check. Only consulted when --search-planner=optuna. ``regret`` selects Optuna's ``RegretBoundEvaluator`` (Makarova et al. 2022, https://proceedings.mlr.press/v188/makarova22a.html). ``emmr`` selects ``EMMREvaluator`` (Ishibashi et al. 2023, https://proceedings.mlr.press/v206/ishibashi23a.html). Both are in the same family as Wilson 2024's PRB stopping rule and ship in Optuna core (no extra dep). ``none`` (default) disables; convergence is then driven by --search-max-iterations / --improvement-patience / --plateau-cv only.

#### `--search-percentile-pooling` `<str>`

Percentile aggregation strategy when --search-stat is a percentile (p50/p90/p95/p99). ``mean`` (default) computes the BO objective as the arithmetic mean of per-trial percentiles across --num-profile-runs trials. ``pooled`` walks each trial's per-request profile_export.jsonl, accumulates raw samples from successful profiling-phase rows (warmup and error rows are excluded), and computes ``np.percentile`` over the pooled bag -- exposing more tail mass than mean-of-percentiles (correct for SLO claims; same argmax for ranking on monotone problems). ``pooled`` requires --export-level records; if a trial's JSONL is missing or unreadable the planner falls back to mean for that iteration with a warning. Rejected when --search-stat is ``avg``.

#### `--bo-constraint-mode` `<str>`

Deprecated and ignored. The bayesian preset and the optuna expert mode both use Optuna's native ``constraints_func`` (Letham et al. 2019, arXiv:1706.07094), which subsumes both the soft-penalty and EIC formulations. Accepted for backwards compatibility but has no effect: the value flows through ``_converter_optionals._SWEEP_OPTIONAL_FIELDS`` to ``AdaptiveSearchSweep.constraint_mode`` (see ``aiperf.config.sweep.config``), and that field is not read by any planner.

#### `--variant`, `--sweep-variant` `<list>`

Repeatable: each occurrence describes one sweep variation. Format: '[name:] key=value, key=value, ...'. Keys are CLI flag names with the leading '--' stripped, in either kebab-case or snake_case (isl, osl, concurrency, request-rate / request_rate, request-count / request_count, benchmark-duration / benchmark_duration, ...). Multi-occurrence emits a ScenarioSweep. Mutually exclusive with magic-list flags, --search-recipe, and YAML-declared sweeps. Single-occurrence is rejected -- use the standalone --isl / --osl / --concurrency flags for a one-off.

#### `--search-sla` `<list>`

SLA filter to attach to the adaptive-search or grid path. Format: 'metric_tag:stat:op:threshold'. Stat in {avg, min, max, p1, p5, p10, p25, p50, p75, p90, p95, p99}; op in {lt, le, gt, ge}; threshold is a float in the metric's native unit. For request_error_rate, 1 means 1% (percentage points), unlike --error-rate-sla, which accepts a fraction. Repeatable. Example: --search-sla 'time_to_first_token:p95:lt:200' --search-sla 'request_error_rate:avg:lt:1'. Composes with recipe-named SLA flags (--ttft-sla-ms etc.); the final filter list is recipe filters first, then --search-sla filters in CLI order.

#### `--search-sla-tier` `<list>`

Multi-tier SLO grouping flag. Each invocation defines one tier of SLA filters. Format: 'LABEL:FILTER[,FILTER...]' or 'FILTER[,FILTER...]' (auto-labels tier_1, tier_2, ...). Requires 2-10 invocations. Example: --search-sla-tier 'fast:output_token_throughput:avg:gt:300,time_to_first_token:p95:lt:5000' --search-sla-tier 'standard:output_token_throughput:avg:gt:100,time_to_first_token:p95:lt:10000'. When used, all --search-sla filters are still parsed and compose with tier definitions.

#### `--search-recipe` `<str>`

Named search-recipe preset that expands to an adaptive-search or sweep block. Mutually exclusive with explicit --search-* flags. Recipes are registered under the search_recipe plugin category. Example: --search-recipe max-throughput-ttft-sla --ttft-sla-ms 200.

#### `--ttft-sla-ms` `<float>`

Time-to-first-token SLA threshold in milliseconds. Required by TTFT-SLA recipes (e.g. max-throughput-ttft-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--isl-osl-pairs` `<str>`

Paired ISL/OSL workload shapes for the pareto-sweep recipe, e.g. '128/128,512/256,2048/512'. Each pair is '&lt;isl>/&lt;osl>' with positive ints; pairs are comma-separated and whitespace-tolerant. Recipe-only flag; ignored unless --search-recipe pareto-sweep is set.

#### `--itl-sla-ms` `<float>`

Inter-token-latency SLA threshold in milliseconds. Required by ITL-SLA recipes (e.g. max-throughput-itl-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--tpot-sla-ms` `<float>`

Time-per-output-token SLA threshold in milliseconds. Maps to the `inter_token_latency` metric tag (TPOT and ITL are equivalent in this codebase). Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Streaming required.
<br/>_Constraints: > 0_

#### `--e2e-sla-ms` `<float>`

End-to-end request-latency SLA threshold in milliseconds (p99). Maps to the `request_latency` metric tag. Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0_

#### `--error-rate-sla` `<float>`

Maximum acceptable request error rate as a fraction in (0, 1) (e.g. 0.05 = 5%). Maps to the `request_error_rate` metric tag (avg), converting the fraction to the metric's percentage-point scale. Consumed by the max-concurrency-under-sla recipe; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0, &lt; 1_

#### `--slo-attainment-fraction` `<float>`

Minimum fraction of requests that must satisfy ALL configured per-request SLOs (TTFT/TPOT/E2E) for a configuration to be considered feasible by the goodput recipe. Bounded in (0, 1]. Default 0.95 matches DistServe's canonical attainment-fraction convention (https://arxiv.org/pdf/2401.09670). Consumed by the max-goodput-under-slo recipe; ignored otherwise.
<br/>_Constraints: > 0, ≤ 1_

#### `--search-style` `<str>`

Search strategy for the max-concurrency-under-sla recipe. 'smooth_isotonic' (default) runs PAVA + PCHIP smooth-isotonic regression-based 1D SLA-saturation search. 'monotonic' runs a 1D binary-search via the MonotonicSLASearchPlanner (~10-20 iterations). 'bo' runs penalty Bayesian Optimization (~30 iterations). 'optuna' runs the same penalty-BO formulation via the OptunaSearchPlanner (TPE/GP/BoTorch samplers; BoTorch requires the optional botorch extra). 'grid' runs a log-spaced 8-step sweep + sla_breach_knee post-process. Recipe-only flag; ignored unless --search-recipe max-concurrency-under-sla is set.

#### `--degradation-threshold` `<float>`

Relative latency degradation threshold for the concurrency-ramp recipe (e.g. 0.20 = 20%). The recipe's post-process handler reports the first concurrency where p99 latency exceeds baseline * (1 + threshold). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--degradation-metric-tag` `<str>`

ConcurrencyRamp post-process: metric tag for knee detection (default: request_latency). Use, e.g., 'time_to_first_token' to detect the knee on TTFT instead of end-to-end request latency. Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--degradation-stat` `<str>`

ConcurrencyRamp post-process: statistic for knee detection (default: p99). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--isl-min` `<int>`

Minimum input-sequence-length for the prefill-ttft-curve recipe (default 256 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-max` `<int>`

Maximum input-sequence-length for the prefill-ttft-curve recipe (default 32768 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-steps` `<int>`

Number of log-spaced steps for the prefill-ttft-curve recipe's ISL grid (default 8 when omitted). Must be >= 2 — a single-point ramp degenerates and post-process can't compute a baseline. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--concurrency-min` `<int>`

Lower bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1 for concurrency-ramp, 1 for decode-itl-curve). Must be &lt; --concurrency-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-max` `<int>`

Upper bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1000 for concurrency-ramp, 200 for decode-itl-curve). Must be > --concurrency-min. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-steps` `<int>`

Number of log-spaced steps for the concurrency sweep axis used by concurrency-ramp (default 8) and decode-itl-curve (default 6). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--osl-min` `<int>`

Minimum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 64 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-max` `<int>`

Maximum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 1024 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-steps` `<int>`

Number of log-spaced steps for the decode-itl-curve recipe's OSL grid (default 4 when omitted). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

### Accuracy

#### `--accuracy-benchmark` `<str>`

Accuracy benchmark to run (e.g., mmlu, aime, hellaswag). When set, enables accuracy benchmarking mode alongside performance profiling.
<br/>_Choices: [`mmlu`, `mmlu_pro`, `aime`, `hellaswag`, `bigbench`, `aime24`, `aime25`, `math_500`, `gsm8k`, `gpqa_diamond`, `lcb_codegeneration`]_

#### `--accuracy-tasks` `<list>`

Specific tasks or subtasks within the benchmark to evaluate (e.g., specific MMLU subjects). Accepts comma-separated values (e.g. abstract_algebra,anatomy) or repeated flags. If not set, all tasks are included.

#### `--accuracy-n-shots` `<int>`

Number of few-shot examples to include in the prompt. 0 means zero-shot evaluation, None uses the benchmark default (e.g. MMLU=5). Maximum 32.
<br/>_Constraints: ≥ 0, ≤ 32_

#### `--accuracy-enable-cot`, `--accuracy-no-enable-cot`

Enable chain-of-thought prompting for accuracy evaluation. Adds reasoning instructions to the prompt. Defaults to the benchmark's ``default_enable_cot`` metadata when unset (e.g. AIME defaults to True).
<br/>_Flag (no value required)_

#### `--accuracy-grader` `<str>`

Override the default grader for the selected benchmark (e.g., exact_match, math, multiple_choice, code_execution). If not set, uses the benchmark's default grader.
<br/>_Choices: [`exact_match`, `math`, `multiple_choice`, `code_execution`, `lighteval_expr`, `lighteval_latex`, `lighteval_gpqa`, `lighteval_gsm8k`, `mmlu_pro`]_

#### `--accuracy-system-prompt` `<str>`

Custom system prompt to use for accuracy evaluation. Overrides any benchmark-specific system prompt.

#### `--accuracy-verbose`

Enable verbose output for accuracy evaluation, showing per-problem grading details.
<br/>_Flag (no value required)_

### Service

#### `--log-level` `<str>`

Set the logging verbosity level. Controls the amount of output displayed during benchmark execution. Use `TRACE` for debugging ZMQ messages, `DEBUG` for detailed operation logs, or `INFO` (default) for standard progress updates.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `TRACE` |  | Most verbose. Logs all operations including ZMQ messages and internal state changes. |
| `DEBUG` |  | Detailed debugging information. Logs function calls and important state transitions. |
| `INFO` | _default_ | General informational messages. Default level showing benchmark progress and results. |
| `NOTICE` |  | Important informational messages that are more significant than INFO but not warnings. |
| `WARNING` |  | Warning messages for potentially problematic situations that don't prevent execution. |
| `SUCCESS` |  | Success messages for completed operations and milestones. |
| `ERROR` |  | Error messages for failures that prevent specific operations but allow continued execution. |
| `CRITICAL` |  | Critical errors that may cause the benchmark to fail or produce invalid results. |

#### `-v`, `--verbose`

Equivalent to `--log-level DEBUG`. Enables detailed logging output showing function calls and state transitions. Also automatically switches UI to `simple` mode for better console visibility. Does not include raw ZMQ message logging.
<br/>_Flag (no value required)_

#### `-vv`, `--extra-verbose`

Equivalent to `--log-level TRACE`. Enables the most verbose logging possible, including all ZMQ messages, internal state changes, and low-level operations. Also switches UI to `simple` mode. Use for deep debugging.
<br/>_Flag (no value required)_

#### `--record-processor-service-count`, `--record-processors` `<int>`

Number of `RecordProcessor` services to spawn for parallel metric computation. Higher request rates require more processors to keep up with incoming records. If not specified, automatically determined based on worker count (typically 1-2 processors per 8 workers).
<br/>_Constraints: ≥ 1_

#### `--api-port` `<int>`

AIPerf API port (enables HTTP + WebSocket endpoints).
<br/>_Constraints: ≥ 1, ≤ 65535_

#### `--api-host` `<str>`

AIPerf API host (requires --api-port or AIPERF_API_SERVER_PORT to be set).

#### `--stats-interval` `<float>`

Interval in seconds between realtime stats publishes (dashboards and the per-tick log block). 0 disables the log block while dashboards continue to poll. Defaults to 5s under --ui dashboard, 30s otherwise. Overrides AIPERF_UI_REALTIME_METRICS_INTERVAL.
<br/>_Constraints: ≥ 0.0, ≤ 1000.0_

### ZMQ Communication

#### `--zmq-host` `<str>`

Host address for internal ZMQ TCP communication between AIPerf services. Defaults to `127.0.0.1` (localhost) for single-machine deployments. For distributed setups, set to a reachable IP address. All internal service-to-service communication (message bus, dataset manager, workers) uses this host for TCP sockets.
<br/>_Default: `127.0.0.1`_

#### `--zmq-ipc-path` `<str>`

Directory path for ZMQ IPC (Inter-Process Communication) socket files. When using IPC transport instead of TCP, AIPerf creates Unix domain socket files in this directory for faster local communication. Auto-generated in system temp directory if not specified. Only applicable when using IPC communication backend.

#### `--zmq-dual-bind`

Select the ZMQ dual-bind communication backend (IPC + TCP). All dual-bind knobs are cluster-managed; this flag only selects the discriminator and the converter routes downstream to the default.
<br/>_Flag (no value required)_

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

#### `--name` `<str>`

Human-readable name for the benchmark job (DNS label, max 40 chars).

#### `--image` `<str>`

AIPerf container image to use for Kubernetes deployment.
<br/>_Constraints: min: 1_

#### `--image-pull-policy` `<str>`

Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `Always` |  | Every time the kubelet launches a container, it queries the registry to resolve the name to a digest. Uses cached image if digest matches, otherwise pulls the image. |
| `Never` |  | The kubelet does not try fetching the image. Startup fails if the image is not already present locally. |
| `IfNotPresent` |  | The image is pulled only if it is not already present locally. |

#### `--total-workers` `<int>`

Total number of workers, distributed across pods based on runtime.workersPerPod (default 10). E.g., --total-workers 50 = 5 pods × 10 workers. A total at or below runtime.workersPerPod runs on a single pod. Above it, a JobSet cannot express a partial final pod, so a total that is not a multiple of runtime.workersPerPod is rejected: --total-workers 25 is an error, use 20 or 30.
<br/>_Constraints: > 0_
<br/>_Default: `10`_

#### `--ttl-seconds` `<int>`

Seconds to keep pods after completion (None to disable TTL).
<br/>_Constraints: ≥ 0_
<br/>_Default: `300`_

### Kubernetes Node Placement

#### `--node-selector` `<list>`

CLI-only node selector labels (JSON object or repeated key=value).

#### `--tolerations` `<list>`

Pod tolerations as JSON object/array or repeated JSON values.

### Kubernetes Scheduling

#### `--queue-name` `<str>`

Kueue LocalQueue name for gang-scheduling. When set, the JobSet is submitted to Kueue for quota-managed admission.

#### `--priority-class` `<str>`

Kueue WorkloadPriorityClass name for scheduling priority.

### Kubernetes Metadata

#### `--annotations` `<str>`

Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE).

#### `--labels` `<str>`

Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE).

### Kubernetes Secrets

#### `--image-pull-secrets` `<list>`

Image pull secret names.

#### `--env-vars` `<str>`

Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value).

#### `--env-from-secrets` `<str>`

Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key).

#### `--secret-mounts` `<list>`

Secret volume mounts as JSON object/array or repeated JSON values.

#### `--service-account` `<str>`

Service account name for pods.

### Parameters

#### `-d`, `--detach`, `--no-detach`

Exit immediately after deploying (don't wait for completion). Automatically enabled in non-interactive environments (pipes, CI/CD).

#### `--no-wait`

Don't wait for pods to be ready before attaching (advanced). In operator mode this returns as soon as the AIPerfJob is created.

#### `--attach-port` `<int>`

Local port for API port-forward (default: 0 = ephemeral). Direct mode only; operator mode watches the AIPerfJob instead of port-forwarding.
<br/>_Default: `0`_

#### `--skip-endpoint-check`

Skip endpoint health validation before deploying.
<br/>_Flag (no value required)_

#### `--dry-run`

Print what would be submitted to stdout, then exit without contacting the cluster. Operator mode prints the AIPerfJob CR as JSON; --no-operator prints the Namespace, Role, RoleBinding, ConfigMap and JobSet as a multi-document YAML stream. Because no cluster is contacted, the mode shown is assumed, not detected: pass --no-operator to preview direct mode. The CR is also printed before AIPerfJobSpec validation, so a real submission may canonicalize snake_case keys to camelCase or reject keys a dry run prints.
<br/>_Flag (no value required)_

#### `--operator`

Force operator deployment without probing the cluster-scoped AIPerfJob CRD. Use this with a pre-provisioned namespace when RBAC is namespace-scoped.
<br/>_Flag (no value required)_

#### `--no-operator`

Force direct deployment without the operator. On a real (non-dry-run) deploy this is enabled automatically if the AIPerfJob CRD is not installed on the cluster; --dry-run never probes, so it always previews operator mode unless you pass this flag.

<hr/>

## `aiperf kube sweep`

Run a parameter sweep or multi-run benchmark in Kubernetes

### Endpoint

#### `-m`, `--model-names`, `--model` `<list>`

Model name(s) to be benchmarked. Can be a comma-separated list or a single model name.

#### `--model-selection-strategy` `<str>`

When multiple models are specified, this is how a specific model should be assigned to a prompt. round_robin: nth prompt in the list gets assigned to n-mod len(models). random: assignment is uniformly random.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `round_robin` | _default_ | Cycle through models in order. The nth prompt is assigned to model at index (n mod number_of_models). |
| `random` |  | Randomly select a model for each prompt using uniform distribution. |
| `weighted` |  | Select a model with probability proportional to a per-model weight. |

#### `--custom-endpoint`, `--endpoint` `<str>`

Set a custom API endpoint path (e.g., `/v1/custom`, `/my-api/chat`). By default, endpoints follow OpenAI-compatible paths like `/v1/chat/completions`. Use this option to override the default path for non-standard API implementations.

#### `--endpoint-type` `<str>`

The API endpoint type to benchmark. Determines request/response format and supported features. Common types: `chat` (multi-modal conversations), `embeddings` (vector generation), `completions` (text completion). See enum documentation for all supported endpoint types.
<br/>_Choices: [`audio_transcription`, `chat`, `cohere_rankings`, `completions`, `responses`, `messages`, `chat_embeddings`, `embeddings`, `hf_tei_rankings`, `huggingface_generate`, `image_generation`, `image_edit`, `video_generation`, `image_retrieval`, `nim_embeddings`, `nim_rankings`, `solido_rag`, `raw`, `template`]_
<br/>_Default: `chat`_

#### `--streaming`

Enable streaming responses. When enabled, the server streams tokens incrementally as they are generated. Automatically disabled if the selected endpoint type does not support streaming. Enables measurement of time-to-first-token (TTFT) and inter-token latency (ITL) metrics.
<br/>_Flag (no value required)_

#### `--allow-empty-content`

Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.
<br/>_Flag (no value required)_

#### `-u`, `--url` `<list>`

Base URL(s) of the API server(s) to benchmark. Multiple URLs can be specified for load balancing across multiple instances (e.g., `--url http://server1:8000 --url http://server2:8000`). The endpoint path is automatically appended based on `--endpoint-type` (e.g., `/v1/chat/completions` for `chat`). URLs that do not include a scheme (no `://`) have `http://` prepended automatically.
<br/>_Constraints: min: 1_
<br/>_Default: `['http://localhost:8000']`_

#### `--url-strategy` `<str>`

Strategy for selecting URLs when multiple `--url` values are provided. 'round_robin' (default): distribute requests evenly across URLs in sequential order.
<br/>_Choices: [`round_robin`]_
<br/>_Default: `round_robin`_

#### `--url-header` `<list>`

HTTP header to send only to one `--url` target, as `INDEX:Header:Value`, where `INDEX` is the 0-based position of the URL in the `--url` list. Can be specified multiple times. Global `--header` values still apply to every target; on a name clash (case-insensitive) the per-URL value wins. Repeated identical URLs stay distinct targets, so `--url http://localhost:8000 --url http://localhost:8000 --url-header 0:X-data-parallel-rank:0 --url-header 1:X-data-parallel-rank:1` pins each round-robin target to a vLLM data-parallel rank. Values are sent as given (never coerced). Credential-bearing header names are rejected here; pass credentials with `--header` or `--api-key`.

#### `--request-timeout-seconds` `<float>`

Maximum time in seconds to wait for each HTTP request to complete, including connection establishment, request transmission, and response receipt. Applies to both streaming and non-streaming requests. Requests exceeding this timeout are cancelled and recorded as failures.
<br/>_Constraints: > 0_
<br/>_Default: `21600`_

#### `--wait-for-model-timeout` `<float>`

Seconds to wait for endpoint readiness before benchmarking (0 = skip). Sends a real inference request to verify the model is loaded and can generate output.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--wait-for-model-mode` `<str>`

How readiness probes the endpoint: 'models' checks /v1/models, 'inference' sends a canned one-token inference request, and 'both' runs the models check before inference.
<br/>_Default: `inference`_

#### `--wait-for-model-interval` `<float>`

Seconds between endpoint readiness probe attempts.
<br/>_Constraints: > 0.0_
<br/>_Default: `5.0`_

#### `--reset-kv-cache`

Enable once-per-cell KV-cache reset via POST to the endpoint.
<br/>_Flag (no value required)_

#### `--reset-kv-cache-timeout-seconds` `<float>`

Timeout seconds for reset_kv_cache control requests.
<br/>_Constraints: > 0_

#### `--reset-kv-cache-path` `<str>`

Relative path for reset_kv_cache (default /reset_prefix_cache).

#### `--server-profiler`

Enable server profiler start/stop around profiling phases.
<br/>_Flag (no value required)_

#### `--server-profiler-url` `<list>`

Profiler control server URL(s), separate from inference URLs. Repeat for multiple servers. Defaults to the inference endpoint origins.
<br/>_Constraints: min: 1_

#### `--server-profiler-start-body` `<str>`

JSON object sent with profiler start requests, such as '{"num_steps":20,"output_dir":"/tmp/profiles"}'. Defaults to an empty request body.

#### `--server-profiler-timeout-seconds` `<float>`

Timeout seconds for server_profiler control requests.
<br/>_Constraints: > 0_

#### `--server-profiler-start-path` `<str>`

Relative path for profiler start (default /start_profile).

#### `--server-profiler-stop-path` `<str>`

Relative path for profiler stop (default /stop_profile).

#### `--api-key` `<str>`

API authentication key for the endpoint. When provided, automatically included in request headers as `Authorization: Bearer <api_key>`.

#### `--transport`, `--transport-type` `<str>`

Transport protocol to use for API requests. If not specified, auto-detected from the URL scheme (`http`/`https` -> `TransportType.HTTP`). `http` uses aiohttp with connection pooling, TCP optimization, and Server-Sent Events (SSE) for streaming. `sagemaker` invokes AWS SageMaker Runtime and is normally derived from `--sagemaker-endpoint-name` rather than set here. Explicit override rarely needed.
<br/>_Choices: [`http`, `sagemaker`]_

#### `--aws-region` `<str>`

AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4`.

#### `--aws-profile` `<str>`

Named AWS credentials profile. Unset uses botocore's default credential chain (environment variables, EC2/ECS instance role, `~/.aws/credentials` default profile).

#### `--auth-type` `<str>`

Request signing method for authentication. When set, the selected `request_signer` plugin signs every HTTP request. Replaces Bearer token auth (`--api-key` is ignored when `--auth-type` is set).
<br/>_Choices: [`sigv4`]_

#### `--aws-service` `<str>`

SigV4 signing name -- the credential scope the signature is bound to (e.g. `execute-api`, `sagemaker`, `bedrock`). This is the service's *signing name*, which is not always its API id: the `sagemaker-runtime` API signs as `sagemaker`, and `bedrock-runtime` signs as `bedrock`. Required when `--auth-type sigv4`, unless the selected transport declares which AWS API it speaks -- then the scope is resolved from botocore's own service model and this flag is only an override.

#### `--sagemaker-endpoint-name` `<str>`

Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.

#### `--sagemaker-target-model` `<str>`

SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.

#### `--sagemaker-inference-component-name` `<str>`

SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.

#### `--sagemaker-target-variant` `<str>`

SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.

#### `--use-legacy-max-tokens`

Use the legacy 'max_tokens' field instead of 'max_completion_tokens' in request payloads. The OpenAI API now prefers 'max_completion_tokens', but some older APIs or implementations may require 'max_tokens'.
<br/>_Flag (no value required)_

#### `--use-server-token-count`

Use server-reported token counts from API usage fields instead of client-side tokenization. When enabled, tokenizers are still loaded (needed for dataset generation) but tokenizer.encode() is not called for computing metrics. Token count fields will be None if the server does not provide usage information. For OpenAI-compatible streaming endpoints (chat/completions), stream_options.include_usage is automatically configured when this flag is enabled.
<br/>_Flag (no value required)_

#### `--per-chunk-usage`

Request per-chunk token usage on streaming responses by setting stream_options.continuous_usage_stats, so the server reports cumulative usage on every chunk instead of only the final one. This lets inter-token latency subtract the first content chunk's real token count (fixing TPS/user inflation when a server bundles multiple tokens into the first streamed chunk). Requires a server that supports continuous_usage_stats (e.g. vLLM, TRT-LLM); strict OpenAI rejects it. Requires --use-server-token-count.
<br/>_Flag (no value required)_

#### `--connection-reuse-strategy` `<str>`

Transport connection reuse strategy. 'pooled' (default): connections are pooled and reused across all requests. 'never': new connection for each request, closed after response. 'sticky-user-sessions': connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `pooled` | _default_ | Connections are pooled and reused across all requests |
| `never` |  | New connection for each request, closed after response |
| `sticky-user-sessions` |  | Connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing) |

#### `--download-video-content`

For video generation endpoints, download the video content after generation completes. When enabled, request latency includes the video download time. When disabled (default), only generation time is measured.
<br/>_Flag (no value required)_

#### `--request-content-type` `<str>`

Content type for request body serialization. By default, requests are sent as 'application/json'. Set to 'multipart/form-data' for servers that require form-encoded requests (e.g., vLLM video generation endpoints).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `application/json` |  | Standard JSON encoding. Default for all endpoints. |
| `multipart/form-data` |  | Multipart form encoding. Required by some video generation servers (e.g., vLLM). |

#### `--session-header` `<str>`

HTTP header name used to carry the per-session affinity identifier. When set, replaces the default `X-Correlation-ID` header with the provided name (e.g., `--session-header X-Session-ID`).

#### `--uuid-and-strip`

Enable AIPerf-managed image stripping for vLLM's multimodal processor cache. Dataset-authored image UUIDs, including UUID-only cache references, always pass through on the chat endpoint; this flag only strips repeated content after AIPerf observes it in the same session. Automatic stripping supports only single_turn datasets with session_id-grouped rows; multi_turn is rejected. The server cache must cover the working set, and requests in a session must reach a replica that retains earlier UUIDs.
<br/>_Flag (no value required)_

### Tokenizer

#### `--tokenizer` `<str>`

HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses. Accepts model names (e.g., `meta-llama/Llama-2-7b-hf`), filesystem paths to tokenizer files, or `builtin` for a zero-network-access tokenizer backed by tiktoken (o200k_base encoding). If not specified, defaults to the value of `--model-names`. If `--tokenizer` is not set and the model name looks like an obvious placeholder (e.g. `mock-model`, `test-model`, `fake-model`), AIPerf substitutes `builtin` automatically and emits a warning. Essential for accurate token-based metrics (input/output token counts, token throughput).

#### `--tokenizer-revision` `<str>`

Specific tokenizer version to load from HuggingFace Hub. Can be a branch name (e.g., `main`), tag name (e.g., `v1.0`), or full commit hash. Ensures reproducible tokenization across runs by pinning to a specific version. Defaults to `main` branch if not specified.
<br/>_Default: `main`_

#### `--tokenizer-trust-remote-code`

Allow execution of custom Python code from HuggingFace Hub tokenizer repositories. Required for tokenizers with custom implementations not in the standard `transformers` library. **Security Warning**: Only enable for trusted repositories, as this executes arbitrary code. Unnecessary for standard tokenizers.
<br/>_Flag (no value required)_

#### `--apply-chat-template`

Apply the HuggingFace tokenizer's chat template when counting input tokens. When enabled: synthetic ISL is compensated for chat-template wrapping (BOS, role headers, EOT, generation-prompt suffix) and the record processor reports ISL using `apply_chat_template(tokenize=True, add_generation_prompt=True)` for chat-shape payloads. When disabled (default), both paths use bare-text encoding, so reported ISL matches the prompt content the user asked for and ignores template overhead. Requires an HF tokenizer with a chat template configured; no-ops on tiktoken / un-templated models.
<br/>_Flag (no value required)_

### Input

#### `--extra-inputs` `<list>`

Additional input parameters to include in every API request payload. Specify as `key:value` pairs (e.g., `--extra-inputs temperature:0.7 top_p:0.9`) or as JSON string (e.g., `'{"temperature": 0.7}'`). These parameters are merged with request-specific inputs and sent directly to the endpoint API.

#### `-H`, `--header` `<list>`

Custom HTTP headers to include with every request. Specify as `Header:Value` pairs (e.g., `--header X-Custom-Header:value`) or as JSON string. Can be specified multiple times. Useful for custom authentication, tracking, or API-specific requirements. Combined with auto-generated headers (e.g., `Authorization` from `--api-key`).

#### `--input-file` `<str>`

Path to file or directory containing benchmark dataset, or a remote reference (`hf://<org>/<repo>[@<rev>][/<path>]`, `s3://<bucket>/<key>`, `https://...`) downloaded into a local cache before the run. Required when using `--custom-dataset-type`. Supported formats depend on dataset type: JSONL for `single_turn`/`multi_turn`, JSONL for `mooncake_trace`/`bailian_trace` (timestamped traces), Parquet for `baseten_trace`, directories for `random_pool`. File is parsed according to `--custom-dataset-type` specification.

#### `--public-dataset` `<str>`

Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`). AIPerf automatically downloads and parses these datasets. Mutually exclusive with `--custom-dataset-type`. Run `aiperf plugins public_dataset_loader` to list available datasets. Use `--hf-subset` to override the HuggingFace subset/config for HF-backed datasets.
<br/>_Choices: [`exgentic_v2`, `exgentic`, `sharegpt`, `aimo`, `mmstar`, `mmvu`, `vision_arena`, `llava_onevision`, `aimo_aime`, `aimo_numina_cot`, `aimo_numina_1_5`, `spec_bench`, `spec_al_gsm8k`, `spec_al_math500`, `spec_al_humaneval`, `spec_al_mbpp`, `spec_al_mtbench`, `instruct_coder`, `blazedit_5k`, `blazedit_10k`, `librispeech`, `voxpopuli`, `gigaspeech`, `ami`, `spgispeech`, `semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents`, `semianalysis_cc_traces_weka_with_subagents`, `semianalysis_cc_traces_weka_with_subagents_256k`, `semianalysis_cc_traces_weka_with_subagents_060226`, `semianalysis_cc_traces_weka_with_subagents_060226_256k`, `semianalysis_cc_traces_weka_with_subagents_060526`, `semianalysis_cc_traces_weka_with_subagents_060526_256k`, `semianalysis_cc_traces_weka_with_subagents_060826`, `semianalysis_cc_traces_weka_with_subagents_060826_256k`, `semianalysis_cc_traces_weka_061326`, `semianalysis_cc_traces_weka_061326_256k`, `semianalysis_cc_traces_weka_061526`, `semianalysis_cc_traces_weka_061526_256k`, `semianalysis_cc_traces_weka_062126`, `semianalysis_cc_traces_weka_062126_256k`, `weka_hf`, `mooncake_hf`, `speed_bench_qualitative`, `speed_bench_coding`, `speed_bench_humanities`, `speed_bench_math`, `speed_bench_multilingual`, `speed_bench_qa`, `speed_bench_rag`, `speed_bench_reasoning`, `speed_bench_roleplay`, `speed_bench_stem`, `speed_bench_summarization`, `speed_bench_writing`, `speed_bench_throughput_1k`, `speed_bench_throughput_1k_low_entropy`, `speed_bench_throughput_1k_mixed`, `speed_bench_throughput_1k_high_entropy`, `speed_bench_throughput_2k`, `speed_bench_throughput_2k_low_entropy`, `speed_bench_throughput_2k_mixed`, `speed_bench_throughput_2k_high_entropy`, `speed_bench_throughput_8k`, `speed_bench_throughput_8k_low_entropy`, `speed_bench_throughput_8k_mixed`, `speed_bench_throughput_8k_high_entropy`, `speed_bench_throughput_16k`, `speed_bench_throughput_16k_low_entropy`, `speed_bench_throughput_16k_mixed`, `speed_bench_throughput_16k_high_entropy`, `speed_bench_throughput_32k`, `speed_bench_throughput_32k_low_entropy`, `speed_bench_throughput_32k_mixed`, `speed_bench_throughput_32k_high_entropy`, `speed_bench_throughput_100k`, `speed_bench_throughput_100k_low_entropy`, `speed_bench_throughput_100k_mixed`, `speed_bench_throughput_100k_high_entropy`, `h_cua_perf`]_

#### `--hf-subset` `<str>`

HuggingFace dataset subset/config name to override the plugin default (e.g. `sharegpt4o`). Only applies when using `--public-dataset` with a HuggingFace-backed loader. Takes priority over the subset defined in the plugin registry.

#### `--hf-mooncake-dataset` `<str>`

HuggingFace repository for the Mooncake trajectory loader. Auto-selects --public-dataset mooncake_hf. Cannot be combined with another public dataset or a custom dataset. With --config, set the repository in YAML.

#### `--hf-mooncake-split` `<str>`

HuggingFace split for mooncake_hf (e.g. train or test). Defaults to test. Only supported by --public-dataset mooncake_hf.

#### `--mooncake-trace-to-hf-mapping` `<list>`

Map a Mooncake trace field to a dotted HuggingFace column path: MOONCAKE_FIELD=HF_COLUMN. Repeat for messages, session_id, tools, output_length, extra, or extra.PARAMETER. Only supported by mooncake_hf. Unmapped fields use canonical column names.

#### `--hf-weka-dataset` `<str>`

HuggingFace dataset repo for the generic Weka loader (e.g. `semianalysisai/cc-traces-weka-061526`). Passing this auto-selects `--public-dataset weka_hf`, so the repo flag works on its own; setting it alongside any other `--public-dataset` or `--custom-dataset-type` is an error. Pinned Weka public dataset aliases keep their registry-defined repo names.

#### `--weka-nested-timestamp-basis` `<str>`

Interpretation of timestamps inside Weka subagent entries. 'absolute' treats them as root-trace timestamps, 'relative' adds the subagent marker timestamp, and 'auto' selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known.
<br/>_Default: `auto`_

#### `--dataset-filter` `<list>`

Dataset-specific filter in key=value form. Repeat for multiple filters. Only supported by public datasets that declare filter support.

#### `--custom-dataset-type` `<str>`

Format specification for custom dataset provided via `--input-file`. Determines parsing logic and expected file structure. Options: `single_turn` (JSONL with single exchanges), `multi_turn` (JSONL with conversation history), `tracelab` (TraceLab agentic-coding corpus, JSONL or gzipped JSONL), `mooncake_trace`/`bailian_trace`/`baseten_trace` (timestamped trace files), `random_pool` (directory of reusable prompts; when using `random_pool`, `--conversation-num` defaults to 100 if not specified; batch sizes > 1 sample each modality independently from a flat pool and do not preserve per-entry associations - use `single_turn` if paired modalities must stay together). Requires `--input-file`. Mutually exclusive with `--public-dataset`.
<br/>_Choices: [`burst_gpt_trace`, `bailian_trace`, `baseten_trace`, `mooncake_trace`, `h_cua_perf`, `raw_payload`, `inputs_json`, `dag_jsonl`, `sagemaker_data_capture`, `multi_turn`, `random_pool`, `single_turn`, `speed_bench_qualitative`, `speed_bench_throughput_1k`, `speed_bench_throughput_2k`, `speed_bench_throughput_8k`, `speed_bench_throughput_16k`, `speed_bench_throughput_32k`, `speed_bench_throughput_100k`, `tracelab`, `weka_trace`]_

#### `--ignore-trace-delays`

Strip per-turn timestamps and inter-turn delays from trace datasets at load time. With this flag, Turn.timestamp and Turn.delay are emitted as None so concurrency / request-rate timing modes dispatch turns back-to-back instead of reproducing the recorded user think-time gaps. No effect under `--fixed-schedule` (timestamps drive that mode before they could be ignored -- combine with `--no-fixed-schedule` if you want both behaviors).
<br/>_Flag (no value required)_

#### `--use-think-time-only`

For weka_trace inputs, emit Turn.delay using only the recorded per-request `think_time` (client-side delay before each request) instead of the full `t_curr - t_prev` inter-request delta. Compresses replay wall time against zero-latency mocks because the recorded `api_time` portion of each gap is dropped. Mirrors kv-cache-tester's default `--timing-strategy think-only`. Falls back to the full delta for turns whose recorded `think_time` is null. Mutually exclusive with `--ignore-trace-delays`. No effect on non-weka trace loaders. Under fixed-schedule replay the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace it therefore suppresses fixed-schedule auto-promotion, and passing an explicit --fixed-schedule alongside it wins and the flag is ignored.
<br/>_Flag (no value required)_

#### `--max-context-length` `<int>`

Maximum peak prompt+output context length (tokens) per Weka root trace. Weka loaders (--custom-dataset-type weka_trace or a weka --public-dataset) drop whole traces whose *recorded* peak exceeds this ceiling at load time (filter-then-cap before --num-dataset-entries). Not a DatasetManager tokenize filter; rejected for non-Weka formats.
<br/>_Constraints: ≥ 1_

#### `--dataset-sampling-strategy` `<str>`

Strategy for selecting entries from dataset during benchmarking. `sequential`: Iterate through dataset in order, wrapping to start after end. `random`: Randomly sample with replacement (entries may repeat before all are used). `shuffle`: Shuffle dataset and iterate without replacement, re-shuffling after exhaustion. Default behavior depends on dataset type (e.g., `sequential` for traces, `shuffle` for synthetic).
<br/>_Choices: [`random`, `sequential`, `shuffle`]_

#### `--allow-dataset-wrap`, `--no-allow-dataset-wrap`

Allow weka/agentic replay to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool. Defaults to False: over-subscription fails unless wrapping is explicitly enabled or an active --cache-bust target already keeps repeated-trace traffic distinct.

#### `--random-seed` `<int>`

Random seed for deterministic data generation. When set, makes synthetic prompts, sampling, delays, and other random operations reproducible across runs. Essential for A/B testing and debugging. Uses system entropy if not specified. Initialized globally at config creation.
<br/>_Constraints: ≥ 0_

#### `--trace-session-sample-ratio` `<float>`

Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set. Only supported by the baseten_trace loader.
<br/>_Constraints: > 0.0, ≤ 1.0_

#### `-f`, `--config` `<str>`

Path to a YAML configuration file. CLI flags override values from the config file. A flag that cannot be applied on top of a config file is rejected by name rather than ignored, so a run never silently differs from what was asked for.

### Fixed Schedule

#### `--fixed-schedule`

Run requests according to timestamps specified in the input dataset. When enabled, AIPerf replays the exact timing pattern from the dataset. This mode is automatically enabled for trace datasets.
<br/>_Flag (no value required)_

#### `--no-fixed-schedule`

Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps. By default a trace input (e.g. mooncake_trace) with timestamps in the first record auto-promotes the profiling phase to fixed_schedule; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. --ignore-trace-delays and --use-think-time-only also suppress promotion, because both say the recorded timeline should not be replayed. Pass --no-fixed-schedule to keep the user-selected timing mode (e.g. concurrency, request_rate) and ignore the trace timestamps.

#### `--fixed-schedule-auto-offset`

Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0. When enabled, benchmark starts immediately with the timing pattern preserved. When disabled, timestamps are used as absolute offsets from benchmark start. Mutually exclusive with `--fixed-schedule-start-offset`.
<br/>_Flag (no value required)_

#### `--fixed-schedule-start-offset` `<int>`

Start offset in milliseconds for fixed schedule replay. Skips all requests before this timestamp, allowing benchmark to start from a specific point in the trace. Requests at exactly the start offset are included. Useful for analyzing specific time windows. Mutually exclusive with `--fixed-schedule-auto-offset`. Must be ≤ `--fixed-schedule-end-offset` if both specified.
<br/>_Constraints: ≥ 0_

#### `--fixed-schedule-end-offset` `<int>`

End offset in milliseconds for fixed schedule replay. Stops issuing requests after this timestamp, allowing benchmark of specific trace subsets. Requests at exactly the end offset are included. Defaults to last timestamp in dataset. Must be ≥ `--fixed-schedule-start-offset` if both specified.
<br/>_Constraints: ≥ 0_

### Goodput

#### `--goodput` `<str>`

Specify service level objectives (SLOs) for goodput as space-separated 'KEY:VALUE' pairs, where KEY is a metric tag and VALUE is a number in the metric's display unit (falls back to its base unit if no display unit is defined). Examples: 'request_latency:250' (ms), 'inter_token_latency:10' (ms), `output_token_throughput_per_user:600` (tokens/s). Only metrics applicable to the current endpoint/config are considered. For more context on the definition of goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 and the blog: https://hao-ai-lab.github.io/blogs/distserve.

### Conversation Input

#### `--conversation-num`, `--num-conversations`, `--num-sessions` `<str>`

The total number of unique conversations to generate. Each conversation represents a single request session between client and server. Supported on synthetic mode and the custom random_pool dataset. The number of conversations will be used to determine the number of entries in both the custom random_pool and synthetic datasets and will be reused until benchmarking is complete. Pass a comma-separated list (e.g. `--num-conversations 50,100,200`) to sweep over session-bounded run lengths; the converter promotes the list to a sweep on phases.profiling.sessions before AIPerfConfig validation. The synthetic dataset pool is sized to max(list) so every variation has its full unique-session set.

#### `--num-dataset-entries`, `--num-prompts` `<int>`

Total number of unique entries to generate for the dataset. Each entry represents one user message that can be used as a turn in conversations. Entries are reused across conversations and turns according to `--dataset-sampling-strategy`. Higher values provide more diversity.
<br/>_Constraints: ≥ 1_
<br/>_Default: `100`_

#### `--conversation-turn-mean`, `--session-turns-mean` `<int>`

Mean number of request-response turns per conversation. Each turn consists of a user message and model response. Turn counts follow normal distribution around this mean (±`--conversation-turn-stddev`). Set to 1 for single-turn interactions. Multi-turn conversations enable testing of context retention and conversation history handling. Pass a comma-separated list (e.g. `--conversation-turn-mean 1,3,8`) to sweep over multiple turn-mean values; the converter promotes the list to a sweep on datasets.main.turns.mean before AIPerfConfig validation.
<br/>_Default: `1`_

#### `--conversation-turn-stddev`, `--session-turns-stddev` `<int>`

Standard deviation for number of turns per conversation. Creates variability in conversation lengths, simulating diverse interaction patterns (quick questions vs. extended dialogues). Turn counts follow normal distribution. Set to 0 for uniform conversation lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--conversation-turn-delay-mean`, `--session-turn-delay-mean` `<float>`

Mean parameter in milliseconds for the normal distribution of delays between consecutive turns. Simulates user think time between receiving a response and sending the next message. Negative draws are resampled. Only applies to multi-turn conversations (`--conversation-turn-mean` > 1). Set both this value and `--conversation-turn-delay-stddev` to 0 for back-to-back turns. With positive stddev, a mean of 0 still produces positive delays.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-stddev`, `--session-turn-delay-stddev` `<float>`

Standard deviation for turn delays in milliseconds. Creates variability in user think time between conversation turns. Delays follow normal distribution. Set to 0 for deterministic delays. Models realistic human interaction patterns with variable response times.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-ratio`, `--session-delay-ratio` `<float>`

Multiplier for scaling all turn delays within conversations. Applied after mean/stddev calculation: `actual_delay = calculated_delay × ratio`. Use to proportionally adjust timing without changing distribution shape. Values &lt; 1 speed up conversations, > 1 slow them down. Set to 0 to eliminate delays entirely.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1.0`_

#### `--inter-turn-delay-cap-seconds` `<float>`

Clamp per-turn replay delays to at most this many seconds; ``None`` disables the cap. Honored by the DAG JSONL loader and the baseten_trace loader's closed-loop think-times; the clamp count is reported at end of load. Maps to FileDataset ``inter_turn_delay_cap_seconds``.
<br/>_Constraints: ≥ 0.0_

#### `--end-conversation-on-truncation`, `--no-end-conversation-on-truncation`

End a multi-turn conversation after any turn the server truncated at the output-token cap (`finish_reason=length`, Anthropic `stop_reason=max_tokens`, or an incomplete Responses API reply) and skip its remaining turns. The truncated turn is still measured. Follow-up prompts assume a complete prior answer, so sending them after a cut-off reply measures off-distribution generations. Default: on for SPEED-Bench qualitative datasets (public `speed_bench_qualitative` and `speed_bench_<category>`, custom `speed_bench_qualitative`) and `spec_al_mtbench`, off otherwise. Counts of ended conversations and skipped turns (per conversation session) are logged and written to `profile_export_aiperf.json`. Conflicts with `--extra-inputs ignore_eos:true`, which truncates every turn. Rejected at startup for DAG datasets and agentic replay. Maps to the dataset's ``end_conversation_on_truncation``.

#### `--max-idle-gap-cap-seconds` `<float>`

Collapse idle gaps between consecutive requests (across all sessions) to at most this many seconds, so a sparse or session-sampled trace does not replay dead air; ``None`` disables the cap. The cap is in replay wall-clock seconds, applied after --replay-speedup compression, so it bounds actual benchmark idle time regardless of speedup. Only supported by the baseten_trace loader. Maps to FileDataset ``max_idle_gap_cap_seconds``.
<br/>_Constraints: > 0.0_

#### `--replay-speedup` `<float>`

Trace replay wall-clock compression (10 = 10x faster than recorded): divides normalized timestamps and inter-turn delays; ``None`` = real time. Unlike synthesis speedup_ratio, hash_ids stay untouched (KV-cache fidelity). Only supported by the baseten_trace loader. Maps to FileDataset ``replay_speedup``.
<br/>_Constraints: > 0.0_

#### `--open-loop-replay`, `--no-open-loop-replay`

Open-loop replay (the default): each session starts at its absolute, speedup-scaled recorded timestamp; continuation turns fire at max(recorded timestamp, prior-turn completion). Pass `--no-open-loop-replay` for closed-loop back-pressure: continuation turns fire a think-time (recorded start-to-start gap minus recorded e2e duration) after the prior turn completes, keeping sessions causally ordered when replayed service times differ from recorded (e.g. A/A comparisons). Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_replay``.
<br/>_Default: `True`_

#### `--open-loop-strict`

In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics. Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_strict``.
<br/>_Flag (no value required)_

#### `--omit-kv-hints`

Drop recorded KV-cache hints (``hash_ids``, ``block_size``) from replayed request bodies, for strict frontends that reject unknown parameters. Only honored by the baseten_trace loader. Maps to FileDataset ``omit_kv_hints``.
<br/>_Flag (no value required)_

#### `--force-min-tokens`, `--no-force-min-tokens`

Pin ``min_tokens`` to the recorded output length so replayed generations match recorded lengths; pass `--no-force-min-tokens` to let EOS end generations naturally (some servers reject ``min_tokens``). Only honored by the baseten_trace loader. Maps to FileDataset ``force_min_tokens``.
<br/>_Default: `True`_

### Prompt

#### `-b`, `--prompt-batch-size`, `--batch-size-text`, `--batch-size` `<int>`

Number of text inputs to include in each request for batch processing endpoints. Supported by `embeddings` and `rankings` endpoint types where models can process multiple inputs simultaneously for efficiency. Set to 1 for single-input requests. Not applicable to `chat` or `completions` endpoints.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--prompt-corpus` `<str>`

Source corpus for synthetic prompt text generation. 'sonnet' uses Shakespeare sonnets. 'coding' uses realistic coding content (code, bash output, JSON, error tracebacks, git diffs). Honored only for synthesized content (synthetic datasets and count/hash-id trace loaders); verbatim formats ignore it. When unset, the active dataset loader's default applies (most loaders default to 'sonnet'; agentic-coding loaders such as weka_trace default to 'coding').

**Choices:**

| | | |
|-------|:-------:|-------------|
| `sonnet` |  | Shakespeare sonnets (default). Classic prose for filler text. |
| `coding` |  | Realistic coding content: code, bash output, JSON, error tracebacks, git diffs. |
| `random` |  | Random tokens drawn from the full tokenizer vocabulary minus special tokens. Matches vLLM bench's RandomDataset token-generation strategy. |

### Cache Bust

#### `--cache-bust` `<str>`

Where (and how) to inject a cache-bust marker. Two families: (1) RID targets (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix) — inject a per-trajectory unique SHA-256 digest marker that is identical across warmup and profiling, so warmup KV-cache work transfers to profiling while preventing cross-trajectory cache sharing. Prefix variants prepend at token 0; suffix variants append after existing content. (2) Warmup-isolation targets (warmup_isolation_system, warmup_isolation_first_turn) — inject a constant '[warmup]' marker only during the WARMUP phase; profiling sees no marker (fully cold start or system-pre-warmed). Incompatible with agentic_replay timing mode. 'none' disables the feature (default). See [cache-bust.md](reference/cache-bust.md) for detailed semantics, trade-offs, and examples.
<br/>_Choices: [`none`, `system_prefix`, `system_suffix`, `first_turn_prefix`, `first_turn_suffix`, `warmup_isolation_system`, `warmup_isolation_first_turn`]_
<br/>_Default: `none`_

#### `--cache-bust-media-uuids`

Append the trajectory's RID digest to every media `uuid`, so a replay cannot hit vLLM's multimodal cache entries from an earlier play. Requires a RID --cache-bust target and --endpoint-type chat. See [cache-bust.md](reference/cache-bust.md).
<br/>_Flag (no value required)_

### Prefix Prompt

#### `--system-prompt` `<str>`

Verbatim system prompt text, identical across every conversation. Sent as a system-role message ahead of all turns. Works with both synthetic and file/public datasets; when the dataset already carries its own system message, this text is prepended to it. Tokens are additive: `--isl` continues to size the generated user prompt only. Mutually exclusive with `--system-prompt-file`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--system-prompt-file` `<str>`

Path to a UTF-8 text file holding the verbatim system prompt. Preferred over `--system-prompt` for real production prompts, which are long enough that shell quoting mangles them. Read once at startup, so a missing or unreadable file fails immediately rather than mid-run. Mutually exclusive with `--system-prompt`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--prompt-prefix-pool-size`, `--prefix-prompt-pool-size`, `--num-prefix-prompts` `<int>`

Number of distinct prefix prompts to generate for K-V cache testing. Each prefix is prepended to user prompts, simulating cached context scenarios. Prefixes randomly selected from pool per request. Set to 0 to disable prefix prompts. Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--prompt-prefix-length`, `--prefix-prompt-length` `<int>`

The number of tokens in each prefix prompt. This is only used if `--num-prefix-prompts` is greater than zero. Note that due to the prefix and user prompts being concatenated, the number of tokens in the final prompt may be off by one.Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--shared-system-prompt-length` `<int>`

Length of shared system prompt in tokens. This prompt is identical across all sessions and appears as a system message. Mutually exclusive with `--prefix-prompt-length`/`--prefix-prompt-pool-size`.
<br/>_Constraints: ≥ 1_

#### `--user-context-prompt-length` `<int>`

Length of per-session user context prompt in tokens. Each dataset entry gets a unique user context prompt. Requires --num-dataset-entries to be specified. Mutually exclusive with --prefix-prompt-length/--prefix-prompt-pool-size.
<br/>_Constraints: ≥ 1_

### Input Sequence Length (ISL)

#### `--prompt-input-tokens-mean`, `--synthetic-input-tokens-mean`, `--isl` `<int>`

Mean number of tokens for synthetically generated input prompts. AIPerf generates prompts with lengths following a normal distribution around this mean (±`--prompt-input-tokens-stddev`). Applies only to synthetic datasets, not custom or public datasets. Pass a comma-separated list (e.g. `--isl 128,512,2048`) to sweep over multiple input lengths; the converter promotes the list to a sweep on datasets.main.prompts.isl.mean before AIPerfConfig validation.
<br/>_Default: `550`_

#### `--prompt-input-tokens-stddev`, `--synthetic-input-tokens-stddev`, `--isl-stddev` `<float>`

Standard deviation for synthetic input prompt token lengths. Creates variability in prompt sizes when > 0, simulating realistic workloads with mixed request sizes. Lengths follow normal distribution. Set to 0 for uniform prompt lengths. Applies only to synthetic data generation. Pass a comma-separated list (e.g. `--isl-stddev 10,50,200`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode `--isl` sweep to model realistic small/medium/large traffic shapes.
<br/>_Default: `0.0`_

#### `--prompt-input-tokens-block-size`, `--synthetic-input-tokens-block-size`, `--isl-block-size` `<int>`

Token block size for hash-based prompt synthesis when dataset entries carry `hash_ids`: each `hash_id` maps to a cached block of `block_size` tokens, enabling simulation of KV-cache sharing patterns from production workloads. The total prompt length equals `(num_hash_ids - 1) * block_size + final_block_size`. With `--input-file` this overrides the trace loader's `default_block_size` plugin metadata (16 for `bailian_trace`, 512 for `mooncake_trace`) for loaders that reconstruct prompts from `hash_ids`; it has no effect on `baseten_trace`, which replays literal recorded prompts. Set it when a trace was recorded at a block size different from its loader default (e.g. a Mooncake-format trace recorded at 16).
<br/>_Constraints: ≥ 1_

#### `--seq-dist`, `--sequence-distribution` `<str>`

Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation. Format: `ISL,OSL:prob;ISL,OSL:prob` (semicolons separate pairs, probabilities are percentages 0-100 that must sum to 100). Supports optional stddev: `ISL|stddev,OSL|stddev:prob`. Examples: `128,64:25;512,128:50;1024,256:25` or with variance: `256|10,128|5:40;512|20,256|10:60`. Also supports bracket `[(256,128):40,(512,256):60]` and JSON formats.

#### `--random-range-ratio` `<str>`

Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means. The window is computed from `--random-corpus-style` (defaults to `vllm`): vllm style → `[floor(mean*(1-r)), ceil(mean*(1+r))]` (symmetric); sglang style → `[max(1, int(mean*r)), mean]` (lower-bounded). Accepts a single float applied to both ISL and OSL. The JSON object form `{"input": 0.3, "output": 0.5}` for independent values is accepted only under vllm style; sglang style applies one ratio to both and requires a plain float. Requires both `--isl` and `--osl` to be set explicitly — there is no default mean for either. Mutually exclusive with `--seq-dist`. Under vllm style with a tokenizer configured, the ISL mean is automatically reduced by `tokenizer.num_special_tokens_to_add(pair=False)` so `--isl` represents total server-side input tokens, matching `vllm bench serve` semantics; sglang style applies no such adjustment.

#### `--random-corpus-style` `<str>`

Benchmark style for RANDOM corpus generation. Controls range ratio formula, token pool composition, and other per-tool behaviors. `vllm` (default) mirrors `vllm bench serve`: symmetric range window, non-special token pool (special tokens excluded). `sglang` mirrors `sglang.benchmark.serving` run with `--dataset-name random-ids`: lower-bounded range window, full `range(vocab_size)` token pool (no exclusion). Applies in two independent places: token-pool selection whenever `--prompt-corpus random` is set (including with no `--random-range-ratio`, where the pool is the only thing the style selects), and the range-window formula, special-token accounting and RNG algorithm whenever `--random-range-ratio` is set — the latter regardless of corpus.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `vllm` | _default_ | vllm bench serve semantics: symmetric window ``[floor(mean*(1-r)), ceil(mean*(1+r))]``. r=0 is fixed at mean; larger r widens the window on both sides. r must be in [0, 1). Special tokens excluded from the sampling pool. BOS subtracted from ISL mean. |
| `sglang` |  | sglang ``benchmark.serving`` semantics under ``--dataset-name random-ids``: lower-bounded window ``[max(1, int(mean*r)), mean]``. r=0 allows full variability [1, mean]; r=1 fixes length at mean. Full vocab_size range used for token sampling (no special-token exclusion). No BOS adjustment. The default ``--dataset-name random`` is a different algorithm upstream (repeat/truncate ShareGPT token ids) and is not what this style mirrors. |

### Output Sequence Length (OSL)

#### `--prompt-output-tokens-mean`, `--output-tokens-mean`, `--osl` `<str>`

Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets. If specified, included in request payload to limit generation length. When not set, model determines output length. Pass a comma-separated list (e.g. `--osl 128,256,512`) to sweep over multiple output lengths; the converter promotes the list to a sweep on datasets.main.prompts.osl.mean before AIPerfConfig validation.

#### `--prompt-output-tokens-stddev`, `--output-tokens-stddev`, `--osl-stddev` `<int>`

Standard deviation for output token length requests. Creates variability in `max_completion_tokens` field across requests, simulating mixed response length requirements. Lengths follow normal distribution. Only applies when `--prompt-output-tokens-mean` is set. Pass a comma-separated list (e.g. `--osl-stddev 5,25,100`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.osl.stddev. Pair with a zip-mode `--osl` sweep to model realistic output-length variance across traffic tiers.
<br/>_Default: `0`_

### Audio Input

#### `--audio-batch-size`, `--batch-size-audio` `<int>`

The number of audio inputs to include in each request. Supported with the `chat` endpoint type for multimodal models.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--audio-length-mean` `<float>`

Mean duration in seconds for synthetically generated audio files. Audio lengths follow a normal distribution around this mean (±`--audio-length-stddev`). Used when `--audio-batch-size` > 0 for multimodal benchmarking. Generated audio is random noise with specified sample rate, bit depth, and format.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-length-stddev` `<float>`

Standard deviation for synthetic audio duration in seconds. Creates variability in audio lengths when > 0, simulating mixed-duration audio inputs. Durations follow normal distribution. Set to 0 for uniform audio lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-format` `<str>`

File format for generated audio files. Supports `wav` (uncompressed PCM, larger files) and `mp3` (compressed, smaller files). Format choice affects file size in multimodal requests but not audio characteristics (sample rate, bit depth, duration).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `wav` | _default_ | WAV format. Uncompressed audio, larger file sizes, best quality. |
| `mp3` |  | MP3 format. Compressed audio, smaller file sizes, good quality. |

#### `--audio-depths` `<list>`

List of audio bit depths in bits to randomly select from when generating audio files. Each audio file is assigned a random depth from this list. Common values: `8` (low quality), `16` (CD quality), `24` (professional), `32` (high-end). Specify multiple values (e.g., `--audio-depths 16 24`) for mixed-quality testing.
<br/>_Constraints: min: 1_
<br/>_Default: `[16]`_

#### `--audio-sample-rates` `<list>`

A list of audio sample rates to randomly select from in kHz. Common sample rates are 16, 44.1, 48, 96, etc.
<br/>_Constraints: min: 1_
<br/>_Default: `[16.0]`_

#### `--audio-num-channels` `<int>`

Number of audio channels for synthetic audio generation. `1` = mono (single channel), `2` = stereo (left/right channels). Stereo doubles file size but simulates realistic audio for models supporting spatial audio processing. Most speech models use mono.
<br/>_Constraints: ≥ 1, ≤ 2_
<br/>_Default: `1`_

### Image Input

#### `--image-width-mean` `<float>`

Mean width in pixels for synthetically generated images. Image widths follow a normal distribution around this mean (±`--image-width-stddev`). Combined with `--image-height-mean` to determine image dimensions and file sizes for multimodal benchmarking.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-width-stddev` `<float>`

Standard deviation for synthetic image widths in pixels. Creates variability in horizontal resolution when > 0, simulating mixed-resolution image inputs. Widths follow normal distribution. Set to 0 for uniform image widths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-mean` `<float>`

Mean height in pixels for synthetically generated images. Image heights follow a normal distribution around this mean (±`--image-height-stddev`). Used when `--image-batch-size` > 0 for multimodal vision benchmarking. Generated images are resized from source images in `assets/source_images` directory.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-stddev` `<float>`

Standard deviation for synthetic image heights in pixels. Creates variability in vertical resolution when > 0, simulating mixed-resolution image inputs. Heights follow normal distribution. Set to 0 for uniform image heights.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-batch-size`, `--batch-size-image` `<int>`

Number of images to include in each multimodal request. Supported with `chat` endpoint type for vision-language models. Each image is generated by randomly sampling and resizing source images from `assets/source_images` directory to specified dimensions. Set to 0 to disable image inputs. Higher batch sizes test multi-image understanding and increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--image-format` `<str>`

Image file format for generated images. Choose `png` for lossless compression (larger files, best quality), `jpeg` for lossy compression (smaller files, good quality), or `random` to randomly select between PNG and JPEG for each image. Format affects file size in multimodal requests and encoding overhead.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `png` | _default_ | PNG format. Lossless compression, larger file sizes, best quality. |
| `jpeg` |  | JPEG format. Lossy compression, smaller file sizes, good for photos. |
| `random` |  | Randomly select PNG or JPEG for each image. |

#### `--image-source` `<str>`

Source image generation mode (default `noise`). `noise` generates random noise images on the fly at the requested dimensions — no files on disk required, and the pool is effectively unbounded so servers cannot dedupe on identical inputs. `assets` indexes images from the built-in `assets/source_images` directory (ships with a small set of 4 images) and lazily loads them at the requested dimensions. A path to a directory indexes images from the given directory (e.g. `--image-source ./source_images`). Note: random-noise images are roughly incompressible, so payload bytes are larger than equivalent natural images.
<br/>_Default: `noise`_

#### `--image-source-sampling` `<str>`

How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`. `random-with-replacement` draws each source image independently; repeats may occur immediately. `shuffle-cycle` draws every source image once per shuffled cycle, reshuffling after exhaustion. `sequential-cycle` walks source images in sorted load order and wraps after exhaustion. For `noise`, only `random-with-replacement` is valid because there is no finite source pool.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `random-with-replacement` | _default_ | Draw each source image independently; repeats may occur immediately. |
| `shuffle-cycle` |  | Draw every source image once per shuffled cycle; reshuffle after exhaustion. |
| `sequential-cycle` |  | Walk source images in sorted load order; wrap after exhaustion. |

### Video Input

#### `--video-batch-size`, `--batch-size-video` `<int>`

Number of video files to include in each multimodal request. Supported with `chat` endpoint type for video understanding models. Each video is generated synthetically with specified duration, FPS, resolution, and codec. Set to 0 to disable video inputs. Higher batch sizes test multi-video understanding and significantly increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--video-duration` `<float>`

Duration in seconds for each synthetically generated video clip. Combined with `--video-fps`, determines total frame count (frames = duration × FPS). Longer durations increase file size and processing time. Typical values: 1-10 seconds for testing. Requires FFmpeg for video generation.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `5.0`_

#### `--video-fps` `<int>`

Frames per second for generated video. Higher FPS creates smoother video but increases frame count and file size. Common values: `4` (minimal motion, recommended for Cosmos models), `24` (cinematic), `30` (standard video), `60` (high frame rate). Total frames = `--video-duration` × FPS.
<br/>_Constraints: ≥ 1_
<br/>_Default: `4`_

#### `--video-width` `<int>`

Video frame width in pixels. Must be specified together with `--video-height` (both or neither). Determines video resolution and file size. Common resolutions: `640×480` (SD), `1280×720` (HD), `1920×1080` (Full HD). If not specified, uses codec/format defaults.
<br/>_Constraints: ≥ 1_

#### `--video-height` `<int>`

Video frame height in pixels. Must be specified together with `--video-width` (both or neither). Combined with width determines aspect ratio and total pixel count per frame. Higher resolution increases processing demands and file size.
<br/>_Constraints: ≥ 1_

#### `--video-synth-type` `<str>`

Algorithm for generating synthetic video content. Different types produce different visual patterns for testing. Options: `moving_shapes` (animated geometric shapes), `grid_clock` (grid with rotating clock hands), `noise` (random pixel frames). Content doesn't affect semantic meaning but may impact encoding efficiency and file size.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `moving_shapes` | _default_ | Generate videos with animated geometric shapes moving across the frame |
| `grid_clock` |  | Generate videos with a grid pattern and frame number overlay for frame-accurate verification |
| `noise` |  | Generate videos with random noise frames |

#### `--video-format` `<str>`

Container format for generated video files. Supports `webm` (VP9, recommended, BSD-licensed) and `mp4` (widely compatible container, VP9 by default). Format choice affects compatibility, file size, and encoding options. `mp4` is the more portable container, but note that the default VP9 video and Opus audio are less widely supported by players than H.264/AAC would be.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `mp4` |  | MP4 container. Widely compatible, good for H.264/H.265 codecs. |
| `webm` | _default_ | WebM container. Open format, optimized for web, good for VP9 codec. |

#### `--video-codec` `<str>`

The video codec to use for encoding. Common options: libvpx-vp9 (CPU, BSD-licensed, default), libvpx (CPU, BSD-licensed, VP8). Any codec the local FFmpeg supports can be used, but the AIPerf container ships a minimal FFmpeg build limited to VP8/VP9 video with Vorbis/Opus audio; codecs such as libx264 or h264_nvenc require an FFmpeg build that includes them.
<br/>_Default: `libvpx-vp9`_

#### `--video-audio-sample-rate` `<float>`

Audio sample rate in Hz or kHz for the embedded audio track. Common values: 8/8000 (telephony), 16/16000 (speech), 44.1/44100 (CD quality), 48/48000 (professional). Higher sample rates increase audio fidelity and file size.
<br/>_Constraints: ≥ 8, ≤ 96000_
<br/>_Default: `44100`_

#### `--video-audio-num-channels` `<int>`

Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo. When set to 1 or 2, a Gaussian noise audio track matching the video duration is muxed into each video via FFmpeg.
<br/>_Constraints: ≥ 0, ≤ 2_
<br/>_Default: `0`_

#### `--video-audio-codec` `<str>`

Audio codec for the embedded audio track. If not specified, auto-selects based on video format: libopus for MP4, libvorbis for WebM. Options: libvorbis, libopus, aac. The AIPerf container ships only libvorbis and libopus; aac requires an FFmpeg build that includes an AAC encoder. libopus always encodes at 48 kHz, so any --video-audio-sample-rate is resampled during muxing.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `aac` |  | AAC codec. Not built into the AIPerf container's FFmpeg; selecting it requires an FFmpeg build that includes an AAC encoder. |
| `libvorbis` |  | Vorbis codec. Default for WebM containers. |
| `libopus` |  | Opus codec. Default for MP4 containers. Always encodes at 48 kHz regardless of the requested sample rate. |

#### `--video-audio-depth` `<str>`

Audio bit depth for the embedded audio track. Supported values: 8, 16, 24, or 32 bits. Higher bit depths provide greater dynamic range but increase file size.
<br/>_Default: `16`_

### Rankings

#### `--rankings-passages-mean` `<int>`

Mean number of passages to include per ranking request. For `rankings` endpoint type, each request contains a query and multiple passages to rank. Passages follow normal distribution around this mean (±`--rankings-passages-stddev`). Higher values test ranking at scale but increase request payload size and processing time.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--rankings-passages-stddev` `<int>`

Standard deviation for number of passages per ranking request. Creates variability in ranking workload complexity. Passage counts follow normal distribution. Set to 0 for uniform passage counts across all requests.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-passages-prompt-token-mean` `<int>`

Mean token length for each passage in ranking requests. Passages are synthetically generated text with lengths following normal distribution around this mean (±`--rankings-passages-prompt-token-stddev`). Longer passages increase input processing demands and request size.
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-passages-prompt-token-stddev` `<int>`

Standard deviation for passage token lengths in ranking requests. Creates variability in passage sizes, simulating realistic heterogeneous document collections. Token lengths follow normal distribution. Set to 0 for uniform passage lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-query-prompt-token-mean` `<int>`

Mean token length for query text in ranking requests. Each ranking request contains one query and multiple passages. Queries are synthetically generated with lengths following normal distribution around this mean (±`--rankings-query-prompt-token-stddev`).
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-query-prompt-token-stddev` `<int>`

Standard deviation for query token lengths in ranking requests. Creates variability in query complexity, simulating realistic user search patterns. Token lengths follow normal distribution. Set to 0 for uniform query lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

### Synthesis

#### `--synthesis-speedup-ratio` `<float>`

Multiplier for timestamp scaling in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-len-multiplier` `<float>`

Multiplier for core prefix branch lengths in radix tree.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-root-multiplier` `<int>`

Number of independent radix trees to distribute traces across.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--synthesis-prompt-len-multiplier` `<float>`

Multiplier for leaf path (unique prompt) lengths.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-output-len-multiplier` `<float>`

Multiplier for output lengths in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-max-isl` `<int>`

Maximum input sequence length for filtering. Traces with input_length > max_isl are skipped.
<br/>_Constraints: ≥ 1_

#### `--synthesis-max-osl` `<int>`

Maximum output sequence length cap for top-level (parent) turns. Turns with output_length > max_osl are capped to max_osl. Subagent child turns are intentionally uncapped so their decode load stays faithful; flat-chain sidecars still honor the cap.
<br/>_Constraints: ≥ 1_

### Load Generator

#### `--benchmark-duration` `<str>`

Maximum benchmark runtime in seconds. When set, AIPerf stops issuing new requests after this duration, Responses received within `--benchmark-grace-period` after duration ends are included in metrics. Pass a comma-separated list (e.g. `--benchmark-duration 30,60,120`) to sweep over multiple durations; the converter promotes the list to a sweep on phases.profiling.duration before AIPerfConfig validation.

#### `--benchmark-grace-period` `<float>`

The grace period in seconds to wait for responses after benchmark duration ends. Only applies when --benchmark-duration is set. Responses received within this period are included in metrics. Use 'inf' to wait indefinitely for all responses.
<br/>_Constraints: ≥ 0_
<br/>_Default: `30.0`_

#### `--concurrency` `<str>`

Number of concurrent requests to maintain. AIPerf issues a new request immediately when one completes, maintaining this level of in-flight requests. Can be combined with `--request-rate` to control the request rate. Pass a comma-separated list (e.g. `--concurrency 10,20,30`) to sweep over multiple concurrencies; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--prefill-concurrency` `<str>`

Max concurrent requests waiting for first token (prefill phase). Limits how many requests can be in the prefill/prompt-processing stage simultaneously. Pass a comma-separated list (e.g. `--prefill-concurrency 1,2,4`) to sweep over multiple values; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--request-concurrency` `<int>`

Max total in-flight requests (must be >= 1). Caps every wire request -- roots AND sub-agent forks -- from dispatch until the response returns, unlike --concurrency (which caps session trees and lets forks oversubscribe) and --prefill-concurrency (which releases at first token). Use it to bound the total in-flight requests an engine can see. If unset, total in-flight is unbounded.
<br/>_Constraints: ≥ 1_

#### `--request-rate` `<str>`

Target request rate in requests per second. AIPerf generates request timing according to `--request-rate-mode` to achieve this average rate. Can be combined with `--concurrency` to control the number of concurrent requests. Supports fractional rates (e.g., `0.5` = 1 request every 2 seconds). Pass a comma-separated list (e.g. `--request-rate 10,20,50`) to sweep over multiple rates; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--continuation-dispatch` `<str>`

Schedule profiling root continuation turns at the next rate slot (rate_slot, default), or after think time without consuming a session arrival slot (direct). Requires constant, poisson, or gamma request-rate scheduling; concurrency and request limits still apply. DAG children use their independent dispatch path.
<br/>_Default: `rate_slot`_

#### `--arrival-pattern`, `--request-rate-mode` `<str>`

Sets the arrival pattern for the load generated by AIPerf. Valid values: constant, poisson, gamma. `constant`: Generate requests at a fixed rate. `poisson`: Generate requests using a poisson distribution. `gamma`: Generate requests using a gamma distribution with tunable smoothness.
<br/>_Choices: [`concurrency_burst`, `constant`, `gamma`, `poisson`]_
<br/>_Default: `poisson`_

#### `--arrival-smoothness`, `--vllm-burstiness` `<float>`

Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma). Controls the shape of the arrival pattern: - 1.0: Poisson-like (exponential inter-arrivals, default) - &lt;1.0: Bursty/clustered arrivals (higher variance) - >1.0: Smooth/regular arrivals (lower variance) Compatible with vLLM's --burstiness parameter (same value = same distribution).
<br/>_Constraints: > 0_

#### `--request-count`, `--num-requests` `<str>`

The maximum number of requests to send. When none of `--request-count`, `--num-conversations`, or `--benchmark-duration` is set, the run is bounded automatically: trace datasets replay every record, `dag_jsonl` runs every root session, benchmark suites (SPEED-Bench, `spec_al_*`, `spec_bench`) run one full pass over every loaded conversation, concurrency runs send `max(10, 2 * concurrency)` requests (the largest value for a `--concurrency` sweep or `--search-space` concurrency range), and request-rate and user-centric runs send 10. Pass a comma-separated list (e.g. `--request-count 100,500,1000`) to sweep over multiple request counts; the converter promotes the list to a sweep on phases.profiling.requests before AIPerfConfig validation.

#### `--concurrency-ramp-duration` `<float>`

Duration in seconds to ramp session concurrency from 1 to target. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp prefill concurrency from 1 to target.
<br/>_Constraints: > 0_

#### `--request-rate-ramp-duration` `<float>`

Duration in seconds to ramp request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration), ensuring correct behavior for target rates below 1 QPS. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--request-rate-series` `<str>`

JSON file containing request-rate points for piecewise-linear request-rate control.

#### `--failed-request-threshold` `<float>`

Abort the run early when (failed_records / total_records) exceeds this ratio. Default None disables the check. Only PROFILING-phase records count toward the ratio. A grace floor of max(concurrency, 10) records must accumulate before the check is armed, so a single early failure cannot kill the run. When the threshold is exceeded a PROFILE_CANCEL is broadcast: in-flight requests drain via the normal cancel path, partial results are still aggregated, and the run exits non-zero. Pairs with the AGENTIC_REPLAY context-overflow drop in record_processor_service so the rate measures real failures only.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_

#### `--trajectory-start-min-ratio` `<float>`

AGENTIC_REPLAY only: lower bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. Sampled per trajectory at trajectory-build time; deterministic given --random-seed.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.25`_

#### `--trajectory-start-max-ratio` `<float>`

AGENTIC_REPLAY only: upper bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. The effective per-trace ceiling is min(int(max_ratio * n), n - 2) so at least one profile turn remains after warmup.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.75`_

#### `--trajectory-start-weighting` `<str>`

AGENTIC_REPLAY only: how the lanes the run starts with weight the traces they draw. 'none' (default) takes the next trace from the dataset sampler, whatever its length. 'request-count' draws each trace in proportion to its eligible start turns. 'output-tokens' draws each trace in proportion to the recorded output tokens of those turns, an estimate of the time lanes spend on it, so traces that take longer to replay hold more of the starting lanes, as in a long run. Both draw with replacement and need a cache-bust target or --allow-dataset-wrap. The start turn inside the trace stays uniform. Lanes started later always take the next trace from the sampler, from its first turn.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `none` | _default_ | No weighting: each starting lane takes the next trace from the dataset sampler, whatever its length. |
| `request-count` |  | Each starting lane draws a trace with probability proportional to its eligible start turns (about its request count), with replacement: every eligible start turn of the dataset is equally likely. Exact when every turn takes as long. Needs no recorded output length. |
| `output-tokens` |  | Each starting lane draws a trace with probability proportional to the recorded output tokens of its eligible start turns, with replacement. Output length stands for the time a turn holds its lane, so traces whose turns generate more hold more of the starting lanes, as in a long run. Needs a recorded output length on every turn. |

#### `--burst-phase-starts`

AGENTIC_REPLAY only: collapse the WARMUP-start and PROFILING-start dispatches into synchronized bursts instead of preserving recorded spacing. By default (False), WARMUP requests are aligned globally so every trajectory reaches t* together. PROFILING subtracts one phase-wide minimum from every first request offset: the earliest request starts immediately and all other trajectories retain their recorded spacing. Pass --burst-phase-starts to subtract a separate minimum per lane, making every lane start immediately. Subsequent inter-turn delays are timing-faithful in either mode.
<br/>_Flag (no value required)_

#### `--trace-idle-gap-cap-seconds` `<float>`

Hard ceiling (seconds) for observed runtime idle time within each AgentX trajectory tree. The idle clock covers initial future work and restarts when the final in-flight request across the root and all descendant streams completes. If no request from that tree reaches the wire before the cap, AIPerf uniformly advances only that tree's pending replay timers. Dataset timestamps are unchanged, and request order, spawn/join dependencies, and replay barriers remain authoritative. Defaults to None (no per-trace runtime idle cap).
<br/>_Constraints: ≥ 0.0_

#### `--agentic-replay-lifecycle` `<str>`

Agentic replay admission: steady-state recycles traces; finite selects agentic replay timing and runs each eligible root from turn 0 once, ending after all descendants finish. Finite requires HTTP and a profiling concurrency phase without warmup, stop conditions, cancellation, or trace-delay compression.
<br/>_Choices: [`steady-state`, `finite`]_
<br/>_Default: `steady-state`_

#### `--system-idle-gap-cap-seconds` `<float>`

AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled. When no requests are in flight or ready, all pending request timers shift earlier uniformly so the next request arrives within this limit. Per-trace timing is otherwise preserved. None disables the cap.
<br/>_Constraints: ≥ 0.0_

### Scenario

#### `--scenario` `<str>`

Lock all benchmark invariants for a named scenario ('agentx' or 'inferencex-agentx-mvp'). Conflicts with the locked invariants raise ScenarioLockError at startup unless --unsafe-override is also passed. Distinct from the sweep ``scenarios`` strategy (hand-picked named runs).

#### `--unsafe-override`

Convert scenario lock errors to warnings; stamps submission_valid=false in the aggregate output. No-op without --scenario.
<br/>_Flag (no value required)_

### Warmup

#### `--warmup-request-count`, `--num-warmup-requests` `<int>`

The maximum number of warmup requests to send before benchmarking. If not set and no --warmup-duration is set, then no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--warmup-duration` `<float>`

The maximum duration in seconds for the warmup phase. If not set, it will use the `--warmup-request-count` value. If neither are set, no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--agentic-cache-warmup-duration` `<float>`

Additional agentic replay warmup duration in seconds. After the normal snapshot warmup drains, AIPerf continues the live trajectories without recorded idle delays and with outputs capped at 10 tokens, then drains and resumes profiling from the resulting trajectory state using each live stream's full next-turn delay. Mutually exclusive with --warmup-requests-per-lane.
<br/>_Constraints: > 0_

#### `--warmup-requests-per-lane` `<int>`

Deterministic agentic cache-pressure warmup request budget per concurrency lane, additional to mandatory snapshot primers. For example, 10 with concurrency 16 sends 160 additional cache-pressure requests after the primers. Mutually exclusive with --agentic-cache-warmup-duration.
<br/>_Constraints: > 0_

#### `--agentic-warmup-grace-period` `<float>`

AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends. The agentic warmup is synthesized from the profiling phase rather than a user-declared warmup phase, so it does NOT honor `--warmup-grace-period` (which requires `--warmup-duration`). If not set, the warmup barrier waits indefinitely until every primed trajectory returns.
<br/>_Constraints: ≥ 0_

#### `--num-warmup-sessions` `<int>`

The number of sessions to use for the warmup phase. If not set, it will use the `--warmup-request-count` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-concurrency` `<int>`

The concurrency value to use for the warmup phase. If not set, it will use the `--concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-prefill-concurrency` `<int>`

The prefill concurrency value to use for the warmup phase. If not set, it will use the `--prefill-concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-request-concurrency` `<int>`

The total in-flight request cap to use for the warmup phase. Falls back to `--request-concurrency` only when that flag is given on the command line. A phase declared in a config file keeps its own `request_concurrency` (unset means uncapped).
<br/>_Constraints: ≥ 1_

#### `--warmup-request-rate` `<float>`

The request rate to use for the warmup phase. If not set, it will use the `--request-rate` value.
<br/>_Constraints: > 0_

#### `--warmup-arrival-pattern` `<str>`

The arrival pattern to use for the warmup phase. If not set, it will use the `--arrival-pattern` value. Valid values: constant, poisson, gamma.

#### `--warmup-grace-period` `<float>`

The grace period in seconds to wait for responses after warmup phase ends. Only applies when warmup is enabled. Responses received within this period are included in warmup completion. If not set, waits indefinitely for all warmup responses.
<br/>_Constraints: ≥ 0_

#### `--warmup-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup session concurrency from 1 to target. If not set, uses `--concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup prefill concurrency from 1 to target. If not set, uses `--prefill-concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-request-rate-ramp-duration` `<float>`

Duration in seconds to ramp warmup request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration). If not set, uses `--request-rate-ramp-duration` value.
<br/>_Constraints: > 0_

### User-Centric Rate

#### `--user-centric-rate` `<float>`

Enable user-centric rate limiting mode with the specified request rate (QPS). Each user has a gap = num_users / qps between turns. Users block on their previous turn (no interleaving within a user). New users are spawned on a fixed schedule to maintain steady-state throughput. Designed for KV cache benchmarking with realistic multi-user patterns. Requires --num-users to be set.
<br/>_Constraints: > 0_

#### `--num-users` `<str>`

The number of initial users to use for --user-centric-rate mode. Pass a comma-separated list (e.g. `--num-users 4,8,16`) to sweep over user counts; the converter promotes the list to a sweep on phases.profiling.users before AIPerfConfig validation.

### Request Cancellation

#### `--request-cancellation-rate` `<float>`

Percentage (0-100) of requests to cancel for testing cancellation handling. Cancelled requests are sent normally but aborted after `--request-cancellation-delay` seconds. Useful for testing graceful degradation and resource cleanup.
<br/>_Constraints: > 0.0, ≤ 100.0_

#### `--request-cancellation-delay` `<float>`

Seconds to wait after the request is fully sent before cancelling. A delay of 0 means 'send the full request, then immediately disconnect'. Requires --request-cancellation-rate to be set.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `0.0`_

### Output

#### `--output-artifact-dir`, `--artifact-dir` `<str>`

Output directory for all benchmark artifacts including metrics (`.csv`, `.json`, `.jsonl`), raw data (`_raw.jsonl`), GPU telemetry (`_gpu_telemetry.jsonl`), and time-sliced metrics (`_timeslices.csv/json`). Directory created if it doesn't exist. All output file paths are constructed relative to this directory.
<br/>_Default: `artifacts`_

#### `--profile-export-prefix`, `--profile-export-file` `<str>`

Base filename for ALL exported files. With prefix='foo' every output becomes `foo.csv`, `foo.json`, `foo_timeslices.{csv,json}`, `foo.jsonl`, `foo_raw.jsonl`, `foo_outputs.json`, `foo_gpu_telemetry.jsonl`, and `foo_server_metrics.{jsonl,json,csv,parquet}`. When unset (the default), historical per-file names are used: `profile_export_aiperf.{csv,json}` for the summary, `profile_export.jsonl` and `profile_export_raw.jsonl` for records, `outputs.json`, `gpu_telemetry_export.jsonl`, and `server_metrics_export.*`. Known suffixes (e.g. `_raw.jsonl`, `_outputs.json`, `_timeslices.csv`, `_server_metrics.parquet`) are stripped from the supplied value.

#### `--export-level`, `--profile-export-level` `<str>`

Controls which output files are generated. `summary`: Only aggregate metrics files (`.csv`, `.json`). `records`: Includes per-request metrics (`.jsonl`). `raw`: Includes raw request/response data (`_raw.jsonl`) and, unless `--no-export-outputs-json` is passed, the generated text (`_outputs.json`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `summary` |  | Export only aggregated/summarized metrics (most compact) |
| `records` | _default_ | Export per-record metrics after aggregation with display unit conversion (CLI default) |
| `raw` |  | Export raw parsed records with full request/response data (most detailed) |

#### `--slice-duration` `<float>`

Duration in seconds for time-sliced metric analysis. When set, AIPerf divides the benchmark timeline into fixed-length windows and computes metrics separately for each window. This enables analysis of performance trends and variations over time (e.g., warmup effects, degradation under sustained load).
<br/>_Constraints: > 0_

#### `--auto-plot`, `--no-auto-plot`

Auto-invoke `aiperf plot` against the artifact directory after the benchmark completes. None = defer to recipe default (False if no recipe). True/False = explicit override. Failures are logged but do not fail the command unless --plot-required is set.

#### `--plot-required`

Treat auto-plot failures as fatal: re-raise so `aiperf profile` exits non-zero. Only meaningful when auto-plot is on. Default False = warn and continue.
<br/>_Flag (no value required)_

#### `--export-outputs-json`, `--no-export-outputs-json`

Export generated response text after the run. When enabled, the raw generated-text payload for each request is written to `outputs.json` in the artifact directory, or to `<prefix>_outputs.json` when `--profile-export-prefix` is set (prefix `foo` gives `foo_outputs.json`). Implied by `--export-level raw`; pass `--no-export-outputs-json` to opt out of the extra file while keeping raw export.

#### `--otel-url` `<str>`

OTLP/HTTP metrics endpoint URL.

#### `--stream` `<list>`

Select which AIPerf telemetry domains to stream over OTel. Valid values: 'metrics', 'timing', or 'default'. 'default' streams both metrics and timing. Examples: --stream metrics | --stream timing | --stream metrics timing.

#### `--otel-resource-attributes` `<list>`

Custom OTel resource attributes as key=value pairs. Merged into the default resource attributes on every exported metric.

#### `--gen-ai-provider` `<str>`

GenAI semantic convention provider override.

#### `--mlflow-tracking-uri` `<str>`

MLflow tracking URI.

#### `--mlflow-experiment` `<str>`

MLflow experiment name.

#### `--mlflow-run-name` `<str>`

MLflow run name.

#### `--mlflow-tag` `<list>`

Additional MLflow run tags to attach on upload. Specify as key:value pairs (e.g., --mlflow-tag team:perf) or as JSON string.

#### `--mlflow-parent-run-id` `<str>`

Optional MLflow parent run ID.

#### `--mlflow-artifact-glob` `<list>`

Artifact glob overrides for MLflow upload. Can be specified multiple times or as a comma-separated list.

#### `--wandb-project` `<str>`

Weights & Biases project name. Setting this enables wandb export.

#### `--wandb-entity` `<str>`

Weights & Biases entity (team or user). Defaults to the API key's default entity.

#### `--wandb-run-name` `<str>`

Weights & Biases run name.

#### `--wandb-tag` `<list>`

Additional Weights & Biases run tags to attach on upload. Can be specified multiple times or as a comma-separated list.

### HTTP Trace

#### `--export-http-trace`

Include HTTP trace data (timestamps, chunks, headers, socket info) in profile_export.jsonl. Computed metrics (http_req_duration, http_req_waiting, etc.) are always included regardless of this setting. See the HTTP Trace Metrics guide for details on trace data fields.
<br/>_Flag (no value required)_

#### `--show-trace-timing`

Display HTTP trace timing metrics in the console at the end of the benchmark. Shows detailed timing breakdown: blocked, DNS, connecting, sending, waiting (TTFB), receiving, and total duration following k6 naming conventions.
<br/>_Flag (no value required)_

### Server Metrics

#### `--server-metrics` `<list>`

Server metrics collection (ENABLED BY DEFAULT). Automatically collects from inference endpoint base_url + `/metrics`. Optionally specify additional custom Prometheus-compatible endpoint URLs (e.g., http://node1:8081/metrics, https://node2/prometheus). Explicit URL paths are preserved; pathless URLs default to `/metrics`. Use `--no-server-metrics` to disable collection. Example: `--server-metrics node1:8081 node2:9090/metrics` for additional endpoints.

#### `--server-metrics-header` `<list>`

Custom HTTP headers for explicitly configured server-metrics URLs. Specify as `Header:Value` pairs (e.g., `--server-metrics-header "Authorization:Bearer <token>"`) or as a JSON string. Can be specified multiple times. These headers are independent of inference request headers from `--header` / `-H`.

#### `--no-server-metrics`

Disable server metrics collection entirely.

#### `--server-metrics-formats` `<list>`

Specify which output formats to generate for server metrics. Multiple formats can be specified (e.g., `--server-metrics-formats json csv parquet`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `json` | _default_ | Export aggregated statistics in JSON hybrid format with metrics keyed by name. Best for: Programmatic access, CI/CD pipelines, automated analysis. |
| `csv` | _default_ | Export aggregated statistics in CSV tabular format organized by metric type. Best for: Spreadsheet analysis, Excel/Google Sheets, pandas DataFrames. |
| `jsonl` |  | Export raw time-series records in line-delimited JSON format. Best for: Time-series analysis, debugging, visualizing metric evolution. Warning: Can generate very large files for long-running benchmarks. |
| `parquet` |  | Export raw time-series data with delta calculations in Parquet columnar format. Best for: Analytics with DuckDB/pandas/Polars, efficient storage, SQL queries. Includes cumulative deltas from reference point for counters and histograms. |

### Network Latency

#### `--network-latency-automatic`

Automatically measure network latency (DISABLED BY DEFAULT). Opens a fresh TCP connection to the endpoint throughout the run, measures the handshake RTT, and subtracts the mean from request-start-anchored latency metrics (request_latency, time_to_first_token, time_to_first_output_token). Raw metrics are preserved; adjusted values are emitted as separate network_adjusted_* metrics plus a network_rtt summary. Mutually exclusive with --network-latency-mean.
<br/>_Flag (no value required)_

#### `--network-latency-mean` `<float>`

Set a fixed mean network RTT in milliseconds to subtract, bypassing active probing. Implicitly enables network latency adjustment. Mutually exclusive with --network-latency-automatic.
<br/>_Constraints: ≥ 0.0_

#### `--network-latency-ping-interval` `<float>`

Seconds between TCP-handshake RTT probes during profiling (default: 1.0s). Only applies with --network-latency-automatic.
<br/>_Constraints: > 0.0_

### GPU Telemetry

#### `--gpu-telemetry` `<list>`

Enable GPU telemetry console display and optionally specify: (1) 'pynvml' or 'amdsmi' to use a local GPU library instead of DCGM HTTP endpoints, (2) 'dashboard' for realtime dashboard mode, (3) custom DCGM exporter URLs (e.g., http://node1:9401/metrics), (4) custom metrics CSV file (e.g., custom_gpu_metrics.csv). Default: DCGM mode with localhost:9400 and localhost:9401 endpoints. Examples: --gpu-telemetry pynvml | --gpu-telemetry amdsmi | --gpu-telemetry dashboard node1:9400.

#### `--no-gpu-telemetry`

Disable GPU telemetry collection entirely.

### UI

#### `--ui-type`, `--ui` `<str>`

Select the user interface type for displaying benchmark progress. `dashboard` shows real-time metrics in a Textual TUI, `simple` uses TQDM progress bars, `none` disables UI completely. Defaults to `dashboard` in interactive terminals, `none` when not a TTY (e.g., piped or redirected output). Automatically set to `simple` when using `--verbose` or `--extra-verbose` in a TTY.
<br/>_Choices: [`dashboard`, `none`, `simple`]_
<br/>_Default: `dashboard`_

### Multi-Run

#### `--num-profile-runs` `<int>`

Number of profile runs to execute for confidence reporting. Must be between 1 and 10. When set to 1 (default), runs a single benchmark. When set to >1, runs multiple benchmarks and computes aggregate statistics (mean, std, confidence intervals, coefficient of variation) across runs. Useful for quantifying variance and establishing confidence in results.
<br/>_Constraints: ≥ 1, ≤ 10_
<br/>_Default: `1`_

#### `--profile-run-cooldown-seconds` `<float>`

Cooldown duration in seconds between profile runs. Only applies when --num-profile-runs > 1. Allows the system to stabilize between runs (e.g., clear caches, cool down GPUs). Default is 0 (no cooldown).
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--confidence-level` `<float>`

Confidence level for computing confidence intervals (0-1). Only applies when --num-profile-runs > 1. Common values: 0.90 (90%), 0.95 (95%, default), 0.99 (99%). Higher values produce wider confidence intervals.
<br/>_Constraints: > 0, &lt; 1_
<br/>_Default: `0.95`_

#### `--profile-run-disable-warmup-after-first`, `--no-profile-run-disable-warmup-after-first`

Disable warmup for profile runs after the first. Only applies when --num-profile-runs > 1. When True (default), only the first run includes warmup, subsequent runs measure steady-state performance for more accurate aggregate statistics. When False, all runs include warmup (useful for long cooldown periods or when testing cold-start performance).
<br/>_Default: `True`_

#### `--set-consistent-seed`, `--no-set-consistent-seed`

Automatically set random seed for consistent workloads across runs. Only applies when --num-profile-runs > 1. When True (default), automatically sets --random-seed=42 if not specified, ensuring identical workloads across all runs for valid statistical comparison. When False, preserves None seed, resulting in different workloads per run (not recommended for confidence reporting as it produces invalid statistics). If --random-seed is explicitly set, that value is always used regardless of this setting.
<br/>_Default: `True`_

#### `--vary-seed-per-trial`, `--no-vary-seed-per-trial`

When True, derive a distinct seed for each trial of a variation via SHA-256 over (envelope_seed, variation.label, trial). When False (default), all trials of a variation share the same seed, giving pure-runtime variance for confidence intervals. Enable when you want trials to also sample different inputs (captures end-to-end variance at the cost of conflating input noise with runtime noise in the resulting confidence statistics).

#### `--convergence-metric` `<str>`

Target metric name for adaptive convergence stopping. When set with --num-profile-runs > 1, enables adaptive mode that stops early once the metric stabilizes according to --convergence-mode. Uses --num-profile-runs as the maximum run cap. Example metrics: time_to_first_token, request_latency, inter_token_latency.

#### `--convergence-stat` `<str>`

Statistic to evaluate for convergence when using ci_width or cv mode. Common values: avg, p50, p90, p95, p99. Only applies when --convergence-metric is set.
<br/>_Choices: [`avg`, `p50`, `p90`, `p95`, `p99`, `min`, `max`]_
<br/>_Default: `avg`_

#### `--convergence-threshold` `<float>`

Threshold for convergence detection. For ci_width mode: maximum CI width as a fraction of the mean. For cv mode: maximum coefficient of variation. For distribution mode: KS test p-value threshold. When unset, each mode uses its own algorithm-specific default. Only applies when --convergence-metric is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--convergence-mode` `<str>`

Statistical method for convergence detection. ci_width: Stop when Student's t confidence interval width relative to mean is below threshold. cv: Stop when coefficient of variation (std/mean) is below threshold. distribution: Stop when KS test p-value indicates latest run matches prior runs (requires --export-level records or --export-level raw; rejected with --export-level summary). Only applies when --convergence-metric is set.
<br/>_Choices: [`ci_width`, `cv`, `distribution`]_
<br/>_Default: `ci_width`_

#### `--parameter-sweep-cooldown-seconds` `<float>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20). Honored by MultiRunOrchestrator when iterating plan.configs. Default 0.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--parameter-sweep-same-seed`, `--no-parameter-sweep-same-seed`

If true, every sweep variation reuses the same random seed (correlated comparisons). If false (default), each variation derives a unique seed `base_seed + variation.index` so independent draws exercise different inputs. Requires --random-seed when true.

#### `--parameter-sweep-mode` `<str>`

Execution order for sweep + multi-trial composition. 'repeated' (default) iterates trials as the outer loop and variations as the inner loop, so all variations run within trial 1, then within trial 2, etc. 'independent' inverts the loops: all trials at one variation complete before the next variation starts. Both modes produce the same total runs, only the artifact-path layout and submit order differ.
<br/>_Choices: [`independent`, `repeated`]_
<br/>_Default: `repeated`_

#### `--sweep-type` `<str>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed.
<br/>_Default: `grid`_

#### `--no-sweep-table`

Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive, when the dashboard UI is active, or for single-cell sweeps.

#### `--search-space` `<list>`

Adaptive-search space dimensions. Repeatable. Each value is 'path:lo,hi[:kind]', e.g. 'phases.profiling.concurrency:1,1000:int'. Mutually exclusive with magic-list flags (--concurrency 10,20,30) and with explicit sweep blocks. See docs/sweeping/bayesian-optimization.md.

#### `--search-metric` `<str>`

Metric tag to optimize, e.g. 'output_token_throughput'. Required when --search-space is set. Must match a key in RunResult.summary_metrics produced by the run (NOT the flattened '_avg' / '_p99' aggregator-suffixed key).

#### `--search-stat` `<str>`

Statistic on the metric: avg / p50 / p90 / p95 / p99. Defaults to 'avg' when omitted (set by the CLIConfig -> AIPerfConfig converter).

#### `--search-direction` `<str>`

Optimization direction. Required when --search-space is set.

#### `--search-max-iterations` `<int>`

Maximum number of search iterations. Each iteration runs --num-profile-runs benchmarks. Required when --search-space is set.
<br/>_Constraints: ≥ 2, ≤ 200_

#### `--search-initial-points` `<int>`

Random Sobol points before fitting the GP. Defaults to 5 when omitted. Must be &lt; --search-max-iterations.
<br/>_Constraints: ≥ 1_

#### `--search-random-seed` `<int>`

Random seed for reproducible search trajectories. When unset, the planner uses non-deterministic randomness.
<br/>_Constraints: ≥ 0_

#### `--search-planner` `<str>`

Outer-loop search planner plugin. Default `bayesian` is a curated Optuna preset that uses BoTorch qLogNEI/qLogNEHVI when the optional `botorch` extra is installed and otherwise falls back to Optuna TPE with a warning. `optuna` is the expert-mode alternative exposing `--optuna-sampler` (tpe / gp / botorch) and `--optuna-acquisition`. Explicit unavailable optional samplers raise. Third-party planners registered under the `search_planner` plugin category are accepted here. Only applies when --search-space is set.
<br/>_Choices: [`bayesian`, `monotonic_sla`, `smooth_isotonic`, `optuna`]_

#### `--optuna-sampler` `<str>`

Optuna sampler selection. Only consulted when --search-planner=optuna. ``botorch`` is the preferred implicit default and requires the optional ``botorch`` extra; when the implicit default is unavailable, the planner warns and falls back to ``tpe``. Explicit ``botorch`` requests raise if the optional stack is unavailable. ``tpe`` is dep-light and ships with Optuna core. ``gp`` is Optuna's native GP-EI with inequality constraints (Optuna 4.2+) but requires ``torch``.

#### `--optuna-acquisition` `<str>`

Acquisition function override for the Optuna BoTorch sampler. Only consulted when --search-planner=optuna AND --optuna-sampler=botorch; rejected otherwise. ``None`` (default) lets Optuna pick (single-objective unconstrained -> LogEI per Optuna v4.x). ``logei``/``qlogei`` make that explicit. ``qnei`` selects plain noisy EI (Letham 2017). ``qlognei`` selects qLogNoisyExpectedImprovement (Ament 2023, https://arxiv.org/abs/2310.20708) -- BoTorch's strongly recommended modern noisy-EI default; requires ``botorch>=0.10``. Multi-objective variants (``qehvi``/``qnehvi``/``qlognehvi``) are accepted when ``objectives`` has length > 1; the planner rejects them on single-objective configs.

#### `--optuna-terminator` `<str>`

Optional posterior-regret stopping rule layered on top of the three-signal convergence check. Only consulted when --search-planner=optuna. ``regret`` selects Optuna's ``RegretBoundEvaluator`` (Makarova et al. 2022, https://proceedings.mlr.press/v188/makarova22a.html). ``emmr`` selects ``EMMREvaluator`` (Ishibashi et al. 2023, https://proceedings.mlr.press/v206/ishibashi23a.html). Both are in the same family as Wilson 2024's PRB stopping rule and ship in Optuna core (no extra dep). ``none`` (default) disables; convergence is then driven by --search-max-iterations / --improvement-patience / --plateau-cv only.

#### `--search-percentile-pooling` `<str>`

Percentile aggregation strategy when --search-stat is a percentile (p50/p90/p95/p99). ``mean`` (default) computes the BO objective as the arithmetic mean of per-trial percentiles across --num-profile-runs trials. ``pooled`` walks each trial's per-request profile_export.jsonl, accumulates raw samples from successful profiling-phase rows (warmup and error rows are excluded), and computes ``np.percentile`` over the pooled bag -- exposing more tail mass than mean-of-percentiles (correct for SLO claims; same argmax for ranking on monotone problems). ``pooled`` requires --export-level records; if a trial's JSONL is missing or unreadable the planner falls back to mean for that iteration with a warning. Rejected when --search-stat is ``avg``.

#### `--bo-constraint-mode` `<str>`

Deprecated and ignored. The bayesian preset and the optuna expert mode both use Optuna's native ``constraints_func`` (Letham et al. 2019, arXiv:1706.07094), which subsumes both the soft-penalty and EIC formulations. Accepted for backwards compatibility but has no effect: the value flows through ``_converter_optionals._SWEEP_OPTIONAL_FIELDS`` to ``AdaptiveSearchSweep.constraint_mode`` (see ``aiperf.config.sweep.config``), and that field is not read by any planner.

#### `--variant`, `--sweep-variant` `<list>`

Repeatable: each occurrence describes one sweep variation. Format: '[name:] key=value, key=value, ...'. Keys are CLI flag names with the leading '--' stripped, in either kebab-case or snake_case (isl, osl, concurrency, request-rate / request_rate, request-count / request_count, benchmark-duration / benchmark_duration, ...). Multi-occurrence emits a ScenarioSweep. Mutually exclusive with magic-list flags, --search-recipe, and YAML-declared sweeps. Single-occurrence is rejected -- use the standalone --isl / --osl / --concurrency flags for a one-off.

#### `--search-sla` `<list>`

SLA filter to attach to the adaptive-search or grid path. Format: 'metric_tag:stat:op:threshold'. Stat in {avg, min, max, p1, p5, p10, p25, p50, p75, p90, p95, p99}; op in {lt, le, gt, ge}; threshold is a float in the metric's native unit. For request_error_rate, 1 means 1% (percentage points), unlike --error-rate-sla, which accepts a fraction. Repeatable. Example: --search-sla 'time_to_first_token:p95:lt:200' --search-sla 'request_error_rate:avg:lt:1'. Composes with recipe-named SLA flags (--ttft-sla-ms etc.); the final filter list is recipe filters first, then --search-sla filters in CLI order.

#### `--search-sla-tier` `<list>`

Multi-tier SLO grouping flag. Each invocation defines one tier of SLA filters. Format: 'LABEL:FILTER[,FILTER...]' or 'FILTER[,FILTER...]' (auto-labels tier_1, tier_2, ...). Requires 2-10 invocations. Example: --search-sla-tier 'fast:output_token_throughput:avg:gt:300,time_to_first_token:p95:lt:5000' --search-sla-tier 'standard:output_token_throughput:avg:gt:100,time_to_first_token:p95:lt:10000'. When used, all --search-sla filters are still parsed and compose with tier definitions.

#### `--search-recipe` `<str>`

Named search-recipe preset that expands to an adaptive-search or sweep block. Mutually exclusive with explicit --search-* flags. Recipes are registered under the search_recipe plugin category. Example: --search-recipe max-throughput-ttft-sla --ttft-sla-ms 200.

#### `--ttft-sla-ms` `<float>`

Time-to-first-token SLA threshold in milliseconds. Required by TTFT-SLA recipes (e.g. max-throughput-ttft-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--isl-osl-pairs` `<str>`

Paired ISL/OSL workload shapes for the pareto-sweep recipe, e.g. '128/128,512/256,2048/512'. Each pair is '&lt;isl>/&lt;osl>' with positive ints; pairs are comma-separated and whitespace-tolerant. Recipe-only flag; ignored unless --search-recipe pareto-sweep is set.

#### `--itl-sla-ms` `<float>`

Inter-token-latency SLA threshold in milliseconds. Required by ITL-SLA recipes (e.g. max-throughput-itl-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--tpot-sla-ms` `<float>`

Time-per-output-token SLA threshold in milliseconds. Maps to the `inter_token_latency` metric tag (TPOT and ITL are equivalent in this codebase). Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Streaming required.
<br/>_Constraints: > 0_

#### `--e2e-sla-ms` `<float>`

End-to-end request-latency SLA threshold in milliseconds (p99). Maps to the `request_latency` metric tag. Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0_

#### `--error-rate-sla` `<float>`

Maximum acceptable request error rate as a fraction in (0, 1) (e.g. 0.05 = 5%). Maps to the `request_error_rate` metric tag (avg), converting the fraction to the metric's percentage-point scale. Consumed by the max-concurrency-under-sla recipe; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0, &lt; 1_

#### `--slo-attainment-fraction` `<float>`

Minimum fraction of requests that must satisfy ALL configured per-request SLOs (TTFT/TPOT/E2E) for a configuration to be considered feasible by the goodput recipe. Bounded in (0, 1]. Default 0.95 matches DistServe's canonical attainment-fraction convention (https://arxiv.org/pdf/2401.09670). Consumed by the max-goodput-under-slo recipe; ignored otherwise.
<br/>_Constraints: > 0, ≤ 1_

#### `--search-style` `<str>`

Search strategy for the max-concurrency-under-sla recipe. 'smooth_isotonic' (default) runs PAVA + PCHIP smooth-isotonic regression-based 1D SLA-saturation search. 'monotonic' runs a 1D binary-search via the MonotonicSLASearchPlanner (~10-20 iterations). 'bo' runs penalty Bayesian Optimization (~30 iterations). 'optuna' runs the same penalty-BO formulation via the OptunaSearchPlanner (TPE/GP/BoTorch samplers; BoTorch requires the optional botorch extra). 'grid' runs a log-spaced 8-step sweep + sla_breach_knee post-process. Recipe-only flag; ignored unless --search-recipe max-concurrency-under-sla is set.

#### `--degradation-threshold` `<float>`

Relative latency degradation threshold for the concurrency-ramp recipe (e.g. 0.20 = 20%). The recipe's post-process handler reports the first concurrency where p99 latency exceeds baseline * (1 + threshold). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--degradation-metric-tag` `<str>`

ConcurrencyRamp post-process: metric tag for knee detection (default: request_latency). Use, e.g., 'time_to_first_token' to detect the knee on TTFT instead of end-to-end request latency. Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--degradation-stat` `<str>`

ConcurrencyRamp post-process: statistic for knee detection (default: p99). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--isl-min` `<int>`

Minimum input-sequence-length for the prefill-ttft-curve recipe (default 256 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-max` `<int>`

Maximum input-sequence-length for the prefill-ttft-curve recipe (default 32768 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-steps` `<int>`

Number of log-spaced steps for the prefill-ttft-curve recipe's ISL grid (default 8 when omitted). Must be >= 2 — a single-point ramp degenerates and post-process can't compute a baseline. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--concurrency-min` `<int>`

Lower bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1 for concurrency-ramp, 1 for decode-itl-curve). Must be &lt; --concurrency-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-max` `<int>`

Upper bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1000 for concurrency-ramp, 200 for decode-itl-curve). Must be > --concurrency-min. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-steps` `<int>`

Number of log-spaced steps for the concurrency sweep axis used by concurrency-ramp (default 8) and decode-itl-curve (default 6). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--osl-min` `<int>`

Minimum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 64 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-max` `<int>`

Maximum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 1024 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-steps` `<int>`

Number of log-spaced steps for the decode-itl-curve recipe's OSL grid (default 4 when omitted). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

### Accuracy

#### `--accuracy-benchmark` `<str>`

Accuracy benchmark to run (e.g., mmlu, aime, hellaswag). When set, enables accuracy benchmarking mode alongside performance profiling.
<br/>_Choices: [`mmlu`, `mmlu_pro`, `aime`, `hellaswag`, `bigbench`, `aime24`, `aime25`, `math_500`, `gsm8k`, `gpqa_diamond`, `lcb_codegeneration`]_

#### `--accuracy-tasks` `<list>`

Specific tasks or subtasks within the benchmark to evaluate (e.g., specific MMLU subjects). Accepts comma-separated values (e.g. abstract_algebra,anatomy) or repeated flags. If not set, all tasks are included.

#### `--accuracy-n-shots` `<int>`

Number of few-shot examples to include in the prompt. 0 means zero-shot evaluation, None uses the benchmark default (e.g. MMLU=5). Maximum 32.
<br/>_Constraints: ≥ 0, ≤ 32_

#### `--accuracy-enable-cot`, `--accuracy-no-enable-cot`

Enable chain-of-thought prompting for accuracy evaluation. Adds reasoning instructions to the prompt. Defaults to the benchmark's ``default_enable_cot`` metadata when unset (e.g. AIME defaults to True).
<br/>_Flag (no value required)_

#### `--accuracy-grader` `<str>`

Override the default grader for the selected benchmark (e.g., exact_match, math, multiple_choice, code_execution). If not set, uses the benchmark's default grader.
<br/>_Choices: [`exact_match`, `math`, `multiple_choice`, `code_execution`, `lighteval_expr`, `lighteval_latex`, `lighteval_gpqa`, `lighteval_gsm8k`, `mmlu_pro`]_

#### `--accuracy-system-prompt` `<str>`

Custom system prompt to use for accuracy evaluation. Overrides any benchmark-specific system prompt.

#### `--accuracy-verbose`

Enable verbose output for accuracy evaluation, showing per-problem grading details.
<br/>_Flag (no value required)_

### Service

#### `--log-level` `<str>`

Set the logging verbosity level. Controls the amount of output displayed during benchmark execution. Use `TRACE` for debugging ZMQ messages, `DEBUG` for detailed operation logs, or `INFO` (default) for standard progress updates.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `TRACE` |  | Most verbose. Logs all operations including ZMQ messages and internal state changes. |
| `DEBUG` |  | Detailed debugging information. Logs function calls and important state transitions. |
| `INFO` | _default_ | General informational messages. Default level showing benchmark progress and results. |
| `NOTICE` |  | Important informational messages that are more significant than INFO but not warnings. |
| `WARNING` |  | Warning messages for potentially problematic situations that don't prevent execution. |
| `SUCCESS` |  | Success messages for completed operations and milestones. |
| `ERROR` |  | Error messages for failures that prevent specific operations but allow continued execution. |
| `CRITICAL` |  | Critical errors that may cause the benchmark to fail or produce invalid results. |

#### `-v`, `--verbose`

Equivalent to `--log-level DEBUG`. Enables detailed logging output showing function calls and state transitions. Also automatically switches UI to `simple` mode for better console visibility. Does not include raw ZMQ message logging.
<br/>_Flag (no value required)_

#### `-vv`, `--extra-verbose`

Equivalent to `--log-level TRACE`. Enables the most verbose logging possible, including all ZMQ messages, internal state changes, and low-level operations. Also switches UI to `simple` mode. Use for deep debugging.
<br/>_Flag (no value required)_

#### `--record-processor-service-count`, `--record-processors` `<int>`

Number of `RecordProcessor` services to spawn for parallel metric computation. Higher request rates require more processors to keep up with incoming records. If not specified, automatically determined based on worker count (typically 1-2 processors per 8 workers).
<br/>_Constraints: ≥ 1_

#### `--api-port` `<int>`

AIPerf API port (enables HTTP + WebSocket endpoints).
<br/>_Constraints: ≥ 1, ≤ 65535_

#### `--api-host` `<str>`

AIPerf API host (requires --api-port or AIPERF_API_SERVER_PORT to be set).

#### `--stats-interval` `<float>`

Interval in seconds between realtime stats publishes (dashboards and the per-tick log block). 0 disables the log block while dashboards continue to poll. Defaults to 5s under --ui dashboard, 30s otherwise. Overrides AIPERF_UI_REALTIME_METRICS_INTERVAL.
<br/>_Constraints: ≥ 0.0, ≤ 1000.0_

### ZMQ Communication

#### `--zmq-host` `<str>`

Host address for internal ZMQ TCP communication between AIPerf services. Defaults to `127.0.0.1` (localhost) for single-machine deployments. For distributed setups, set to a reachable IP address. All internal service-to-service communication (message bus, dataset manager, workers) uses this host for TCP sockets.
<br/>_Default: `127.0.0.1`_

#### `--zmq-ipc-path` `<str>`

Directory path for ZMQ IPC (Inter-Process Communication) socket files. When using IPC transport instead of TCP, AIPerf creates Unix domain socket files in this directory for faster local communication. Auto-generated in system temp directory if not specified. Only applicable when using IPC communication backend.

#### `--zmq-dual-bind`

Select the ZMQ dual-bind communication backend (IPC + TCP). All dual-bind knobs are cluster-managed; this flag only selects the discriminator and the converter routes downstream to the default.
<br/>_Flag (no value required)_

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

#### `--name` `<str>`

Human-readable name for the benchmark job (DNS label, max 40 chars).

#### `--image` `<str>`

AIPerf container image to use for Kubernetes deployment.
<br/>_Constraints: min: 1_

#### `--image-pull-policy` `<str>`

Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `Always` |  | Every time the kubelet launches a container, it queries the registry to resolve the name to a digest. Uses cached image if digest matches, otherwise pulls the image. |
| `Never` |  | The kubelet does not try fetching the image. Startup fails if the image is not already present locally. |
| `IfNotPresent` |  | The image is pulled only if it is not already present locally. |

#### `--total-workers` `<int>`

Total number of workers, distributed across pods based on runtime.workersPerPod (default 10). E.g., --total-workers 50 = 5 pods × 10 workers. A total at or below runtime.workersPerPod runs on a single pod. Above it, a JobSet cannot express a partial final pod, so a total that is not a multiple of runtime.workersPerPod is rejected: --total-workers 25 is an error, use 20 or 30.
<br/>_Constraints: > 0_
<br/>_Default: `10`_

#### `--ttl-seconds` `<int>`

Seconds to keep pods after completion (None to disable TTL).
<br/>_Constraints: ≥ 0_
<br/>_Default: `300`_

### Kubernetes Node Placement

#### `--node-selector` `<list>`

CLI-only node selector labels (JSON object or repeated key=value).

#### `--tolerations` `<list>`

Pod tolerations as JSON object/array or repeated JSON values.

### Kubernetes Scheduling

#### `--queue-name` `<str>`

Kueue LocalQueue name for gang-scheduling. When set, the JobSet is submitted to Kueue for quota-managed admission.

#### `--priority-class` `<str>`

Kueue WorkloadPriorityClass name for scheduling priority.

### Kubernetes Metadata

#### `--annotations` `<str>`

Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE).

#### `--labels` `<str>`

Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE).

### Kubernetes Secrets

#### `--image-pull-secrets` `<list>`

Image pull secret names.

#### `--env-vars` `<str>`

Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value).

#### `--env-from-secrets` `<str>`

Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key).

#### `--secret-mounts` `<list>`

Secret volume mounts as JSON object/array or repeated JSON values.

#### `--service-account` `<str>`

Service account name for pods.

### Parameters

#### `--trials` `<int>`

Multi-run runs per sweep cell; overrides multiRun.numRuns / multi_run.num_runs in the YAML.

#### `--cooldown` `<float>`

Cooldown seconds between multi-run trials (overrides YAML).
<br/>_Default: `0.0`_

#### `--min-runs` `<int>`

Minimum runs before convergence is checked (default 3).
<br/>_Default: `3`_

#### `--max-runs` `<int>`

Hard cap on runs even if not converged. Defaults to --trials when given, else the YAML multiRun.numRuns, else 10.

#### `-d`, `--detach`, `--no-detach`

Exit after submitting (don't tail). v1 always behaves as detach=True.

#### `--dry-run`

Print the AIPerfSweep CR as JSON without submitting it.
<br/>_Flag (no value required)_

<hr/>

## `aiperf kube generate`

Generate Kubernetes YAML manifests

### Endpoint

#### `-m`, `--model-names`, `--model` `<list>`

Model name(s) to be benchmarked. Can be a comma-separated list or a single model name.

#### `--model-selection-strategy` `<str>`

When multiple models are specified, this is how a specific model should be assigned to a prompt. round_robin: nth prompt in the list gets assigned to n-mod len(models). random: assignment is uniformly random.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `round_robin` | _default_ | Cycle through models in order. The nth prompt is assigned to model at index (n mod number_of_models). |
| `random` |  | Randomly select a model for each prompt using uniform distribution. |
| `weighted` |  | Select a model with probability proportional to a per-model weight. |

#### `--custom-endpoint`, `--endpoint` `<str>`

Set a custom API endpoint path (e.g., `/v1/custom`, `/my-api/chat`). By default, endpoints follow OpenAI-compatible paths like `/v1/chat/completions`. Use this option to override the default path for non-standard API implementations.

#### `--endpoint-type` `<str>`

The API endpoint type to benchmark. Determines request/response format and supported features. Common types: `chat` (multi-modal conversations), `embeddings` (vector generation), `completions` (text completion). See enum documentation for all supported endpoint types.
<br/>_Choices: [`audio_transcription`, `chat`, `cohere_rankings`, `completions`, `responses`, `messages`, `chat_embeddings`, `embeddings`, `hf_tei_rankings`, `huggingface_generate`, `image_generation`, `image_edit`, `video_generation`, `image_retrieval`, `nim_embeddings`, `nim_rankings`, `solido_rag`, `raw`, `template`]_
<br/>_Default: `chat`_

#### `--streaming`

Enable streaming responses. When enabled, the server streams tokens incrementally as they are generated. Automatically disabled if the selected endpoint type does not support streaming. Enables measurement of time-to-first-token (TTFT) and inter-token latency (ITL) metrics.
<br/>_Flag (no value required)_

#### `--allow-empty-content`

Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.
<br/>_Flag (no value required)_

#### `-u`, `--url` `<list>`

Base URL(s) of the API server(s) to benchmark. Multiple URLs can be specified for load balancing across multiple instances (e.g., `--url http://server1:8000 --url http://server2:8000`). The endpoint path is automatically appended based on `--endpoint-type` (e.g., `/v1/chat/completions` for `chat`). URLs that do not include a scheme (no `://`) have `http://` prepended automatically.
<br/>_Constraints: min: 1_
<br/>_Default: `['http://localhost:8000']`_

#### `--url-strategy` `<str>`

Strategy for selecting URLs when multiple `--url` values are provided. 'round_robin' (default): distribute requests evenly across URLs in sequential order.
<br/>_Choices: [`round_robin`]_
<br/>_Default: `round_robin`_

#### `--url-header` `<list>`

HTTP header to send only to one `--url` target, as `INDEX:Header:Value`, where `INDEX` is the 0-based position of the URL in the `--url` list. Can be specified multiple times. Global `--header` values still apply to every target; on a name clash (case-insensitive) the per-URL value wins. Repeated identical URLs stay distinct targets, so `--url http://localhost:8000 --url http://localhost:8000 --url-header 0:X-data-parallel-rank:0 --url-header 1:X-data-parallel-rank:1` pins each round-robin target to a vLLM data-parallel rank. Values are sent as given (never coerced). Credential-bearing header names are rejected here; pass credentials with `--header` or `--api-key`.

#### `--request-timeout-seconds` `<float>`

Maximum time in seconds to wait for each HTTP request to complete, including connection establishment, request transmission, and response receipt. Applies to both streaming and non-streaming requests. Requests exceeding this timeout are cancelled and recorded as failures.
<br/>_Constraints: > 0_
<br/>_Default: `21600`_

#### `--wait-for-model-timeout` `<float>`

Seconds to wait for endpoint readiness before benchmarking (0 = skip). Sends a real inference request to verify the model is loaded and can generate output.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--wait-for-model-mode` `<str>`

How readiness probes the endpoint: 'models' checks /v1/models, 'inference' sends a canned one-token inference request, and 'both' runs the models check before inference.
<br/>_Default: `inference`_

#### `--wait-for-model-interval` `<float>`

Seconds between endpoint readiness probe attempts.
<br/>_Constraints: > 0.0_
<br/>_Default: `5.0`_

#### `--reset-kv-cache`

Enable once-per-cell KV-cache reset via POST to the endpoint.
<br/>_Flag (no value required)_

#### `--reset-kv-cache-timeout-seconds` `<float>`

Timeout seconds for reset_kv_cache control requests.
<br/>_Constraints: > 0_

#### `--reset-kv-cache-path` `<str>`

Relative path for reset_kv_cache (default /reset_prefix_cache).

#### `--server-profiler`

Enable server profiler start/stop around profiling phases.
<br/>_Flag (no value required)_

#### `--server-profiler-url` `<list>`

Profiler control server URL(s), separate from inference URLs. Repeat for multiple servers. Defaults to the inference endpoint origins.
<br/>_Constraints: min: 1_

#### `--server-profiler-start-body` `<str>`

JSON object sent with profiler start requests, such as '{"num_steps":20,"output_dir":"/tmp/profiles"}'. Defaults to an empty request body.

#### `--server-profiler-timeout-seconds` `<float>`

Timeout seconds for server_profiler control requests.
<br/>_Constraints: > 0_

#### `--server-profiler-start-path` `<str>`

Relative path for profiler start (default /start_profile).

#### `--server-profiler-stop-path` `<str>`

Relative path for profiler stop (default /stop_profile).

#### `--api-key` `<str>`

API authentication key for the endpoint. When provided, automatically included in request headers as `Authorization: Bearer <api_key>`.

#### `--transport`, `--transport-type` `<str>`

Transport protocol to use for API requests. If not specified, auto-detected from the URL scheme (`http`/`https` -> `TransportType.HTTP`). `http` uses aiohttp with connection pooling, TCP optimization, and Server-Sent Events (SSE) for streaming. `sagemaker` invokes AWS SageMaker Runtime and is normally derived from `--sagemaker-endpoint-name` rather than set here. Explicit override rarely needed.
<br/>_Choices: [`http`, `sagemaker`]_

#### `--aws-region` `<str>`

AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4`.

#### `--aws-profile` `<str>`

Named AWS credentials profile. Unset uses botocore's default credential chain (environment variables, EC2/ECS instance role, `~/.aws/credentials` default profile).

#### `--auth-type` `<str>`

Request signing method for authentication. When set, the selected `request_signer` plugin signs every HTTP request. Replaces Bearer token auth (`--api-key` is ignored when `--auth-type` is set).
<br/>_Choices: [`sigv4`]_

#### `--aws-service` `<str>`

SigV4 signing name -- the credential scope the signature is bound to (e.g. `execute-api`, `sagemaker`, `bedrock`). This is the service's *signing name*, which is not always its API id: the `sagemaker-runtime` API signs as `sagemaker`, and `bedrock-runtime` signs as `bedrock`. Required when `--auth-type sigv4`, unless the selected transport declares which AWS API it speaks -- then the scope is resolved from botocore's own service model and this flag is only an override.

#### `--sagemaker-endpoint-name` `<str>`

Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.

#### `--sagemaker-target-model` `<str>`

SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.

#### `--sagemaker-inference-component-name` `<str>`

SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.

#### `--sagemaker-target-variant` `<str>`

SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.

#### `--use-legacy-max-tokens`

Use the legacy 'max_tokens' field instead of 'max_completion_tokens' in request payloads. The OpenAI API now prefers 'max_completion_tokens', but some older APIs or implementations may require 'max_tokens'.
<br/>_Flag (no value required)_

#### `--use-server-token-count`

Use server-reported token counts from API usage fields instead of client-side tokenization. When enabled, tokenizers are still loaded (needed for dataset generation) but tokenizer.encode() is not called for computing metrics. Token count fields will be None if the server does not provide usage information. For OpenAI-compatible streaming endpoints (chat/completions), stream_options.include_usage is automatically configured when this flag is enabled.
<br/>_Flag (no value required)_

#### `--per-chunk-usage`

Request per-chunk token usage on streaming responses by setting stream_options.continuous_usage_stats, so the server reports cumulative usage on every chunk instead of only the final one. This lets inter-token latency subtract the first content chunk's real token count (fixing TPS/user inflation when a server bundles multiple tokens into the first streamed chunk). Requires a server that supports continuous_usage_stats (e.g. vLLM, TRT-LLM); strict OpenAI rejects it. Requires --use-server-token-count.
<br/>_Flag (no value required)_

#### `--connection-reuse-strategy` `<str>`

Transport connection reuse strategy. 'pooled' (default): connections are pooled and reused across all requests. 'never': new connection for each request, closed after response. 'sticky-user-sessions': connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `pooled` | _default_ | Connections are pooled and reused across all requests |
| `never` |  | New connection for each request, closed after response |
| `sticky-user-sessions` |  | Connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing) |

#### `--download-video-content`

For video generation endpoints, download the video content after generation completes. When enabled, request latency includes the video download time. When disabled (default), only generation time is measured.
<br/>_Flag (no value required)_

#### `--request-content-type` `<str>`

Content type for request body serialization. By default, requests are sent as 'application/json'. Set to 'multipart/form-data' for servers that require form-encoded requests (e.g., vLLM video generation endpoints).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `application/json` |  | Standard JSON encoding. Default for all endpoints. |
| `multipart/form-data` |  | Multipart form encoding. Required by some video generation servers (e.g., vLLM). |

#### `--session-header` `<str>`

HTTP header name used to carry the per-session affinity identifier. When set, replaces the default `X-Correlation-ID` header with the provided name (e.g., `--session-header X-Session-ID`).

#### `--uuid-and-strip`

Enable AIPerf-managed image stripping for vLLM's multimodal processor cache. Dataset-authored image UUIDs, including UUID-only cache references, always pass through on the chat endpoint; this flag only strips repeated content after AIPerf observes it in the same session. Automatic stripping supports only single_turn datasets with session_id-grouped rows; multi_turn is rejected. The server cache must cover the working set, and requests in a session must reach a replica that retains earlier UUIDs.
<br/>_Flag (no value required)_

### Tokenizer

#### `--tokenizer` `<str>`

HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses. Accepts model names (e.g., `meta-llama/Llama-2-7b-hf`), filesystem paths to tokenizer files, or `builtin` for a zero-network-access tokenizer backed by tiktoken (o200k_base encoding). If not specified, defaults to the value of `--model-names`. If `--tokenizer` is not set and the model name looks like an obvious placeholder (e.g. `mock-model`, `test-model`, `fake-model`), AIPerf substitutes `builtin` automatically and emits a warning. Essential for accurate token-based metrics (input/output token counts, token throughput).

#### `--tokenizer-revision` `<str>`

Specific tokenizer version to load from HuggingFace Hub. Can be a branch name (e.g., `main`), tag name (e.g., `v1.0`), or full commit hash. Ensures reproducible tokenization across runs by pinning to a specific version. Defaults to `main` branch if not specified.
<br/>_Default: `main`_

#### `--tokenizer-trust-remote-code`

Allow execution of custom Python code from HuggingFace Hub tokenizer repositories. Required for tokenizers with custom implementations not in the standard `transformers` library. **Security Warning**: Only enable for trusted repositories, as this executes arbitrary code. Unnecessary for standard tokenizers.
<br/>_Flag (no value required)_

#### `--apply-chat-template`

Apply the HuggingFace tokenizer's chat template when counting input tokens. When enabled: synthetic ISL is compensated for chat-template wrapping (BOS, role headers, EOT, generation-prompt suffix) and the record processor reports ISL using `apply_chat_template(tokenize=True, add_generation_prompt=True)` for chat-shape payloads. When disabled (default), both paths use bare-text encoding, so reported ISL matches the prompt content the user asked for and ignores template overhead. Requires an HF tokenizer with a chat template configured; no-ops on tiktoken / un-templated models.
<br/>_Flag (no value required)_

### Input

#### `--extra-inputs` `<list>`

Additional input parameters to include in every API request payload. Specify as `key:value` pairs (e.g., `--extra-inputs temperature:0.7 top_p:0.9`) or as JSON string (e.g., `'{"temperature": 0.7}'`). These parameters are merged with request-specific inputs and sent directly to the endpoint API.

#### `-H`, `--header` `<list>`

Custom HTTP headers to include with every request. Specify as `Header:Value` pairs (e.g., `--header X-Custom-Header:value`) or as JSON string. Can be specified multiple times. Useful for custom authentication, tracking, or API-specific requirements. Combined with auto-generated headers (e.g., `Authorization` from `--api-key`).

#### `--input-file` `<str>`

Path to file or directory containing benchmark dataset, or a remote reference (`hf://<org>/<repo>[@<rev>][/<path>]`, `s3://<bucket>/<key>`, `https://...`) downloaded into a local cache before the run. Required when using `--custom-dataset-type`. Supported formats depend on dataset type: JSONL for `single_turn`/`multi_turn`, JSONL for `mooncake_trace`/`bailian_trace` (timestamped traces), Parquet for `baseten_trace`, directories for `random_pool`. File is parsed according to `--custom-dataset-type` specification.

#### `--public-dataset` `<str>`

Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`). AIPerf automatically downloads and parses these datasets. Mutually exclusive with `--custom-dataset-type`. Run `aiperf plugins public_dataset_loader` to list available datasets. Use `--hf-subset` to override the HuggingFace subset/config for HF-backed datasets.
<br/>_Choices: [`exgentic_v2`, `exgentic`, `sharegpt`, `aimo`, `mmstar`, `mmvu`, `vision_arena`, `llava_onevision`, `aimo_aime`, `aimo_numina_cot`, `aimo_numina_1_5`, `spec_bench`, `spec_al_gsm8k`, `spec_al_math500`, `spec_al_humaneval`, `spec_al_mbpp`, `spec_al_mtbench`, `instruct_coder`, `blazedit_5k`, `blazedit_10k`, `librispeech`, `voxpopuli`, `gigaspeech`, `ami`, `spgispeech`, `semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents`, `semianalysis_cc_traces_weka_with_subagents`, `semianalysis_cc_traces_weka_with_subagents_256k`, `semianalysis_cc_traces_weka_with_subagents_060226`, `semianalysis_cc_traces_weka_with_subagents_060226_256k`, `semianalysis_cc_traces_weka_with_subagents_060526`, `semianalysis_cc_traces_weka_with_subagents_060526_256k`, `semianalysis_cc_traces_weka_with_subagents_060826`, `semianalysis_cc_traces_weka_with_subagents_060826_256k`, `semianalysis_cc_traces_weka_061326`, `semianalysis_cc_traces_weka_061326_256k`, `semianalysis_cc_traces_weka_061526`, `semianalysis_cc_traces_weka_061526_256k`, `semianalysis_cc_traces_weka_062126`, `semianalysis_cc_traces_weka_062126_256k`, `weka_hf`, `mooncake_hf`, `speed_bench_qualitative`, `speed_bench_coding`, `speed_bench_humanities`, `speed_bench_math`, `speed_bench_multilingual`, `speed_bench_qa`, `speed_bench_rag`, `speed_bench_reasoning`, `speed_bench_roleplay`, `speed_bench_stem`, `speed_bench_summarization`, `speed_bench_writing`, `speed_bench_throughput_1k`, `speed_bench_throughput_1k_low_entropy`, `speed_bench_throughput_1k_mixed`, `speed_bench_throughput_1k_high_entropy`, `speed_bench_throughput_2k`, `speed_bench_throughput_2k_low_entropy`, `speed_bench_throughput_2k_mixed`, `speed_bench_throughput_2k_high_entropy`, `speed_bench_throughput_8k`, `speed_bench_throughput_8k_low_entropy`, `speed_bench_throughput_8k_mixed`, `speed_bench_throughput_8k_high_entropy`, `speed_bench_throughput_16k`, `speed_bench_throughput_16k_low_entropy`, `speed_bench_throughput_16k_mixed`, `speed_bench_throughput_16k_high_entropy`, `speed_bench_throughput_32k`, `speed_bench_throughput_32k_low_entropy`, `speed_bench_throughput_32k_mixed`, `speed_bench_throughput_32k_high_entropy`, `speed_bench_throughput_100k`, `speed_bench_throughput_100k_low_entropy`, `speed_bench_throughput_100k_mixed`, `speed_bench_throughput_100k_high_entropy`, `h_cua_perf`]_

#### `--hf-subset` `<str>`

HuggingFace dataset subset/config name to override the plugin default (e.g. `sharegpt4o`). Only applies when using `--public-dataset` with a HuggingFace-backed loader. Takes priority over the subset defined in the plugin registry.

#### `--hf-mooncake-dataset` `<str>`

HuggingFace repository for the Mooncake trajectory loader. Auto-selects --public-dataset mooncake_hf. Cannot be combined with another public dataset or a custom dataset. With --config, set the repository in YAML.

#### `--hf-mooncake-split` `<str>`

HuggingFace split for mooncake_hf (e.g. train or test). Defaults to test. Only supported by --public-dataset mooncake_hf.

#### `--mooncake-trace-to-hf-mapping` `<list>`

Map a Mooncake trace field to a dotted HuggingFace column path: MOONCAKE_FIELD=HF_COLUMN. Repeat for messages, session_id, tools, output_length, extra, or extra.PARAMETER. Only supported by mooncake_hf. Unmapped fields use canonical column names.

#### `--hf-weka-dataset` `<str>`

HuggingFace dataset repo for the generic Weka loader (e.g. `semianalysisai/cc-traces-weka-061526`). Passing this auto-selects `--public-dataset weka_hf`, so the repo flag works on its own; setting it alongside any other `--public-dataset` or `--custom-dataset-type` is an error. Pinned Weka public dataset aliases keep their registry-defined repo names.

#### `--weka-nested-timestamp-basis` `<str>`

Interpretation of timestamps inside Weka subagent entries. 'absolute' treats them as root-trace timestamps, 'relative' adds the subagent marker timestamp, and 'auto' selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known.
<br/>_Default: `auto`_

#### `--dataset-filter` `<list>`

Dataset-specific filter in key=value form. Repeat for multiple filters. Only supported by public datasets that declare filter support.

#### `--custom-dataset-type` `<str>`

Format specification for custom dataset provided via `--input-file`. Determines parsing logic and expected file structure. Options: `single_turn` (JSONL with single exchanges), `multi_turn` (JSONL with conversation history), `tracelab` (TraceLab agentic-coding corpus, JSONL or gzipped JSONL), `mooncake_trace`/`bailian_trace`/`baseten_trace` (timestamped trace files), `random_pool` (directory of reusable prompts; when using `random_pool`, `--conversation-num` defaults to 100 if not specified; batch sizes > 1 sample each modality independently from a flat pool and do not preserve per-entry associations - use `single_turn` if paired modalities must stay together). Requires `--input-file`. Mutually exclusive with `--public-dataset`.
<br/>_Choices: [`burst_gpt_trace`, `bailian_trace`, `baseten_trace`, `mooncake_trace`, `h_cua_perf`, `raw_payload`, `inputs_json`, `dag_jsonl`, `sagemaker_data_capture`, `multi_turn`, `random_pool`, `single_turn`, `speed_bench_qualitative`, `speed_bench_throughput_1k`, `speed_bench_throughput_2k`, `speed_bench_throughput_8k`, `speed_bench_throughput_16k`, `speed_bench_throughput_32k`, `speed_bench_throughput_100k`, `tracelab`, `weka_trace`]_

#### `--ignore-trace-delays`

Strip per-turn timestamps and inter-turn delays from trace datasets at load time. With this flag, Turn.timestamp and Turn.delay are emitted as None so concurrency / request-rate timing modes dispatch turns back-to-back instead of reproducing the recorded user think-time gaps. No effect under `--fixed-schedule` (timestamps drive that mode before they could be ignored -- combine with `--no-fixed-schedule` if you want both behaviors).
<br/>_Flag (no value required)_

#### `--use-think-time-only`

For weka_trace inputs, emit Turn.delay using only the recorded per-request `think_time` (client-side delay before each request) instead of the full `t_curr - t_prev` inter-request delta. Compresses replay wall time against zero-latency mocks because the recorded `api_time` portion of each gap is dropped. Mirrors kv-cache-tester's default `--timing-strategy think-only`. Falls back to the full delta for turns whose recorded `think_time` is null. Mutually exclusive with `--ignore-trace-delays`. No effect on non-weka trace loaders. Under fixed-schedule replay the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace it therefore suppresses fixed-schedule auto-promotion, and passing an explicit --fixed-schedule alongside it wins and the flag is ignored.
<br/>_Flag (no value required)_

#### `--max-context-length` `<int>`

Maximum peak prompt+output context length (tokens) per Weka root trace. Weka loaders (--custom-dataset-type weka_trace or a weka --public-dataset) drop whole traces whose *recorded* peak exceeds this ceiling at load time (filter-then-cap before --num-dataset-entries). Not a DatasetManager tokenize filter; rejected for non-Weka formats.
<br/>_Constraints: ≥ 1_

#### `--dataset-sampling-strategy` `<str>`

Strategy for selecting entries from dataset during benchmarking. `sequential`: Iterate through dataset in order, wrapping to start after end. `random`: Randomly sample with replacement (entries may repeat before all are used). `shuffle`: Shuffle dataset and iterate without replacement, re-shuffling after exhaustion. Default behavior depends on dataset type (e.g., `sequential` for traces, `shuffle` for synthetic).
<br/>_Choices: [`random`, `sequential`, `shuffle`]_

#### `--allow-dataset-wrap`, `--no-allow-dataset-wrap`

Allow weka/agentic replay to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool. Defaults to False: over-subscription fails unless wrapping is explicitly enabled or an active --cache-bust target already keeps repeated-trace traffic distinct.

#### `--random-seed` `<int>`

Random seed for deterministic data generation. When set, makes synthetic prompts, sampling, delays, and other random operations reproducible across runs. Essential for A/B testing and debugging. Uses system entropy if not specified. Initialized globally at config creation.
<br/>_Constraints: ≥ 0_

#### `--trace-session-sample-ratio` `<float>`

Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set. Only supported by the baseten_trace loader.
<br/>_Constraints: > 0.0, ≤ 1.0_

#### `-f`, `--config` `<str>`

Path to a YAML configuration file. CLI flags override values from the config file. A flag that cannot be applied on top of a config file is rejected by name rather than ignored, so a run never silently differs from what was asked for.

### Fixed Schedule

#### `--fixed-schedule`

Run requests according to timestamps specified in the input dataset. When enabled, AIPerf replays the exact timing pattern from the dataset. This mode is automatically enabled for trace datasets.
<br/>_Flag (no value required)_

#### `--no-fixed-schedule`

Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps. By default a trace input (e.g. mooncake_trace) with timestamps in the first record auto-promotes the profiling phase to fixed_schedule; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. --ignore-trace-delays and --use-think-time-only also suppress promotion, because both say the recorded timeline should not be replayed. Pass --no-fixed-schedule to keep the user-selected timing mode (e.g. concurrency, request_rate) and ignore the trace timestamps.

#### `--fixed-schedule-auto-offset`

Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0. When enabled, benchmark starts immediately with the timing pattern preserved. When disabled, timestamps are used as absolute offsets from benchmark start. Mutually exclusive with `--fixed-schedule-start-offset`.
<br/>_Flag (no value required)_

#### `--fixed-schedule-start-offset` `<int>`

Start offset in milliseconds for fixed schedule replay. Skips all requests before this timestamp, allowing benchmark to start from a specific point in the trace. Requests at exactly the start offset are included. Useful for analyzing specific time windows. Mutually exclusive with `--fixed-schedule-auto-offset`. Must be ≤ `--fixed-schedule-end-offset` if both specified.
<br/>_Constraints: ≥ 0_

#### `--fixed-schedule-end-offset` `<int>`

End offset in milliseconds for fixed schedule replay. Stops issuing requests after this timestamp, allowing benchmark of specific trace subsets. Requests at exactly the end offset are included. Defaults to last timestamp in dataset. Must be ≥ `--fixed-schedule-start-offset` if both specified.
<br/>_Constraints: ≥ 0_

### Goodput

#### `--goodput` `<str>`

Specify service level objectives (SLOs) for goodput as space-separated 'KEY:VALUE' pairs, where KEY is a metric tag and VALUE is a number in the metric's display unit (falls back to its base unit if no display unit is defined). Examples: 'request_latency:250' (ms), 'inter_token_latency:10' (ms), `output_token_throughput_per_user:600` (tokens/s). Only metrics applicable to the current endpoint/config are considered. For more context on the definition of goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 and the blog: https://hao-ai-lab.github.io/blogs/distserve.

### Conversation Input

#### `--conversation-num`, `--num-conversations`, `--num-sessions` `<str>`

The total number of unique conversations to generate. Each conversation represents a single request session between client and server. Supported on synthetic mode and the custom random_pool dataset. The number of conversations will be used to determine the number of entries in both the custom random_pool and synthetic datasets and will be reused until benchmarking is complete. Pass a comma-separated list (e.g. `--num-conversations 50,100,200`) to sweep over session-bounded run lengths; the converter promotes the list to a sweep on phases.profiling.sessions before AIPerfConfig validation. The synthetic dataset pool is sized to max(list) so every variation has its full unique-session set.

#### `--num-dataset-entries`, `--num-prompts` `<int>`

Total number of unique entries to generate for the dataset. Each entry represents one user message that can be used as a turn in conversations. Entries are reused across conversations and turns according to `--dataset-sampling-strategy`. Higher values provide more diversity.
<br/>_Constraints: ≥ 1_
<br/>_Default: `100`_

#### `--conversation-turn-mean`, `--session-turns-mean` `<int>`

Mean number of request-response turns per conversation. Each turn consists of a user message and model response. Turn counts follow normal distribution around this mean (±`--conversation-turn-stddev`). Set to 1 for single-turn interactions. Multi-turn conversations enable testing of context retention and conversation history handling. Pass a comma-separated list (e.g. `--conversation-turn-mean 1,3,8`) to sweep over multiple turn-mean values; the converter promotes the list to a sweep on datasets.main.turns.mean before AIPerfConfig validation.
<br/>_Default: `1`_

#### `--conversation-turn-stddev`, `--session-turns-stddev` `<int>`

Standard deviation for number of turns per conversation. Creates variability in conversation lengths, simulating diverse interaction patterns (quick questions vs. extended dialogues). Turn counts follow normal distribution. Set to 0 for uniform conversation lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--conversation-turn-delay-mean`, `--session-turn-delay-mean` `<float>`

Mean parameter in milliseconds for the normal distribution of delays between consecutive turns. Simulates user think time between receiving a response and sending the next message. Negative draws are resampled. Only applies to multi-turn conversations (`--conversation-turn-mean` > 1). Set both this value and `--conversation-turn-delay-stddev` to 0 for back-to-back turns. With positive stddev, a mean of 0 still produces positive delays.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-stddev`, `--session-turn-delay-stddev` `<float>`

Standard deviation for turn delays in milliseconds. Creates variability in user think time between conversation turns. Delays follow normal distribution. Set to 0 for deterministic delays. Models realistic human interaction patterns with variable response times.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-ratio`, `--session-delay-ratio` `<float>`

Multiplier for scaling all turn delays within conversations. Applied after mean/stddev calculation: `actual_delay = calculated_delay × ratio`. Use to proportionally adjust timing without changing distribution shape. Values &lt; 1 speed up conversations, > 1 slow them down. Set to 0 to eliminate delays entirely.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1.0`_

#### `--inter-turn-delay-cap-seconds` `<float>`

Clamp per-turn replay delays to at most this many seconds; ``None`` disables the cap. Honored by the DAG JSONL loader and the baseten_trace loader's closed-loop think-times; the clamp count is reported at end of load. Maps to FileDataset ``inter_turn_delay_cap_seconds``.
<br/>_Constraints: ≥ 0.0_

#### `--end-conversation-on-truncation`, `--no-end-conversation-on-truncation`

End a multi-turn conversation after any turn the server truncated at the output-token cap (`finish_reason=length`, Anthropic `stop_reason=max_tokens`, or an incomplete Responses API reply) and skip its remaining turns. The truncated turn is still measured. Follow-up prompts assume a complete prior answer, so sending them after a cut-off reply measures off-distribution generations. Default: on for SPEED-Bench qualitative datasets (public `speed_bench_qualitative` and `speed_bench_<category>`, custom `speed_bench_qualitative`) and `spec_al_mtbench`, off otherwise. Counts of ended conversations and skipped turns (per conversation session) are logged and written to `profile_export_aiperf.json`. Conflicts with `--extra-inputs ignore_eos:true`, which truncates every turn. Rejected at startup for DAG datasets and agentic replay. Maps to the dataset's ``end_conversation_on_truncation``.

#### `--max-idle-gap-cap-seconds` `<float>`

Collapse idle gaps between consecutive requests (across all sessions) to at most this many seconds, so a sparse or session-sampled trace does not replay dead air; ``None`` disables the cap. The cap is in replay wall-clock seconds, applied after --replay-speedup compression, so it bounds actual benchmark idle time regardless of speedup. Only supported by the baseten_trace loader. Maps to FileDataset ``max_idle_gap_cap_seconds``.
<br/>_Constraints: > 0.0_

#### `--replay-speedup` `<float>`

Trace replay wall-clock compression (10 = 10x faster than recorded): divides normalized timestamps and inter-turn delays; ``None`` = real time. Unlike synthesis speedup_ratio, hash_ids stay untouched (KV-cache fidelity). Only supported by the baseten_trace loader. Maps to FileDataset ``replay_speedup``.
<br/>_Constraints: > 0.0_

#### `--open-loop-replay`, `--no-open-loop-replay`

Open-loop replay (the default): each session starts at its absolute, speedup-scaled recorded timestamp; continuation turns fire at max(recorded timestamp, prior-turn completion). Pass `--no-open-loop-replay` for closed-loop back-pressure: continuation turns fire a think-time (recorded start-to-start gap minus recorded e2e duration) after the prior turn completes, keeping sessions causally ordered when replayed service times differ from recorded (e.g. A/A comparisons). Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_replay``.
<br/>_Default: `True`_

#### `--open-loop-strict`

In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics. Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_strict``.
<br/>_Flag (no value required)_

#### `--omit-kv-hints`

Drop recorded KV-cache hints (``hash_ids``, ``block_size``) from replayed request bodies, for strict frontends that reject unknown parameters. Only honored by the baseten_trace loader. Maps to FileDataset ``omit_kv_hints``.
<br/>_Flag (no value required)_

#### `--force-min-tokens`, `--no-force-min-tokens`

Pin ``min_tokens`` to the recorded output length so replayed generations match recorded lengths; pass `--no-force-min-tokens` to let EOS end generations naturally (some servers reject ``min_tokens``). Only honored by the baseten_trace loader. Maps to FileDataset ``force_min_tokens``.
<br/>_Default: `True`_

### Prompt

#### `-b`, `--prompt-batch-size`, `--batch-size-text`, `--batch-size` `<int>`

Number of text inputs to include in each request for batch processing endpoints. Supported by `embeddings` and `rankings` endpoint types where models can process multiple inputs simultaneously for efficiency. Set to 1 for single-input requests. Not applicable to `chat` or `completions` endpoints.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--prompt-corpus` `<str>`

Source corpus for synthetic prompt text generation. 'sonnet' uses Shakespeare sonnets. 'coding' uses realistic coding content (code, bash output, JSON, error tracebacks, git diffs). Honored only for synthesized content (synthetic datasets and count/hash-id trace loaders); verbatim formats ignore it. When unset, the active dataset loader's default applies (most loaders default to 'sonnet'; agentic-coding loaders such as weka_trace default to 'coding').

**Choices:**

| | | |
|-------|:-------:|-------------|
| `sonnet` |  | Shakespeare sonnets (default). Classic prose for filler text. |
| `coding` |  | Realistic coding content: code, bash output, JSON, error tracebacks, git diffs. |
| `random` |  | Random tokens drawn from the full tokenizer vocabulary minus special tokens. Matches vLLM bench's RandomDataset token-generation strategy. |

### Cache Bust

#### `--cache-bust` `<str>`

Where (and how) to inject a cache-bust marker. Two families: (1) RID targets (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix) — inject a per-trajectory unique SHA-256 digest marker that is identical across warmup and profiling, so warmup KV-cache work transfers to profiling while preventing cross-trajectory cache sharing. Prefix variants prepend at token 0; suffix variants append after existing content. (2) Warmup-isolation targets (warmup_isolation_system, warmup_isolation_first_turn) — inject a constant '[warmup]' marker only during the WARMUP phase; profiling sees no marker (fully cold start or system-pre-warmed). Incompatible with agentic_replay timing mode. 'none' disables the feature (default). See [cache-bust.md](reference/cache-bust.md) for detailed semantics, trade-offs, and examples.
<br/>_Choices: [`none`, `system_prefix`, `system_suffix`, `first_turn_prefix`, `first_turn_suffix`, `warmup_isolation_system`, `warmup_isolation_first_turn`]_
<br/>_Default: `none`_

#### `--cache-bust-media-uuids`

Append the trajectory's RID digest to every media `uuid`, so a replay cannot hit vLLM's multimodal cache entries from an earlier play. Requires a RID --cache-bust target and --endpoint-type chat. See [cache-bust.md](reference/cache-bust.md).
<br/>_Flag (no value required)_

### Prefix Prompt

#### `--system-prompt` `<str>`

Verbatim system prompt text, identical across every conversation. Sent as a system-role message ahead of all turns. Works with both synthetic and file/public datasets; when the dataset already carries its own system message, this text is prepended to it. Tokens are additive: `--isl` continues to size the generated user prompt only. Mutually exclusive with `--system-prompt-file`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--system-prompt-file` `<str>`

Path to a UTF-8 text file holding the verbatim system prompt. Preferred over `--system-prompt` for real production prompts, which are long enough that shell quoting mangles them. Read once at startup, so a missing or unreadable file fails immediately rather than mid-run. Mutually exclusive with `--system-prompt`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--prompt-prefix-pool-size`, `--prefix-prompt-pool-size`, `--num-prefix-prompts` `<int>`

Number of distinct prefix prompts to generate for K-V cache testing. Each prefix is prepended to user prompts, simulating cached context scenarios. Prefixes randomly selected from pool per request. Set to 0 to disable prefix prompts. Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--prompt-prefix-length`, `--prefix-prompt-length` `<int>`

The number of tokens in each prefix prompt. This is only used if `--num-prefix-prompts` is greater than zero. Note that due to the prefix and user prompts being concatenated, the number of tokens in the final prompt may be off by one.Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--shared-system-prompt-length` `<int>`

Length of shared system prompt in tokens. This prompt is identical across all sessions and appears as a system message. Mutually exclusive with `--prefix-prompt-length`/`--prefix-prompt-pool-size`.
<br/>_Constraints: ≥ 1_

#### `--user-context-prompt-length` `<int>`

Length of per-session user context prompt in tokens. Each dataset entry gets a unique user context prompt. Requires --num-dataset-entries to be specified. Mutually exclusive with --prefix-prompt-length/--prefix-prompt-pool-size.
<br/>_Constraints: ≥ 1_

### Input Sequence Length (ISL)

#### `--prompt-input-tokens-mean`, `--synthetic-input-tokens-mean`, `--isl` `<int>`

Mean number of tokens for synthetically generated input prompts. AIPerf generates prompts with lengths following a normal distribution around this mean (±`--prompt-input-tokens-stddev`). Applies only to synthetic datasets, not custom or public datasets. Pass a comma-separated list (e.g. `--isl 128,512,2048`) to sweep over multiple input lengths; the converter promotes the list to a sweep on datasets.main.prompts.isl.mean before AIPerfConfig validation.
<br/>_Default: `550`_

#### `--prompt-input-tokens-stddev`, `--synthetic-input-tokens-stddev`, `--isl-stddev` `<float>`

Standard deviation for synthetic input prompt token lengths. Creates variability in prompt sizes when > 0, simulating realistic workloads with mixed request sizes. Lengths follow normal distribution. Set to 0 for uniform prompt lengths. Applies only to synthetic data generation. Pass a comma-separated list (e.g. `--isl-stddev 10,50,200`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode `--isl` sweep to model realistic small/medium/large traffic shapes.
<br/>_Default: `0.0`_

#### `--prompt-input-tokens-block-size`, `--synthetic-input-tokens-block-size`, `--isl-block-size` `<int>`

Token block size for hash-based prompt synthesis when dataset entries carry `hash_ids`: each `hash_id` maps to a cached block of `block_size` tokens, enabling simulation of KV-cache sharing patterns from production workloads. The total prompt length equals `(num_hash_ids - 1) * block_size + final_block_size`. With `--input-file` this overrides the trace loader's `default_block_size` plugin metadata (16 for `bailian_trace`, 512 for `mooncake_trace`) for loaders that reconstruct prompts from `hash_ids`; it has no effect on `baseten_trace`, which replays literal recorded prompts. Set it when a trace was recorded at a block size different from its loader default (e.g. a Mooncake-format trace recorded at 16).
<br/>_Constraints: ≥ 1_

#### `--seq-dist`, `--sequence-distribution` `<str>`

Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation. Format: `ISL,OSL:prob;ISL,OSL:prob` (semicolons separate pairs, probabilities are percentages 0-100 that must sum to 100). Supports optional stddev: `ISL|stddev,OSL|stddev:prob`. Examples: `128,64:25;512,128:50;1024,256:25` or with variance: `256|10,128|5:40;512|20,256|10:60`. Also supports bracket `[(256,128):40,(512,256):60]` and JSON formats.

#### `--random-range-ratio` `<str>`

Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means. The window is computed from `--random-corpus-style` (defaults to `vllm`): vllm style → `[floor(mean*(1-r)), ceil(mean*(1+r))]` (symmetric); sglang style → `[max(1, int(mean*r)), mean]` (lower-bounded). Accepts a single float applied to both ISL and OSL. The JSON object form `{"input": 0.3, "output": 0.5}` for independent values is accepted only under vllm style; sglang style applies one ratio to both and requires a plain float. Requires both `--isl` and `--osl` to be set explicitly — there is no default mean for either. Mutually exclusive with `--seq-dist`. Under vllm style with a tokenizer configured, the ISL mean is automatically reduced by `tokenizer.num_special_tokens_to_add(pair=False)` so `--isl` represents total server-side input tokens, matching `vllm bench serve` semantics; sglang style applies no such adjustment.

#### `--random-corpus-style` `<str>`

Benchmark style for RANDOM corpus generation. Controls range ratio formula, token pool composition, and other per-tool behaviors. `vllm` (default) mirrors `vllm bench serve`: symmetric range window, non-special token pool (special tokens excluded). `sglang` mirrors `sglang.benchmark.serving` run with `--dataset-name random-ids`: lower-bounded range window, full `range(vocab_size)` token pool (no exclusion). Applies in two independent places: token-pool selection whenever `--prompt-corpus random` is set (including with no `--random-range-ratio`, where the pool is the only thing the style selects), and the range-window formula, special-token accounting and RNG algorithm whenever `--random-range-ratio` is set — the latter regardless of corpus.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `vllm` | _default_ | vllm bench serve semantics: symmetric window ``[floor(mean*(1-r)), ceil(mean*(1+r))]``. r=0 is fixed at mean; larger r widens the window on both sides. r must be in [0, 1). Special tokens excluded from the sampling pool. BOS subtracted from ISL mean. |
| `sglang` |  | sglang ``benchmark.serving`` semantics under ``--dataset-name random-ids``: lower-bounded window ``[max(1, int(mean*r)), mean]``. r=0 allows full variability [1, mean]; r=1 fixes length at mean. Full vocab_size range used for token sampling (no special-token exclusion). No BOS adjustment. The default ``--dataset-name random`` is a different algorithm upstream (repeat/truncate ShareGPT token ids) and is not what this style mirrors. |

### Output Sequence Length (OSL)

#### `--prompt-output-tokens-mean`, `--output-tokens-mean`, `--osl` `<str>`

Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets. If specified, included in request payload to limit generation length. When not set, model determines output length. Pass a comma-separated list (e.g. `--osl 128,256,512`) to sweep over multiple output lengths; the converter promotes the list to a sweep on datasets.main.prompts.osl.mean before AIPerfConfig validation.

#### `--prompt-output-tokens-stddev`, `--output-tokens-stddev`, `--osl-stddev` `<int>`

Standard deviation for output token length requests. Creates variability in `max_completion_tokens` field across requests, simulating mixed response length requirements. Lengths follow normal distribution. Only applies when `--prompt-output-tokens-mean` is set. Pass a comma-separated list (e.g. `--osl-stddev 5,25,100`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.osl.stddev. Pair with a zip-mode `--osl` sweep to model realistic output-length variance across traffic tiers.
<br/>_Default: `0`_

### Audio Input

#### `--audio-batch-size`, `--batch-size-audio` `<int>`

The number of audio inputs to include in each request. Supported with the `chat` endpoint type for multimodal models.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--audio-length-mean` `<float>`

Mean duration in seconds for synthetically generated audio files. Audio lengths follow a normal distribution around this mean (±`--audio-length-stddev`). Used when `--audio-batch-size` > 0 for multimodal benchmarking. Generated audio is random noise with specified sample rate, bit depth, and format.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-length-stddev` `<float>`

Standard deviation for synthetic audio duration in seconds. Creates variability in audio lengths when > 0, simulating mixed-duration audio inputs. Durations follow normal distribution. Set to 0 for uniform audio lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-format` `<str>`

File format for generated audio files. Supports `wav` (uncompressed PCM, larger files) and `mp3` (compressed, smaller files). Format choice affects file size in multimodal requests but not audio characteristics (sample rate, bit depth, duration).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `wav` | _default_ | WAV format. Uncompressed audio, larger file sizes, best quality. |
| `mp3` |  | MP3 format. Compressed audio, smaller file sizes, good quality. |

#### `--audio-depths` `<list>`

List of audio bit depths in bits to randomly select from when generating audio files. Each audio file is assigned a random depth from this list. Common values: `8` (low quality), `16` (CD quality), `24` (professional), `32` (high-end). Specify multiple values (e.g., `--audio-depths 16 24`) for mixed-quality testing.
<br/>_Constraints: min: 1_
<br/>_Default: `[16]`_

#### `--audio-sample-rates` `<list>`

A list of audio sample rates to randomly select from in kHz. Common sample rates are 16, 44.1, 48, 96, etc.
<br/>_Constraints: min: 1_
<br/>_Default: `[16.0]`_

#### `--audio-num-channels` `<int>`

Number of audio channels for synthetic audio generation. `1` = mono (single channel), `2` = stereo (left/right channels). Stereo doubles file size but simulates realistic audio for models supporting spatial audio processing. Most speech models use mono.
<br/>_Constraints: ≥ 1, ≤ 2_
<br/>_Default: `1`_

### Image Input

#### `--image-width-mean` `<float>`

Mean width in pixels for synthetically generated images. Image widths follow a normal distribution around this mean (±`--image-width-stddev`). Combined with `--image-height-mean` to determine image dimensions and file sizes for multimodal benchmarking.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-width-stddev` `<float>`

Standard deviation for synthetic image widths in pixels. Creates variability in horizontal resolution when > 0, simulating mixed-resolution image inputs. Widths follow normal distribution. Set to 0 for uniform image widths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-mean` `<float>`

Mean height in pixels for synthetically generated images. Image heights follow a normal distribution around this mean (±`--image-height-stddev`). Used when `--image-batch-size` > 0 for multimodal vision benchmarking. Generated images are resized from source images in `assets/source_images` directory.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-stddev` `<float>`

Standard deviation for synthetic image heights in pixels. Creates variability in vertical resolution when > 0, simulating mixed-resolution image inputs. Heights follow normal distribution. Set to 0 for uniform image heights.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-batch-size`, `--batch-size-image` `<int>`

Number of images to include in each multimodal request. Supported with `chat` endpoint type for vision-language models. Each image is generated by randomly sampling and resizing source images from `assets/source_images` directory to specified dimensions. Set to 0 to disable image inputs. Higher batch sizes test multi-image understanding and increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--image-format` `<str>`

Image file format for generated images. Choose `png` for lossless compression (larger files, best quality), `jpeg` for lossy compression (smaller files, good quality), or `random` to randomly select between PNG and JPEG for each image. Format affects file size in multimodal requests and encoding overhead.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `png` | _default_ | PNG format. Lossless compression, larger file sizes, best quality. |
| `jpeg` |  | JPEG format. Lossy compression, smaller file sizes, good for photos. |
| `random` |  | Randomly select PNG or JPEG for each image. |

#### `--image-source` `<str>`

Source image generation mode (default `noise`). `noise` generates random noise images on the fly at the requested dimensions — no files on disk required, and the pool is effectively unbounded so servers cannot dedupe on identical inputs. `assets` indexes images from the built-in `assets/source_images` directory (ships with a small set of 4 images) and lazily loads them at the requested dimensions. A path to a directory indexes images from the given directory (e.g. `--image-source ./source_images`). Note: random-noise images are roughly incompressible, so payload bytes are larger than equivalent natural images.
<br/>_Default: `noise`_

#### `--image-source-sampling` `<str>`

How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`. `random-with-replacement` draws each source image independently; repeats may occur immediately. `shuffle-cycle` draws every source image once per shuffled cycle, reshuffling after exhaustion. `sequential-cycle` walks source images in sorted load order and wraps after exhaustion. For `noise`, only `random-with-replacement` is valid because there is no finite source pool.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `random-with-replacement` | _default_ | Draw each source image independently; repeats may occur immediately. |
| `shuffle-cycle` |  | Draw every source image once per shuffled cycle; reshuffle after exhaustion. |
| `sequential-cycle` |  | Walk source images in sorted load order; wrap after exhaustion. |

### Video Input

#### `--video-batch-size`, `--batch-size-video` `<int>`

Number of video files to include in each multimodal request. Supported with `chat` endpoint type for video understanding models. Each video is generated synthetically with specified duration, FPS, resolution, and codec. Set to 0 to disable video inputs. Higher batch sizes test multi-video understanding and significantly increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--video-duration` `<float>`

Duration in seconds for each synthetically generated video clip. Combined with `--video-fps`, determines total frame count (frames = duration × FPS). Longer durations increase file size and processing time. Typical values: 1-10 seconds for testing. Requires FFmpeg for video generation.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `5.0`_

#### `--video-fps` `<int>`

Frames per second for generated video. Higher FPS creates smoother video but increases frame count and file size. Common values: `4` (minimal motion, recommended for Cosmos models), `24` (cinematic), `30` (standard video), `60` (high frame rate). Total frames = `--video-duration` × FPS.
<br/>_Constraints: ≥ 1_
<br/>_Default: `4`_

#### `--video-width` `<int>`

Video frame width in pixels. Must be specified together with `--video-height` (both or neither). Determines video resolution and file size. Common resolutions: `640×480` (SD), `1280×720` (HD), `1920×1080` (Full HD). If not specified, uses codec/format defaults.
<br/>_Constraints: ≥ 1_

#### `--video-height` `<int>`

Video frame height in pixels. Must be specified together with `--video-width` (both or neither). Combined with width determines aspect ratio and total pixel count per frame. Higher resolution increases processing demands and file size.
<br/>_Constraints: ≥ 1_

#### `--video-synth-type` `<str>`

Algorithm for generating synthetic video content. Different types produce different visual patterns for testing. Options: `moving_shapes` (animated geometric shapes), `grid_clock` (grid with rotating clock hands), `noise` (random pixel frames). Content doesn't affect semantic meaning but may impact encoding efficiency and file size.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `moving_shapes` | _default_ | Generate videos with animated geometric shapes moving across the frame |
| `grid_clock` |  | Generate videos with a grid pattern and frame number overlay for frame-accurate verification |
| `noise` |  | Generate videos with random noise frames |

#### `--video-format` `<str>`

Container format for generated video files. Supports `webm` (VP9, recommended, BSD-licensed) and `mp4` (widely compatible container, VP9 by default). Format choice affects compatibility, file size, and encoding options. `mp4` is the more portable container, but note that the default VP9 video and Opus audio are less widely supported by players than H.264/AAC would be.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `mp4` |  | MP4 container. Widely compatible, good for H.264/H.265 codecs. |
| `webm` | _default_ | WebM container. Open format, optimized for web, good for VP9 codec. |

#### `--video-codec` `<str>`

The video codec to use for encoding. Common options: libvpx-vp9 (CPU, BSD-licensed, default), libvpx (CPU, BSD-licensed, VP8). Any codec the local FFmpeg supports can be used, but the AIPerf container ships a minimal FFmpeg build limited to VP8/VP9 video with Vorbis/Opus audio; codecs such as libx264 or h264_nvenc require an FFmpeg build that includes them.
<br/>_Default: `libvpx-vp9`_

#### `--video-audio-sample-rate` `<float>`

Audio sample rate in Hz or kHz for the embedded audio track. Common values: 8/8000 (telephony), 16/16000 (speech), 44.1/44100 (CD quality), 48/48000 (professional). Higher sample rates increase audio fidelity and file size.
<br/>_Constraints: ≥ 8, ≤ 96000_
<br/>_Default: `44100`_

#### `--video-audio-num-channels` `<int>`

Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo. When set to 1 or 2, a Gaussian noise audio track matching the video duration is muxed into each video via FFmpeg.
<br/>_Constraints: ≥ 0, ≤ 2_
<br/>_Default: `0`_

#### `--video-audio-codec` `<str>`

Audio codec for the embedded audio track. If not specified, auto-selects based on video format: libopus for MP4, libvorbis for WebM. Options: libvorbis, libopus, aac. The AIPerf container ships only libvorbis and libopus; aac requires an FFmpeg build that includes an AAC encoder. libopus always encodes at 48 kHz, so any --video-audio-sample-rate is resampled during muxing.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `aac` |  | AAC codec. Not built into the AIPerf container's FFmpeg; selecting it requires an FFmpeg build that includes an AAC encoder. |
| `libvorbis` |  | Vorbis codec. Default for WebM containers. |
| `libopus` |  | Opus codec. Default for MP4 containers. Always encodes at 48 kHz regardless of the requested sample rate. |

#### `--video-audio-depth` `<str>`

Audio bit depth for the embedded audio track. Supported values: 8, 16, 24, or 32 bits. Higher bit depths provide greater dynamic range but increase file size.
<br/>_Default: `16`_

### Rankings

#### `--rankings-passages-mean` `<int>`

Mean number of passages to include per ranking request. For `rankings` endpoint type, each request contains a query and multiple passages to rank. Passages follow normal distribution around this mean (±`--rankings-passages-stddev`). Higher values test ranking at scale but increase request payload size and processing time.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--rankings-passages-stddev` `<int>`

Standard deviation for number of passages per ranking request. Creates variability in ranking workload complexity. Passage counts follow normal distribution. Set to 0 for uniform passage counts across all requests.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-passages-prompt-token-mean` `<int>`

Mean token length for each passage in ranking requests. Passages are synthetically generated text with lengths following normal distribution around this mean (±`--rankings-passages-prompt-token-stddev`). Longer passages increase input processing demands and request size.
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-passages-prompt-token-stddev` `<int>`

Standard deviation for passage token lengths in ranking requests. Creates variability in passage sizes, simulating realistic heterogeneous document collections. Token lengths follow normal distribution. Set to 0 for uniform passage lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-query-prompt-token-mean` `<int>`

Mean token length for query text in ranking requests. Each ranking request contains one query and multiple passages. Queries are synthetically generated with lengths following normal distribution around this mean (±`--rankings-query-prompt-token-stddev`).
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-query-prompt-token-stddev` `<int>`

Standard deviation for query token lengths in ranking requests. Creates variability in query complexity, simulating realistic user search patterns. Token lengths follow normal distribution. Set to 0 for uniform query lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

### Synthesis

#### `--synthesis-speedup-ratio` `<float>`

Multiplier for timestamp scaling in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-len-multiplier` `<float>`

Multiplier for core prefix branch lengths in radix tree.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-root-multiplier` `<int>`

Number of independent radix trees to distribute traces across.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--synthesis-prompt-len-multiplier` `<float>`

Multiplier for leaf path (unique prompt) lengths.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-output-len-multiplier` `<float>`

Multiplier for output lengths in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-max-isl` `<int>`

Maximum input sequence length for filtering. Traces with input_length > max_isl are skipped.
<br/>_Constraints: ≥ 1_

#### `--synthesis-max-osl` `<int>`

Maximum output sequence length cap for top-level (parent) turns. Turns with output_length > max_osl are capped to max_osl. Subagent child turns are intentionally uncapped so their decode load stays faithful; flat-chain sidecars still honor the cap.
<br/>_Constraints: ≥ 1_

### Load Generator

#### `--benchmark-duration` `<str>`

Maximum benchmark runtime in seconds. When set, AIPerf stops issuing new requests after this duration, Responses received within `--benchmark-grace-period` after duration ends are included in metrics. Pass a comma-separated list (e.g. `--benchmark-duration 30,60,120`) to sweep over multiple durations; the converter promotes the list to a sweep on phases.profiling.duration before AIPerfConfig validation.

#### `--benchmark-grace-period` `<float>`

The grace period in seconds to wait for responses after benchmark duration ends. Only applies when --benchmark-duration is set. Responses received within this period are included in metrics. Use 'inf' to wait indefinitely for all responses.
<br/>_Constraints: ≥ 0_
<br/>_Default: `30.0`_

#### `--concurrency` `<str>`

Number of concurrent requests to maintain. AIPerf issues a new request immediately when one completes, maintaining this level of in-flight requests. Can be combined with `--request-rate` to control the request rate. Pass a comma-separated list (e.g. `--concurrency 10,20,30`) to sweep over multiple concurrencies; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--prefill-concurrency` `<str>`

Max concurrent requests waiting for first token (prefill phase). Limits how many requests can be in the prefill/prompt-processing stage simultaneously. Pass a comma-separated list (e.g. `--prefill-concurrency 1,2,4`) to sweep over multiple values; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--request-concurrency` `<int>`

Max total in-flight requests (must be >= 1). Caps every wire request -- roots AND sub-agent forks -- from dispatch until the response returns, unlike --concurrency (which caps session trees and lets forks oversubscribe) and --prefill-concurrency (which releases at first token). Use it to bound the total in-flight requests an engine can see. If unset, total in-flight is unbounded.
<br/>_Constraints: ≥ 1_

#### `--request-rate` `<str>`

Target request rate in requests per second. AIPerf generates request timing according to `--request-rate-mode` to achieve this average rate. Can be combined with `--concurrency` to control the number of concurrent requests. Supports fractional rates (e.g., `0.5` = 1 request every 2 seconds). Pass a comma-separated list (e.g. `--request-rate 10,20,50`) to sweep over multiple rates; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--continuation-dispatch` `<str>`

Schedule profiling root continuation turns at the next rate slot (rate_slot, default), or after think time without consuming a session arrival slot (direct). Requires constant, poisson, or gamma request-rate scheduling; concurrency and request limits still apply. DAG children use their independent dispatch path.
<br/>_Default: `rate_slot`_

#### `--arrival-pattern`, `--request-rate-mode` `<str>`

Sets the arrival pattern for the load generated by AIPerf. Valid values: constant, poisson, gamma. `constant`: Generate requests at a fixed rate. `poisson`: Generate requests using a poisson distribution. `gamma`: Generate requests using a gamma distribution with tunable smoothness.
<br/>_Choices: [`concurrency_burst`, `constant`, `gamma`, `poisson`]_
<br/>_Default: `poisson`_

#### `--arrival-smoothness`, `--vllm-burstiness` `<float>`

Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma). Controls the shape of the arrival pattern: - 1.0: Poisson-like (exponential inter-arrivals, default) - &lt;1.0: Bursty/clustered arrivals (higher variance) - >1.0: Smooth/regular arrivals (lower variance) Compatible with vLLM's --burstiness parameter (same value = same distribution).
<br/>_Constraints: > 0_

#### `--request-count`, `--num-requests` `<str>`

The maximum number of requests to send. When none of `--request-count`, `--num-conversations`, or `--benchmark-duration` is set, the run is bounded automatically: trace datasets replay every record, `dag_jsonl` runs every root session, benchmark suites (SPEED-Bench, `spec_al_*`, `spec_bench`) run one full pass over every loaded conversation, concurrency runs send `max(10, 2 * concurrency)` requests (the largest value for a `--concurrency` sweep or `--search-space` concurrency range), and request-rate and user-centric runs send 10. Pass a comma-separated list (e.g. `--request-count 100,500,1000`) to sweep over multiple request counts; the converter promotes the list to a sweep on phases.profiling.requests before AIPerfConfig validation.

#### `--concurrency-ramp-duration` `<float>`

Duration in seconds to ramp session concurrency from 1 to target. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp prefill concurrency from 1 to target.
<br/>_Constraints: > 0_

#### `--request-rate-ramp-duration` `<float>`

Duration in seconds to ramp request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration), ensuring correct behavior for target rates below 1 QPS. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--request-rate-series` `<str>`

JSON file containing request-rate points for piecewise-linear request-rate control.

#### `--failed-request-threshold` `<float>`

Abort the run early when (failed_records / total_records) exceeds this ratio. Default None disables the check. Only PROFILING-phase records count toward the ratio. A grace floor of max(concurrency, 10) records must accumulate before the check is armed, so a single early failure cannot kill the run. When the threshold is exceeded a PROFILE_CANCEL is broadcast: in-flight requests drain via the normal cancel path, partial results are still aggregated, and the run exits non-zero. Pairs with the AGENTIC_REPLAY context-overflow drop in record_processor_service so the rate measures real failures only.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_

#### `--trajectory-start-min-ratio` `<float>`

AGENTIC_REPLAY only: lower bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. Sampled per trajectory at trajectory-build time; deterministic given --random-seed.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.25`_

#### `--trajectory-start-max-ratio` `<float>`

AGENTIC_REPLAY only: upper bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. The effective per-trace ceiling is min(int(max_ratio * n), n - 2) so at least one profile turn remains after warmup.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.75`_

#### `--trajectory-start-weighting` `<str>`

AGENTIC_REPLAY only: how the lanes the run starts with weight the traces they draw. 'none' (default) takes the next trace from the dataset sampler, whatever its length. 'request-count' draws each trace in proportion to its eligible start turns. 'output-tokens' draws each trace in proportion to the recorded output tokens of those turns, an estimate of the time lanes spend on it, so traces that take longer to replay hold more of the starting lanes, as in a long run. Both draw with replacement and need a cache-bust target or --allow-dataset-wrap. The start turn inside the trace stays uniform. Lanes started later always take the next trace from the sampler, from its first turn.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `none` | _default_ | No weighting: each starting lane takes the next trace from the dataset sampler, whatever its length. |
| `request-count` |  | Each starting lane draws a trace with probability proportional to its eligible start turns (about its request count), with replacement: every eligible start turn of the dataset is equally likely. Exact when every turn takes as long. Needs no recorded output length. |
| `output-tokens` |  | Each starting lane draws a trace with probability proportional to the recorded output tokens of its eligible start turns, with replacement. Output length stands for the time a turn holds its lane, so traces whose turns generate more hold more of the starting lanes, as in a long run. Needs a recorded output length on every turn. |

#### `--burst-phase-starts`

AGENTIC_REPLAY only: collapse the WARMUP-start and PROFILING-start dispatches into synchronized bursts instead of preserving recorded spacing. By default (False), WARMUP requests are aligned globally so every trajectory reaches t* together. PROFILING subtracts one phase-wide minimum from every first request offset: the earliest request starts immediately and all other trajectories retain their recorded spacing. Pass --burst-phase-starts to subtract a separate minimum per lane, making every lane start immediately. Subsequent inter-turn delays are timing-faithful in either mode.
<br/>_Flag (no value required)_

#### `--trace-idle-gap-cap-seconds` `<float>`

Hard ceiling (seconds) for observed runtime idle time within each AgentX trajectory tree. The idle clock covers initial future work and restarts when the final in-flight request across the root and all descendant streams completes. If no request from that tree reaches the wire before the cap, AIPerf uniformly advances only that tree's pending replay timers. Dataset timestamps are unchanged, and request order, spawn/join dependencies, and replay barriers remain authoritative. Defaults to None (no per-trace runtime idle cap).
<br/>_Constraints: ≥ 0.0_

#### `--agentic-replay-lifecycle` `<str>`

Agentic replay admission: steady-state recycles traces; finite selects agentic replay timing and runs each eligible root from turn 0 once, ending after all descendants finish. Finite requires HTTP and a profiling concurrency phase without warmup, stop conditions, cancellation, or trace-delay compression.
<br/>_Choices: [`steady-state`, `finite`]_
<br/>_Default: `steady-state`_

#### `--system-idle-gap-cap-seconds` `<float>`

AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled. When no requests are in flight or ready, all pending request timers shift earlier uniformly so the next request arrives within this limit. Per-trace timing is otherwise preserved. None disables the cap.
<br/>_Constraints: ≥ 0.0_

### Scenario

#### `--scenario` `<str>`

Lock all benchmark invariants for a named scenario ('agentx' or 'inferencex-agentx-mvp'). Conflicts with the locked invariants raise ScenarioLockError at startup unless --unsafe-override is also passed. Distinct from the sweep ``scenarios`` strategy (hand-picked named runs).

#### `--unsafe-override`

Convert scenario lock errors to warnings; stamps submission_valid=false in the aggregate output. No-op without --scenario.
<br/>_Flag (no value required)_

### Warmup

#### `--warmup-request-count`, `--num-warmup-requests` `<int>`

The maximum number of warmup requests to send before benchmarking. If not set and no --warmup-duration is set, then no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--warmup-duration` `<float>`

The maximum duration in seconds for the warmup phase. If not set, it will use the `--warmup-request-count` value. If neither are set, no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--agentic-cache-warmup-duration` `<float>`

Additional agentic replay warmup duration in seconds. After the normal snapshot warmup drains, AIPerf continues the live trajectories without recorded idle delays and with outputs capped at 10 tokens, then drains and resumes profiling from the resulting trajectory state using each live stream's full next-turn delay. Mutually exclusive with --warmup-requests-per-lane.
<br/>_Constraints: > 0_

#### `--warmup-requests-per-lane` `<int>`

Deterministic agentic cache-pressure warmup request budget per concurrency lane, additional to mandatory snapshot primers. For example, 10 with concurrency 16 sends 160 additional cache-pressure requests after the primers. Mutually exclusive with --agentic-cache-warmup-duration.
<br/>_Constraints: > 0_

#### `--agentic-warmup-grace-period` `<float>`

AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends. The agentic warmup is synthesized from the profiling phase rather than a user-declared warmup phase, so it does NOT honor `--warmup-grace-period` (which requires `--warmup-duration`). If not set, the warmup barrier waits indefinitely until every primed trajectory returns.
<br/>_Constraints: ≥ 0_

#### `--num-warmup-sessions` `<int>`

The number of sessions to use for the warmup phase. If not set, it will use the `--warmup-request-count` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-concurrency` `<int>`

The concurrency value to use for the warmup phase. If not set, it will use the `--concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-prefill-concurrency` `<int>`

The prefill concurrency value to use for the warmup phase. If not set, it will use the `--prefill-concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-request-concurrency` `<int>`

The total in-flight request cap to use for the warmup phase. Falls back to `--request-concurrency` only when that flag is given on the command line. A phase declared in a config file keeps its own `request_concurrency` (unset means uncapped).
<br/>_Constraints: ≥ 1_

#### `--warmup-request-rate` `<float>`

The request rate to use for the warmup phase. If not set, it will use the `--request-rate` value.
<br/>_Constraints: > 0_

#### `--warmup-arrival-pattern` `<str>`

The arrival pattern to use for the warmup phase. If not set, it will use the `--arrival-pattern` value. Valid values: constant, poisson, gamma.

#### `--warmup-grace-period` `<float>`

The grace period in seconds to wait for responses after warmup phase ends. Only applies when warmup is enabled. Responses received within this period are included in warmup completion. If not set, waits indefinitely for all warmup responses.
<br/>_Constraints: ≥ 0_

#### `--warmup-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup session concurrency from 1 to target. If not set, uses `--concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup prefill concurrency from 1 to target. If not set, uses `--prefill-concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-request-rate-ramp-duration` `<float>`

Duration in seconds to ramp warmup request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration). If not set, uses `--request-rate-ramp-duration` value.
<br/>_Constraints: > 0_

### User-Centric Rate

#### `--user-centric-rate` `<float>`

Enable user-centric rate limiting mode with the specified request rate (QPS). Each user has a gap = num_users / qps between turns. Users block on their previous turn (no interleaving within a user). New users are spawned on a fixed schedule to maintain steady-state throughput. Designed for KV cache benchmarking with realistic multi-user patterns. Requires --num-users to be set.
<br/>_Constraints: > 0_

#### `--num-users` `<str>`

The number of initial users to use for --user-centric-rate mode. Pass a comma-separated list (e.g. `--num-users 4,8,16`) to sweep over user counts; the converter promotes the list to a sweep on phases.profiling.users before AIPerfConfig validation.

### Request Cancellation

#### `--request-cancellation-rate` `<float>`

Percentage (0-100) of requests to cancel for testing cancellation handling. Cancelled requests are sent normally but aborted after `--request-cancellation-delay` seconds. Useful for testing graceful degradation and resource cleanup.
<br/>_Constraints: > 0.0, ≤ 100.0_

#### `--request-cancellation-delay` `<float>`

Seconds to wait after the request is fully sent before cancelling. A delay of 0 means 'send the full request, then immediately disconnect'. Requires --request-cancellation-rate to be set.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `0.0`_

### Output

#### `--output-artifact-dir`, `--artifact-dir` `<str>`

Output directory for all benchmark artifacts including metrics (`.csv`, `.json`, `.jsonl`), raw data (`_raw.jsonl`), GPU telemetry (`_gpu_telemetry.jsonl`), and time-sliced metrics (`_timeslices.csv/json`). Directory created if it doesn't exist. All output file paths are constructed relative to this directory.
<br/>_Default: `artifacts`_

#### `--profile-export-prefix`, `--profile-export-file` `<str>`

Base filename for ALL exported files. With prefix='foo' every output becomes `foo.csv`, `foo.json`, `foo_timeslices.{csv,json}`, `foo.jsonl`, `foo_raw.jsonl`, `foo_outputs.json`, `foo_gpu_telemetry.jsonl`, and `foo_server_metrics.{jsonl,json,csv,parquet}`. When unset (the default), historical per-file names are used: `profile_export_aiperf.{csv,json}` for the summary, `profile_export.jsonl` and `profile_export_raw.jsonl` for records, `outputs.json`, `gpu_telemetry_export.jsonl`, and `server_metrics_export.*`. Known suffixes (e.g. `_raw.jsonl`, `_outputs.json`, `_timeslices.csv`, `_server_metrics.parquet`) are stripped from the supplied value.

#### `--export-level`, `--profile-export-level` `<str>`

Controls which output files are generated. `summary`: Only aggregate metrics files (`.csv`, `.json`). `records`: Includes per-request metrics (`.jsonl`). `raw`: Includes raw request/response data (`_raw.jsonl`) and, unless `--no-export-outputs-json` is passed, the generated text (`_outputs.json`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `summary` |  | Export only aggregated/summarized metrics (most compact) |
| `records` | _default_ | Export per-record metrics after aggregation with display unit conversion (CLI default) |
| `raw` |  | Export raw parsed records with full request/response data (most detailed) |

#### `--slice-duration` `<float>`

Duration in seconds for time-sliced metric analysis. When set, AIPerf divides the benchmark timeline into fixed-length windows and computes metrics separately for each window. This enables analysis of performance trends and variations over time (e.g., warmup effects, degradation under sustained load).
<br/>_Constraints: > 0_

#### `--auto-plot`, `--no-auto-plot`

Auto-invoke `aiperf plot` against the artifact directory after the benchmark completes. None = defer to recipe default (False if no recipe). True/False = explicit override. Failures are logged but do not fail the command unless --plot-required is set.

#### `--plot-required`

Treat auto-plot failures as fatal: re-raise so `aiperf profile` exits non-zero. Only meaningful when auto-plot is on. Default False = warn and continue.
<br/>_Flag (no value required)_

#### `--export-outputs-json`, `--no-export-outputs-json`

Export generated response text after the run. When enabled, the raw generated-text payload for each request is written to `outputs.json` in the artifact directory, or to `<prefix>_outputs.json` when `--profile-export-prefix` is set (prefix `foo` gives `foo_outputs.json`). Implied by `--export-level raw`; pass `--no-export-outputs-json` to opt out of the extra file while keeping raw export.

#### `--otel-url` `<str>`

OTLP/HTTP metrics endpoint URL.

#### `--stream` `<list>`

Select which AIPerf telemetry domains to stream over OTel. Valid values: 'metrics', 'timing', or 'default'. 'default' streams both metrics and timing. Examples: --stream metrics | --stream timing | --stream metrics timing.

#### `--otel-resource-attributes` `<list>`

Custom OTel resource attributes as key=value pairs. Merged into the default resource attributes on every exported metric.

#### `--gen-ai-provider` `<str>`

GenAI semantic convention provider override.

#### `--mlflow-tracking-uri` `<str>`

MLflow tracking URI.

#### `--mlflow-experiment` `<str>`

MLflow experiment name.

#### `--mlflow-run-name` `<str>`

MLflow run name.

#### `--mlflow-tag` `<list>`

Additional MLflow run tags to attach on upload. Specify as key:value pairs (e.g., --mlflow-tag team:perf) or as JSON string.

#### `--mlflow-parent-run-id` `<str>`

Optional MLflow parent run ID.

#### `--mlflow-artifact-glob` `<list>`

Artifact glob overrides for MLflow upload. Can be specified multiple times or as a comma-separated list.

#### `--wandb-project` `<str>`

Weights & Biases project name. Setting this enables wandb export.

#### `--wandb-entity` `<str>`

Weights & Biases entity (team or user). Defaults to the API key's default entity.

#### `--wandb-run-name` `<str>`

Weights & Biases run name.

#### `--wandb-tag` `<list>`

Additional Weights & Biases run tags to attach on upload. Can be specified multiple times or as a comma-separated list.

### HTTP Trace

#### `--export-http-trace`

Include HTTP trace data (timestamps, chunks, headers, socket info) in profile_export.jsonl. Computed metrics (http_req_duration, http_req_waiting, etc.) are always included regardless of this setting. See the HTTP Trace Metrics guide for details on trace data fields.
<br/>_Flag (no value required)_

#### `--show-trace-timing`

Display HTTP trace timing metrics in the console at the end of the benchmark. Shows detailed timing breakdown: blocked, DNS, connecting, sending, waiting (TTFB), receiving, and total duration following k6 naming conventions.
<br/>_Flag (no value required)_

### Server Metrics

#### `--server-metrics` `<list>`

Server metrics collection (ENABLED BY DEFAULT). Automatically collects from inference endpoint base_url + `/metrics`. Optionally specify additional custom Prometheus-compatible endpoint URLs (e.g., http://node1:8081/metrics, https://node2/prometheus). Explicit URL paths are preserved; pathless URLs default to `/metrics`. Use `--no-server-metrics` to disable collection. Example: `--server-metrics node1:8081 node2:9090/metrics` for additional endpoints.

#### `--server-metrics-header` `<list>`

Custom HTTP headers for explicitly configured server-metrics URLs. Specify as `Header:Value` pairs (e.g., `--server-metrics-header "Authorization:Bearer <token>"`) or as a JSON string. Can be specified multiple times. These headers are independent of inference request headers from `--header` / `-H`.

#### `--no-server-metrics`

Disable server metrics collection entirely.

#### `--server-metrics-formats` `<list>`

Specify which output formats to generate for server metrics. Multiple formats can be specified (e.g., `--server-metrics-formats json csv parquet`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `json` | _default_ | Export aggregated statistics in JSON hybrid format with metrics keyed by name. Best for: Programmatic access, CI/CD pipelines, automated analysis. |
| `csv` | _default_ | Export aggregated statistics in CSV tabular format organized by metric type. Best for: Spreadsheet analysis, Excel/Google Sheets, pandas DataFrames. |
| `jsonl` |  | Export raw time-series records in line-delimited JSON format. Best for: Time-series analysis, debugging, visualizing metric evolution. Warning: Can generate very large files for long-running benchmarks. |
| `parquet` |  | Export raw time-series data with delta calculations in Parquet columnar format. Best for: Analytics with DuckDB/pandas/Polars, efficient storage, SQL queries. Includes cumulative deltas from reference point for counters and histograms. |

### Network Latency

#### `--network-latency-automatic`

Automatically measure network latency (DISABLED BY DEFAULT). Opens a fresh TCP connection to the endpoint throughout the run, measures the handshake RTT, and subtracts the mean from request-start-anchored latency metrics (request_latency, time_to_first_token, time_to_first_output_token). Raw metrics are preserved; adjusted values are emitted as separate network_adjusted_* metrics plus a network_rtt summary. Mutually exclusive with --network-latency-mean.
<br/>_Flag (no value required)_

#### `--network-latency-mean` `<float>`

Set a fixed mean network RTT in milliseconds to subtract, bypassing active probing. Implicitly enables network latency adjustment. Mutually exclusive with --network-latency-automatic.
<br/>_Constraints: ≥ 0.0_

#### `--network-latency-ping-interval` `<float>`

Seconds between TCP-handshake RTT probes during profiling (default: 1.0s). Only applies with --network-latency-automatic.
<br/>_Constraints: > 0.0_

### GPU Telemetry

#### `--gpu-telemetry` `<list>`

Enable GPU telemetry console display and optionally specify: (1) 'pynvml' or 'amdsmi' to use a local GPU library instead of DCGM HTTP endpoints, (2) 'dashboard' for realtime dashboard mode, (3) custom DCGM exporter URLs (e.g., http://node1:9401/metrics), (4) custom metrics CSV file (e.g., custom_gpu_metrics.csv). Default: DCGM mode with localhost:9400 and localhost:9401 endpoints. Examples: --gpu-telemetry pynvml | --gpu-telemetry amdsmi | --gpu-telemetry dashboard node1:9400.

#### `--no-gpu-telemetry`

Disable GPU telemetry collection entirely.

### UI

#### `--ui-type`, `--ui` `<str>`

Select the user interface type for displaying benchmark progress. `dashboard` shows real-time metrics in a Textual TUI, `simple` uses TQDM progress bars, `none` disables UI completely. Defaults to `dashboard` in interactive terminals, `none` when not a TTY (e.g., piped or redirected output). Automatically set to `simple` when using `--verbose` or `--extra-verbose` in a TTY.
<br/>_Choices: [`dashboard`, `none`, `simple`]_
<br/>_Default: `dashboard`_

### Multi-Run

#### `--num-profile-runs` `<int>`

Number of profile runs to execute for confidence reporting. Must be between 1 and 10. When set to 1 (default), runs a single benchmark. When set to >1, runs multiple benchmarks and computes aggregate statistics (mean, std, confidence intervals, coefficient of variation) across runs. Useful for quantifying variance and establishing confidence in results.
<br/>_Constraints: ≥ 1, ≤ 10_
<br/>_Default: `1`_

#### `--profile-run-cooldown-seconds` `<float>`

Cooldown duration in seconds between profile runs. Only applies when --num-profile-runs > 1. Allows the system to stabilize between runs (e.g., clear caches, cool down GPUs). Default is 0 (no cooldown).
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--confidence-level` `<float>`

Confidence level for computing confidence intervals (0-1). Only applies when --num-profile-runs > 1. Common values: 0.90 (90%), 0.95 (95%, default), 0.99 (99%). Higher values produce wider confidence intervals.
<br/>_Constraints: > 0, &lt; 1_
<br/>_Default: `0.95`_

#### `--profile-run-disable-warmup-after-first`, `--no-profile-run-disable-warmup-after-first`

Disable warmup for profile runs after the first. Only applies when --num-profile-runs > 1. When True (default), only the first run includes warmup, subsequent runs measure steady-state performance for more accurate aggregate statistics. When False, all runs include warmup (useful for long cooldown periods or when testing cold-start performance).
<br/>_Default: `True`_

#### `--set-consistent-seed`, `--no-set-consistent-seed`

Automatically set random seed for consistent workloads across runs. Only applies when --num-profile-runs > 1. When True (default), automatically sets --random-seed=42 if not specified, ensuring identical workloads across all runs for valid statistical comparison. When False, preserves None seed, resulting in different workloads per run (not recommended for confidence reporting as it produces invalid statistics). If --random-seed is explicitly set, that value is always used regardless of this setting.
<br/>_Default: `True`_

#### `--vary-seed-per-trial`, `--no-vary-seed-per-trial`

When True, derive a distinct seed for each trial of a variation via SHA-256 over (envelope_seed, variation.label, trial). When False (default), all trials of a variation share the same seed, giving pure-runtime variance for confidence intervals. Enable when you want trials to also sample different inputs (captures end-to-end variance at the cost of conflating input noise with runtime noise in the resulting confidence statistics).

#### `--convergence-metric` `<str>`

Target metric name for adaptive convergence stopping. When set with --num-profile-runs > 1, enables adaptive mode that stops early once the metric stabilizes according to --convergence-mode. Uses --num-profile-runs as the maximum run cap. Example metrics: time_to_first_token, request_latency, inter_token_latency.

#### `--convergence-stat` `<str>`

Statistic to evaluate for convergence when using ci_width or cv mode. Common values: avg, p50, p90, p95, p99. Only applies when --convergence-metric is set.
<br/>_Choices: [`avg`, `p50`, `p90`, `p95`, `p99`, `min`, `max`]_
<br/>_Default: `avg`_

#### `--convergence-threshold` `<float>`

Threshold for convergence detection. For ci_width mode: maximum CI width as a fraction of the mean. For cv mode: maximum coefficient of variation. For distribution mode: KS test p-value threshold. When unset, each mode uses its own algorithm-specific default. Only applies when --convergence-metric is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--convergence-mode` `<str>`

Statistical method for convergence detection. ci_width: Stop when Student's t confidence interval width relative to mean is below threshold. cv: Stop when coefficient of variation (std/mean) is below threshold. distribution: Stop when KS test p-value indicates latest run matches prior runs (requires --export-level records or --export-level raw; rejected with --export-level summary). Only applies when --convergence-metric is set.
<br/>_Choices: [`ci_width`, `cv`, `distribution`]_
<br/>_Default: `ci_width`_

#### `--parameter-sweep-cooldown-seconds` `<float>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20). Honored by MultiRunOrchestrator when iterating plan.configs. Default 0.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--parameter-sweep-same-seed`, `--no-parameter-sweep-same-seed`

If true, every sweep variation reuses the same random seed (correlated comparisons). If false (default), each variation derives a unique seed `base_seed + variation.index` so independent draws exercise different inputs. Requires --random-seed when true.

#### `--parameter-sweep-mode` `<str>`

Execution order for sweep + multi-trial composition. 'repeated' (default) iterates trials as the outer loop and variations as the inner loop, so all variations run within trial 1, then within trial 2, etc. 'independent' inverts the loops: all trials at one variation complete before the next variation starts. Both modes produce the same total runs, only the artifact-path layout and submit order differ.
<br/>_Choices: [`independent`, `repeated`]_
<br/>_Default: `repeated`_

#### `--sweep-type` `<str>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed.
<br/>_Default: `grid`_

#### `--no-sweep-table`

Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive, when the dashboard UI is active, or for single-cell sweeps.

#### `--search-space` `<list>`

Adaptive-search space dimensions. Repeatable. Each value is 'path:lo,hi[:kind]', e.g. 'phases.profiling.concurrency:1,1000:int'. Mutually exclusive with magic-list flags (--concurrency 10,20,30) and with explicit sweep blocks. See docs/sweeping/bayesian-optimization.md.

#### `--search-metric` `<str>`

Metric tag to optimize, e.g. 'output_token_throughput'. Required when --search-space is set. Must match a key in RunResult.summary_metrics produced by the run (NOT the flattened '_avg' / '_p99' aggregator-suffixed key).

#### `--search-stat` `<str>`

Statistic on the metric: avg / p50 / p90 / p95 / p99. Defaults to 'avg' when omitted (set by the CLIConfig -> AIPerfConfig converter).

#### `--search-direction` `<str>`

Optimization direction. Required when --search-space is set.

#### `--search-max-iterations` `<int>`

Maximum number of search iterations. Each iteration runs --num-profile-runs benchmarks. Required when --search-space is set.
<br/>_Constraints: ≥ 2, ≤ 200_

#### `--search-initial-points` `<int>`

Random Sobol points before fitting the GP. Defaults to 5 when omitted. Must be &lt; --search-max-iterations.
<br/>_Constraints: ≥ 1_

#### `--search-random-seed` `<int>`

Random seed for reproducible search trajectories. When unset, the planner uses non-deterministic randomness.
<br/>_Constraints: ≥ 0_

#### `--search-planner` `<str>`

Outer-loop search planner plugin. Default `bayesian` is a curated Optuna preset that uses BoTorch qLogNEI/qLogNEHVI when the optional `botorch` extra is installed and otherwise falls back to Optuna TPE with a warning. `optuna` is the expert-mode alternative exposing `--optuna-sampler` (tpe / gp / botorch) and `--optuna-acquisition`. Explicit unavailable optional samplers raise. Third-party planners registered under the `search_planner` plugin category are accepted here. Only applies when --search-space is set.
<br/>_Choices: [`bayesian`, `monotonic_sla`, `smooth_isotonic`, `optuna`]_

#### `--optuna-sampler` `<str>`

Optuna sampler selection. Only consulted when --search-planner=optuna. ``botorch`` is the preferred implicit default and requires the optional ``botorch`` extra; when the implicit default is unavailable, the planner warns and falls back to ``tpe``. Explicit ``botorch`` requests raise if the optional stack is unavailable. ``tpe`` is dep-light and ships with Optuna core. ``gp`` is Optuna's native GP-EI with inequality constraints (Optuna 4.2+) but requires ``torch``.

#### `--optuna-acquisition` `<str>`

Acquisition function override for the Optuna BoTorch sampler. Only consulted when --search-planner=optuna AND --optuna-sampler=botorch; rejected otherwise. ``None`` (default) lets Optuna pick (single-objective unconstrained -> LogEI per Optuna v4.x). ``logei``/``qlogei`` make that explicit. ``qnei`` selects plain noisy EI (Letham 2017). ``qlognei`` selects qLogNoisyExpectedImprovement (Ament 2023, https://arxiv.org/abs/2310.20708) -- BoTorch's strongly recommended modern noisy-EI default; requires ``botorch>=0.10``. Multi-objective variants (``qehvi``/``qnehvi``/``qlognehvi``) are accepted when ``objectives`` has length > 1; the planner rejects them on single-objective configs.

#### `--optuna-terminator` `<str>`

Optional posterior-regret stopping rule layered on top of the three-signal convergence check. Only consulted when --search-planner=optuna. ``regret`` selects Optuna's ``RegretBoundEvaluator`` (Makarova et al. 2022, https://proceedings.mlr.press/v188/makarova22a.html). ``emmr`` selects ``EMMREvaluator`` (Ishibashi et al. 2023, https://proceedings.mlr.press/v206/ishibashi23a.html). Both are in the same family as Wilson 2024's PRB stopping rule and ship in Optuna core (no extra dep). ``none`` (default) disables; convergence is then driven by --search-max-iterations / --improvement-patience / --plateau-cv only.

#### `--search-percentile-pooling` `<str>`

Percentile aggregation strategy when --search-stat is a percentile (p50/p90/p95/p99). ``mean`` (default) computes the BO objective as the arithmetic mean of per-trial percentiles across --num-profile-runs trials. ``pooled`` walks each trial's per-request profile_export.jsonl, accumulates raw samples from successful profiling-phase rows (warmup and error rows are excluded), and computes ``np.percentile`` over the pooled bag -- exposing more tail mass than mean-of-percentiles (correct for SLO claims; same argmax for ranking on monotone problems). ``pooled`` requires --export-level records; if a trial's JSONL is missing or unreadable the planner falls back to mean for that iteration with a warning. Rejected when --search-stat is ``avg``.

#### `--bo-constraint-mode` `<str>`

Deprecated and ignored. The bayesian preset and the optuna expert mode both use Optuna's native ``constraints_func`` (Letham et al. 2019, arXiv:1706.07094), which subsumes both the soft-penalty and EIC formulations. Accepted for backwards compatibility but has no effect: the value flows through ``_converter_optionals._SWEEP_OPTIONAL_FIELDS`` to ``AdaptiveSearchSweep.constraint_mode`` (see ``aiperf.config.sweep.config``), and that field is not read by any planner.

#### `--variant`, `--sweep-variant` `<list>`

Repeatable: each occurrence describes one sweep variation. Format: '[name:] key=value, key=value, ...'. Keys are CLI flag names with the leading '--' stripped, in either kebab-case or snake_case (isl, osl, concurrency, request-rate / request_rate, request-count / request_count, benchmark-duration / benchmark_duration, ...). Multi-occurrence emits a ScenarioSweep. Mutually exclusive with magic-list flags, --search-recipe, and YAML-declared sweeps. Single-occurrence is rejected -- use the standalone --isl / --osl / --concurrency flags for a one-off.

#### `--search-sla` `<list>`

SLA filter to attach to the adaptive-search or grid path. Format: 'metric_tag:stat:op:threshold'. Stat in {avg, min, max, p1, p5, p10, p25, p50, p75, p90, p95, p99}; op in {lt, le, gt, ge}; threshold is a float in the metric's native unit. For request_error_rate, 1 means 1% (percentage points), unlike --error-rate-sla, which accepts a fraction. Repeatable. Example: --search-sla 'time_to_first_token:p95:lt:200' --search-sla 'request_error_rate:avg:lt:1'. Composes with recipe-named SLA flags (--ttft-sla-ms etc.); the final filter list is recipe filters first, then --search-sla filters in CLI order.

#### `--search-sla-tier` `<list>`

Multi-tier SLO grouping flag. Each invocation defines one tier of SLA filters. Format: 'LABEL:FILTER[,FILTER...]' or 'FILTER[,FILTER...]' (auto-labels tier_1, tier_2, ...). Requires 2-10 invocations. Example: --search-sla-tier 'fast:output_token_throughput:avg:gt:300,time_to_first_token:p95:lt:5000' --search-sla-tier 'standard:output_token_throughput:avg:gt:100,time_to_first_token:p95:lt:10000'. When used, all --search-sla filters are still parsed and compose with tier definitions.

#### `--search-recipe` `<str>`

Named search-recipe preset that expands to an adaptive-search or sweep block. Mutually exclusive with explicit --search-* flags. Recipes are registered under the search_recipe plugin category. Example: --search-recipe max-throughput-ttft-sla --ttft-sla-ms 200.

#### `--ttft-sla-ms` `<float>`

Time-to-first-token SLA threshold in milliseconds. Required by TTFT-SLA recipes (e.g. max-throughput-ttft-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--isl-osl-pairs` `<str>`

Paired ISL/OSL workload shapes for the pareto-sweep recipe, e.g. '128/128,512/256,2048/512'. Each pair is '&lt;isl>/&lt;osl>' with positive ints; pairs are comma-separated and whitespace-tolerant. Recipe-only flag; ignored unless --search-recipe pareto-sweep is set.

#### `--itl-sla-ms` `<float>`

Inter-token-latency SLA threshold in milliseconds. Required by ITL-SLA recipes (e.g. max-throughput-itl-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--tpot-sla-ms` `<float>`

Time-per-output-token SLA threshold in milliseconds. Maps to the `inter_token_latency` metric tag (TPOT and ITL are equivalent in this codebase). Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Streaming required.
<br/>_Constraints: > 0_

#### `--e2e-sla-ms` `<float>`

End-to-end request-latency SLA threshold in milliseconds (p99). Maps to the `request_latency` metric tag. Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0_

#### `--error-rate-sla` `<float>`

Maximum acceptable request error rate as a fraction in (0, 1) (e.g. 0.05 = 5%). Maps to the `request_error_rate` metric tag (avg), converting the fraction to the metric's percentage-point scale. Consumed by the max-concurrency-under-sla recipe; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0, &lt; 1_

#### `--slo-attainment-fraction` `<float>`

Minimum fraction of requests that must satisfy ALL configured per-request SLOs (TTFT/TPOT/E2E) for a configuration to be considered feasible by the goodput recipe. Bounded in (0, 1]. Default 0.95 matches DistServe's canonical attainment-fraction convention (https://arxiv.org/pdf/2401.09670). Consumed by the max-goodput-under-slo recipe; ignored otherwise.
<br/>_Constraints: > 0, ≤ 1_

#### `--search-style` `<str>`

Search strategy for the max-concurrency-under-sla recipe. 'smooth_isotonic' (default) runs PAVA + PCHIP smooth-isotonic regression-based 1D SLA-saturation search. 'monotonic' runs a 1D binary-search via the MonotonicSLASearchPlanner (~10-20 iterations). 'bo' runs penalty Bayesian Optimization (~30 iterations). 'optuna' runs the same penalty-BO formulation via the OptunaSearchPlanner (TPE/GP/BoTorch samplers; BoTorch requires the optional botorch extra). 'grid' runs a log-spaced 8-step sweep + sla_breach_knee post-process. Recipe-only flag; ignored unless --search-recipe max-concurrency-under-sla is set.

#### `--degradation-threshold` `<float>`

Relative latency degradation threshold for the concurrency-ramp recipe (e.g. 0.20 = 20%). The recipe's post-process handler reports the first concurrency where p99 latency exceeds baseline * (1 + threshold). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--degradation-metric-tag` `<str>`

ConcurrencyRamp post-process: metric tag for knee detection (default: request_latency). Use, e.g., 'time_to_first_token' to detect the knee on TTFT instead of end-to-end request latency. Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--degradation-stat` `<str>`

ConcurrencyRamp post-process: statistic for knee detection (default: p99). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--isl-min` `<int>`

Minimum input-sequence-length for the prefill-ttft-curve recipe (default 256 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-max` `<int>`

Maximum input-sequence-length for the prefill-ttft-curve recipe (default 32768 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-steps` `<int>`

Number of log-spaced steps for the prefill-ttft-curve recipe's ISL grid (default 8 when omitted). Must be >= 2 — a single-point ramp degenerates and post-process can't compute a baseline. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--concurrency-min` `<int>`

Lower bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1 for concurrency-ramp, 1 for decode-itl-curve). Must be &lt; --concurrency-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-max` `<int>`

Upper bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1000 for concurrency-ramp, 200 for decode-itl-curve). Must be > --concurrency-min. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-steps` `<int>`

Number of log-spaced steps for the concurrency sweep axis used by concurrency-ramp (default 8) and decode-itl-curve (default 6). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--osl-min` `<int>`

Minimum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 64 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-max` `<int>`

Maximum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 1024 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-steps` `<int>`

Number of log-spaced steps for the decode-itl-curve recipe's OSL grid (default 4 when omitted). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

### Accuracy

#### `--accuracy-benchmark` `<str>`

Accuracy benchmark to run (e.g., mmlu, aime, hellaswag). When set, enables accuracy benchmarking mode alongside performance profiling.
<br/>_Choices: [`mmlu`, `mmlu_pro`, `aime`, `hellaswag`, `bigbench`, `aime24`, `aime25`, `math_500`, `gsm8k`, `gpqa_diamond`, `lcb_codegeneration`]_

#### `--accuracy-tasks` `<list>`

Specific tasks or subtasks within the benchmark to evaluate (e.g., specific MMLU subjects). Accepts comma-separated values (e.g. abstract_algebra,anatomy) or repeated flags. If not set, all tasks are included.

#### `--accuracy-n-shots` `<int>`

Number of few-shot examples to include in the prompt. 0 means zero-shot evaluation, None uses the benchmark default (e.g. MMLU=5). Maximum 32.
<br/>_Constraints: ≥ 0, ≤ 32_

#### `--accuracy-enable-cot`, `--accuracy-no-enable-cot`

Enable chain-of-thought prompting for accuracy evaluation. Adds reasoning instructions to the prompt. Defaults to the benchmark's ``default_enable_cot`` metadata when unset (e.g. AIME defaults to True).
<br/>_Flag (no value required)_

#### `--accuracy-grader` `<str>`

Override the default grader for the selected benchmark (e.g., exact_match, math, multiple_choice, code_execution). If not set, uses the benchmark's default grader.
<br/>_Choices: [`exact_match`, `math`, `multiple_choice`, `code_execution`, `lighteval_expr`, `lighteval_latex`, `lighteval_gpqa`, `lighteval_gsm8k`, `mmlu_pro`]_

#### `--accuracy-system-prompt` `<str>`

Custom system prompt to use for accuracy evaluation. Overrides any benchmark-specific system prompt.

#### `--accuracy-verbose`

Enable verbose output for accuracy evaluation, showing per-problem grading details.
<br/>_Flag (no value required)_

### Service

#### `--log-level` `<str>`

Set the logging verbosity level. Controls the amount of output displayed during benchmark execution. Use `TRACE` for debugging ZMQ messages, `DEBUG` for detailed operation logs, or `INFO` (default) for standard progress updates.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `TRACE` |  | Most verbose. Logs all operations including ZMQ messages and internal state changes. |
| `DEBUG` |  | Detailed debugging information. Logs function calls and important state transitions. |
| `INFO` | _default_ | General informational messages. Default level showing benchmark progress and results. |
| `NOTICE` |  | Important informational messages that are more significant than INFO but not warnings. |
| `WARNING` |  | Warning messages for potentially problematic situations that don't prevent execution. |
| `SUCCESS` |  | Success messages for completed operations and milestones. |
| `ERROR` |  | Error messages for failures that prevent specific operations but allow continued execution. |
| `CRITICAL` |  | Critical errors that may cause the benchmark to fail or produce invalid results. |

#### `-v`, `--verbose`

Equivalent to `--log-level DEBUG`. Enables detailed logging output showing function calls and state transitions. Also automatically switches UI to `simple` mode for better console visibility. Does not include raw ZMQ message logging.
<br/>_Flag (no value required)_

#### `-vv`, `--extra-verbose`

Equivalent to `--log-level TRACE`. Enables the most verbose logging possible, including all ZMQ messages, internal state changes, and low-level operations. Also switches UI to `simple` mode. Use for deep debugging.
<br/>_Flag (no value required)_

#### `--record-processor-service-count`, `--record-processors` `<int>`

Number of `RecordProcessor` services to spawn for parallel metric computation. Higher request rates require more processors to keep up with incoming records. If not specified, automatically determined based on worker count (typically 1-2 processors per 8 workers).
<br/>_Constraints: ≥ 1_

#### `--api-port` `<int>`

AIPerf API port (enables HTTP + WebSocket endpoints).
<br/>_Constraints: ≥ 1, ≤ 65535_

#### `--api-host` `<str>`

AIPerf API host (requires --api-port or AIPERF_API_SERVER_PORT to be set).

#### `--stats-interval` `<float>`

Interval in seconds between realtime stats publishes (dashboards and the per-tick log block). 0 disables the log block while dashboards continue to poll. Defaults to 5s under --ui dashboard, 30s otherwise. Overrides AIPERF_UI_REALTIME_METRICS_INTERVAL.
<br/>_Constraints: ≥ 0.0, ≤ 1000.0_

### ZMQ Communication

#### `--zmq-host` `<str>`

Host address for internal ZMQ TCP communication between AIPerf services. Defaults to `127.0.0.1` (localhost) for single-machine deployments. For distributed setups, set to a reachable IP address. All internal service-to-service communication (message bus, dataset manager, workers) uses this host for TCP sockets.
<br/>_Default: `127.0.0.1`_

#### `--zmq-ipc-path` `<str>`

Directory path for ZMQ IPC (Inter-Process Communication) socket files. When using IPC transport instead of TCP, AIPerf creates Unix domain socket files in this directory for faster local communication. Auto-generated in system temp directory if not specified. Only applicable when using IPC communication backend.

#### `--zmq-dual-bind`

Select the ZMQ dual-bind communication backend (IPC + TCP). All dual-bind knobs are cluster-managed; this flag only selects the discriminator and the converter routes downstream to the default.
<br/>_Flag (no value required)_

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

#### `--name` `<str>`

Human-readable name for the benchmark job (DNS label, max 40 chars).

#### `--image` `<str>`

AIPerf container image to use for Kubernetes deployment.
<br/>_Constraints: min: 1_

#### `--image-pull-policy` `<str>`

Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `Always` |  | Every time the kubelet launches a container, it queries the registry to resolve the name to a digest. Uses cached image if digest matches, otherwise pulls the image. |
| `Never` |  | The kubelet does not try fetching the image. Startup fails if the image is not already present locally. |
| `IfNotPresent` |  | The image is pulled only if it is not already present locally. |

#### `--total-workers` `<int>`

Total number of workers, distributed across pods based on runtime.workersPerPod (default 10). E.g., --total-workers 50 = 5 pods × 10 workers. A total at or below runtime.workersPerPod runs on a single pod. Above it, a JobSet cannot express a partial final pod, so a total that is not a multiple of runtime.workersPerPod is rejected: --total-workers 25 is an error, use 20 or 30.
<br/>_Constraints: > 0_
<br/>_Default: `10`_

#### `--ttl-seconds` `<int>`

Seconds to keep pods after completion (None to disable TTL).
<br/>_Constraints: ≥ 0_
<br/>_Default: `300`_

### Kubernetes Node Placement

#### `--node-selector` `<list>`

CLI-only node selector labels (JSON object or repeated key=value).

#### `--tolerations` `<list>`

Pod tolerations as JSON object/array or repeated JSON values.

### Kubernetes Scheduling

#### `--queue-name` `<str>`

Kueue LocalQueue name for gang-scheduling. When set, the JobSet is submitted to Kueue for quota-managed admission.

#### `--priority-class` `<str>`

Kueue WorkloadPriorityClass name for scheduling priority.

### Kubernetes Metadata

#### `--annotations` `<str>`

Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE).

#### `--labels` `<str>`

Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE).

### Kubernetes Secrets

#### `--image-pull-secrets` `<list>`

Image pull secret names.

#### `--env-vars` `<str>`

Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value).

#### `--env-from-secrets` `<str>`

Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key).

#### `--secret-mounts` `<list>`

Secret volume mounts as JSON object/array or repeated JSON values.

#### `--service-account` `<str>`

Service account name for pods.

### Parameters

#### `--operator`

Output an AIPerfJob or AIPerfSweep CR (requires the operator).
<br/>_Flag (no value required)_

#### `--no-operator`

Output raw K8s manifests (Namespace, RBAC, ConfigMap, JobSet).

<hr/>

## `aiperf kube delete`

Delete a benchmark and its backing Kubernetes resources

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID or AIPerfSweep name to delete (default: last deployed job).

#### `-f`, `--force`, `--no-force`

Skip the confirmation prompt.

#### `--kind` `<str>`

Target kind when an AIPerfJob and AIPerfSweep share a name.

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube cleanup`

Bulk-remove finished benchmarks from a namespace

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

### Parameters

#### `-a`, `--all`, `--no-all`

Also remove benchmarks that are still running (they are cancelled first).

#### `-f`, `--force`, `--no-force`

Skip the confirmation prompt.

#### `--dry-run`, `--no-dry-run`

List what would be removed and exit without deleting anything.

<hr/>

## `aiperf kube shutdown`

Retire a finished benchmark's controller pod

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID whose controller should shut down (default: last deployed job).

#### `--local-port` `<int>`

Local port for the API port-forward (0 = ephemeral).
<br/>_Default: `0`_

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube cancel`

Cancel a running benchmark (patches spec.cancel on the CR)

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID or AIPerfSweep name to cancel (default: last deployed job).

#### `-v`, `--variation` `<int>`

When job_id is an AIPerfSweep name, target child variation index (0..199). Resolves to &lt;sweep>-v&lt;idx:02d>[-t&lt;trial>].

#### `-t`, `--trial` `<int>`

Trial index (0..9) within a sweep variation. Requires -v.

#### `--kind` `<str>`

Target kind when an AIPerfJob and AIPerfSweep share a name.

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube attach`

Attach to a running benchmark and stream progress

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID or AIPerfSweep name to attach to (default: last deployed job).

#### `-p`, `--port` `<int>`

Local port for port-forward (default: 0 = ephemeral).
<br/>_Default: `0`_

#### `-v`, `--variation` `<int>`

When job_id is an AIPerfSweep name, target child variation index (0..199). Resolves to &lt;sweep>-v&lt;idx:02d>[-t&lt;trial>].

#### `-t`, `--trial` `<int>`

Trial index (0..9) within a sweep variation. Requires -v.

#### `--ignore-not-found`, `--no-ignore-not-found`

Exit 0 instead of 1 when the benchmark does not exist (mirrors kubectl).

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube list`

List benchmark jobs and their status

### Parameters

#### `--job-id` `<str>`

Specific job ID to check.

#### `-A`, `--all-namespaces`, `--no-all-namespaces`

Search in all namespaces (default). Ignored when --namespace is set.
<br/>_Default: `True`_

#### `--running`, `--no-running`

Show only running jobs.

#### `--completed`, `--no-completed`

Show only completed jobs.

#### `--failed`, `--no-failed`

Show only failed jobs.

#### `-w`, `--wide`, `--no-wide`

Show additional columns (model, endpoint, error).

#### `--watch`, `--no-watch`

Refresh the list every few seconds until interrupted.

#### `--interval` `<int>`

Refresh interval in seconds (used with --watch).
<br/>_Default: `5`_

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube logs`

Retrieve logs from benchmark pods

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID or AIPerfSweep name to get logs from (default: last deployed job).

#### `--container` `<str>`

Specific container name to get logs from.

#### `-f`, `--follow`, `--no-follow`

Follow log output in real-time.

#### `--tail` `<int>`

Number of lines from the end to show.

#### `-o`, `--output` `<str>`

Directory to save log files (one per pod). Prints to stdout if not set.

#### `-v`, `--variation` `<int>`

When job_id is an AIPerfSweep name, target child variation index (0..199). Resolves to &lt;sweep>-v&lt;idx:02d>[-t&lt;trial>].

#### `-t`, `--trial` `<int>`

Trial index (0..9) within a sweep variation. Requires -v.

#### `--ignore-not-found`, `--no-ignore-not-found`

Exit 0 instead of 1 when the benchmark does not exist (mirrors kubectl).

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube results`

Retrieve benchmark results

### Parameters

#### `--job-id` `<str>`

The AIPerf job ID or AIPerfSweep name to get results from (default: last deployed job).

#### `--output` `<str>`

Output directory for results (default: ./artifacts/{name}).

#### `--from-pods`, `--no-from-pods`

Retrieve results from benchmark pods instead of the operator, via the controller API. Only --summary-only adds a kubectl cp fallback.

#### `-a`, `--all`, `--summary-only`

Download all artifacts (with --from-pods: controller API only, no fallback). Use --summary-only to download only summary results, which with --from-pods tries the controller API first and falls back to kubectl cp.
<br/>_Flag (no value required)_
<br/>_Default: `True`_

#### `--shutdown`, `--no-shutdown`

Shut down the API service after downloading results. Only takes effect with --from-pods.

#### `--port` `<int>`

Local port for API port-forward (default: 0 = ephemeral).
<br/>_Default: `0`_

#### `--operator-namespace` `<str>`

Namespace where the operator is deployed. Auto-detected (cluster-wide pod search) when omitted.

#### `--run` `<str>`

Pin to a specific historical run (epoch from `aiperf kube results list-runs`). Default: latest.

#### `-v`, `--variation` `<int>`

When job_id is an AIPerfSweep name, target child variation index (0..199). Resolves to &lt;sweep>-v&lt;idx:02d>[-t&lt;trial>] and downloads that single child instead of the whole sweep.

#### `-t`, `--trial` `<int>`

Trial index (0..9) within a sweep variation. Requires -v.

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

<hr/>

## `aiperf kube show`

Render an AIPerfJob CR with Jinja2/env-vars resolved

### `-f`, `--path` `<str>` _(Required)_

Path to an AIPerfJob YAML file.

<hr/>

## `aiperf kube debug`

Run diagnostic analysis on a deployment

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

### Parameters

#### `-j`, `--job-id` `<str>`

Specific AIPerf job ID or AIPerfSweep name to diagnose.

#### `-v`, `--verbose`, `--no-verbose`

Show detailed output including pod logs.

#### `-A`, `--all-namespaces`, `--no-all-namespaces`

Inspect all namespaces with AIPerf deployments.

#### `--variation` `<int>`

When --job-id is an AIPerfSweep name, target child variation index (0..199). Resolves to &lt;sweep>-v&lt;idx:02d>[-t&lt;trial>]. Note: -v is reserved for --verbose; use the long form here.

#### `-t`, `--trial` `<int>`

Trial index (0..9) within a sweep variation. Requires --variation.

<hr/>

## `aiperf kube preflight`

Run pre-flight checks against the target Kubernetes cluster

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

### Parameters

#### `-i`, `--image` `<str>`

Container image to verify accessibility.

#### `--image-pull-secret`, `--image-pull-secrets` `<list>`

Image pull secret name to verify (repeat for multiple secrets).

#### `--secret`, `--secrets` `<list>`

Referenced Kubernetes secret name to verify (repeat for multiple secrets).

#### `-e`, `--endpoint-url` `<str>`

LLM endpoint URL to test connectivity.

#### `-w`, `--workers` `<int>`

Planned number of worker pods (for resource projection).
<br/>_Default: `1`_

#### `--node-selector` `<list>`

Node selector labels as JSON or repeated key=value values.

#### `--tolerations` `<list>`

Pod tolerations as JSON objects or arrays.

#### `-o`, `--output` `<str>`

Output format: "text" for human-readable, "json" for machine-parseable.
<br/>_Default: `text`_

<hr/>

## `aiperf kube dashboard`

Open the operator results server UI in your browser

### Kubernetes

#### `--kubeconfig` `<str>`

Path to kubeconfig file (defaults to ~/.kube/config or KUBECONFIG env).

#### `--kube-context` `<str>`

Kubernetes context to use (defaults to current context in kubeconfig).

#### `-n`, `--namespace` `<str>`

Kubernetes namespace for the benchmark (required; inherited from the current kubeconfig context when not passed).

### Parameters

#### `--port` `<int>`

Local port to bind (default: 0 = ephemeral).
<br/>_Default: `0`_

#### `--operator-namespace` `<str>`

Namespace where the operator is deployed. Auto-detected (cluster-wide pod search) when omitted.

#### `--no-browser`, `--no-no-browser`

Print the URL instead of opening a browser.

<hr/>

## `aiperf profile`

Run the Profile subcommand.

Benchmark generative AI models and measure performance metrics including throughput, latency, token statistics, and resource utilization.

**Examples:**

```bash
# Basic profiling with streaming
aiperf profile --model Qwen/Qwen3-0.6B --url localhost:8000 --endpoint-type chat --streaming

# Concurrency-based benchmarking
aiperf profile --model your_model --url localhost:8000 --concurrency 10 --request-count 100

# Request rate benchmarking (Poisson distribution)
aiperf profile --model your_model --url localhost:8000 --request-rate 5.0 --benchmark-duration 60

# Time-based benchmarking with grace period
aiperf profile --model your_model --url localhost:8000 --benchmark-duration 300 --benchmark-grace-period 30

# Custom dataset with fixed schedule replay
aiperf profile --model your_model --url localhost:8000 --input-file trace.jsonl --fixed-schedule

# Multi-turn conversations with ShareGPT dataset
aiperf profile --model your_model --url localhost:8000 --public-dataset sharegpt --num-sessions 50

# Goodput measurement with SLOs
aiperf profile --model your_model --url localhost:8000 --goodput "request_latency:250 inter_token_latency:10"
```

### Endpoint

#### `-m`, `--model-names`, `--model` `<list>`

Model name(s) to be benchmarked. Can be a comma-separated list or a single model name.

#### `--model-selection-strategy` `<str>`

When multiple models are specified, this is how a specific model should be assigned to a prompt. round_robin: nth prompt in the list gets assigned to n-mod len(models). random: assignment is uniformly random.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `round_robin` | _default_ | Cycle through models in order. The nth prompt is assigned to model at index (n mod number_of_models). |
| `random` |  | Randomly select a model for each prompt using uniform distribution. |
| `weighted` |  | Select a model with probability proportional to a per-model weight. |

#### `--custom-endpoint`, `--endpoint` `<str>`

Set a custom API endpoint path (e.g., `/v1/custom`, `/my-api/chat`). By default, endpoints follow OpenAI-compatible paths like `/v1/chat/completions`. Use this option to override the default path for non-standard API implementations.

#### `--endpoint-type` `<str>`

The API endpoint type to benchmark. Determines request/response format and supported features. Common types: `chat` (multi-modal conversations), `embeddings` (vector generation), `completions` (text completion). See enum documentation for all supported endpoint types.
<br/>_Choices: [`audio_transcription`, `chat`, `cohere_rankings`, `completions`, `responses`, `messages`, `chat_embeddings`, `embeddings`, `hf_tei_rankings`, `huggingface_generate`, `image_generation`, `image_edit`, `video_generation`, `image_retrieval`, `nim_embeddings`, `nim_rankings`, `solido_rag`, `raw`, `template`]_
<br/>_Default: `chat`_

#### `--streaming`

Enable streaming responses. When enabled, the server streams tokens incrementally as they are generated. Automatically disabled if the selected endpoint type does not support streaming. Enables measurement of time-to-first-token (TTFT) and inter-token latency (ITL) metrics.
<br/>_Flag (no value required)_

#### `--allow-empty-content`

Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.
<br/>_Flag (no value required)_

#### `-u`, `--url` `<list>`

Base URL(s) of the API server(s) to benchmark. Multiple URLs can be specified for load balancing across multiple instances (e.g., `--url http://server1:8000 --url http://server2:8000`). The endpoint path is automatically appended based on `--endpoint-type` (e.g., `/v1/chat/completions` for `chat`). URLs that do not include a scheme (no `://`) have `http://` prepended automatically.
<br/>_Constraints: min: 1_
<br/>_Default: `['http://localhost:8000']`_

#### `--url-strategy` `<str>`

Strategy for selecting URLs when multiple `--url` values are provided. 'round_robin' (default): distribute requests evenly across URLs in sequential order.
<br/>_Choices: [`round_robin`]_
<br/>_Default: `round_robin`_

#### `--url-header` `<list>`

HTTP header to send only to one `--url` target, as `INDEX:Header:Value`, where `INDEX` is the 0-based position of the URL in the `--url` list. Can be specified multiple times. Global `--header` values still apply to every target; on a name clash (case-insensitive) the per-URL value wins. Repeated identical URLs stay distinct targets, so `--url http://localhost:8000 --url http://localhost:8000 --url-header 0:X-data-parallel-rank:0 --url-header 1:X-data-parallel-rank:1` pins each round-robin target to a vLLM data-parallel rank. Values are sent as given (never coerced). Credential-bearing header names are rejected here; pass credentials with `--header` or `--api-key`.

#### `--request-timeout-seconds` `<float>`

Maximum time in seconds to wait for each HTTP request to complete, including connection establishment, request transmission, and response receipt. Applies to both streaming and non-streaming requests. Requests exceeding this timeout are cancelled and recorded as failures.
<br/>_Constraints: > 0_
<br/>_Default: `21600`_

#### `--wait-for-model-timeout` `<float>`

Seconds to wait for endpoint readiness before benchmarking (0 = skip). Sends a real inference request to verify the model is loaded and can generate output.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--wait-for-model-mode` `<str>`

How readiness probes the endpoint: 'models' checks /v1/models, 'inference' sends a canned one-token inference request, and 'both' runs the models check before inference.
<br/>_Default: `inference`_

#### `--wait-for-model-interval` `<float>`

Seconds between endpoint readiness probe attempts.
<br/>_Constraints: > 0.0_
<br/>_Default: `5.0`_

#### `--reset-kv-cache`

Enable once-per-cell KV-cache reset via POST to the endpoint.
<br/>_Flag (no value required)_

#### `--reset-kv-cache-timeout-seconds` `<float>`

Timeout seconds for reset_kv_cache control requests.
<br/>_Constraints: > 0_

#### `--reset-kv-cache-path` `<str>`

Relative path for reset_kv_cache (default /reset_prefix_cache).

#### `--server-profiler`

Enable server profiler start/stop around profiling phases.
<br/>_Flag (no value required)_

#### `--server-profiler-url` `<list>`

Profiler control server URL(s), separate from inference URLs. Repeat for multiple servers. Defaults to the inference endpoint origins.
<br/>_Constraints: min: 1_

#### `--server-profiler-start-body` `<str>`

JSON object sent with profiler start requests, such as '{"num_steps":20,"output_dir":"/tmp/profiles"}'. Defaults to an empty request body.

#### `--server-profiler-timeout-seconds` `<float>`

Timeout seconds for server_profiler control requests.
<br/>_Constraints: > 0_

#### `--server-profiler-start-path` `<str>`

Relative path for profiler start (default /start_profile).

#### `--server-profiler-stop-path` `<str>`

Relative path for profiler stop (default /stop_profile).

#### `--api-key` `<str>`

API authentication key for the endpoint. When provided, automatically included in request headers as `Authorization: Bearer <api_key>`.

#### `--transport`, `--transport-type` `<str>`

Transport protocol to use for API requests. If not specified, auto-detected from the URL scheme (`http`/`https` -> `TransportType.HTTP`). `http` uses aiohttp with connection pooling, TCP optimization, and Server-Sent Events (SSE) for streaming. `sagemaker` invokes AWS SageMaker Runtime and is normally derived from `--sagemaker-endpoint-name` rather than set here. Explicit override rarely needed.
<br/>_Choices: [`http`, `sagemaker`]_

#### `--aws-region` `<str>`

AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4`.

#### `--aws-profile` `<str>`

Named AWS credentials profile. Unset uses botocore's default credential chain (environment variables, EC2/ECS instance role, `~/.aws/credentials` default profile).

#### `--auth-type` `<str>`

Request signing method for authentication. When set, the selected `request_signer` plugin signs every HTTP request. Replaces Bearer token auth (`--api-key` is ignored when `--auth-type` is set).
<br/>_Choices: [`sigv4`]_

#### `--aws-service` `<str>`

SigV4 signing name -- the credential scope the signature is bound to (e.g. `execute-api`, `sagemaker`, `bedrock`). This is the service's *signing name*, which is not always its API id: the `sagemaker-runtime` API signs as `sagemaker`, and `bedrock-runtime` signs as `bedrock`. Required when `--auth-type sigv4`, unless the selected transport declares which AWS API it speaks -- then the scope is resolved from botocore's own service model and this flag is only an override.

#### `--sagemaker-endpoint-name` `<str>`

Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.

#### `--sagemaker-target-model` `<str>`

SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.

#### `--sagemaker-inference-component-name` `<str>`

SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.

#### `--sagemaker-target-variant` `<str>`

SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.

#### `--use-legacy-max-tokens`

Use the legacy 'max_tokens' field instead of 'max_completion_tokens' in request payloads. The OpenAI API now prefers 'max_completion_tokens', but some older APIs or implementations may require 'max_tokens'.
<br/>_Flag (no value required)_

#### `--use-server-token-count`

Use server-reported token counts from API usage fields instead of client-side tokenization. When enabled, tokenizers are still loaded (needed for dataset generation) but tokenizer.encode() is not called for computing metrics. Token count fields will be None if the server does not provide usage information. For OpenAI-compatible streaming endpoints (chat/completions), stream_options.include_usage is automatically configured when this flag is enabled.
<br/>_Flag (no value required)_

#### `--per-chunk-usage`

Request per-chunk token usage on streaming responses by setting stream_options.continuous_usage_stats, so the server reports cumulative usage on every chunk instead of only the final one. This lets inter-token latency subtract the first content chunk's real token count (fixing TPS/user inflation when a server bundles multiple tokens into the first streamed chunk). Requires a server that supports continuous_usage_stats (e.g. vLLM, TRT-LLM); strict OpenAI rejects it. Requires --use-server-token-count.
<br/>_Flag (no value required)_

#### `--connection-reuse-strategy` `<str>`

Transport connection reuse strategy. 'pooled' (default): connections are pooled and reused across all requests. 'never': new connection for each request, closed after response. 'sticky-user-sessions': connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `pooled` | _default_ | Connections are pooled and reused across all requests |
| `never` |  | New connection for each request, closed after response |
| `sticky-user-sessions` |  | Connection persists across turns of a multi-turn conversation, closed on final turn (enables sticky load balancing) |

#### `--download-video-content`

For video generation endpoints, download the video content after generation completes. When enabled, request latency includes the video download time. When disabled (default), only generation time is measured.
<br/>_Flag (no value required)_

#### `--request-content-type` `<str>`

Content type for request body serialization. By default, requests are sent as 'application/json'. Set to 'multipart/form-data' for servers that require form-encoded requests (e.g., vLLM video generation endpoints).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `application/json` |  | Standard JSON encoding. Default for all endpoints. |
| `multipart/form-data` |  | Multipart form encoding. Required by some video generation servers (e.g., vLLM). |

#### `--session-header` `<str>`

HTTP header name used to carry the per-session affinity identifier. When set, replaces the default `X-Correlation-ID` header with the provided name (e.g., `--session-header X-Session-ID`).

#### `--uuid-and-strip`

Enable AIPerf-managed image stripping for vLLM's multimodal processor cache. Dataset-authored image UUIDs, including UUID-only cache references, always pass through on the chat endpoint; this flag only strips repeated content after AIPerf observes it in the same session. Automatic stripping supports only single_turn datasets with session_id-grouped rows; multi_turn is rejected. The server cache must cover the working set, and requests in a session must reach a replica that retains earlier UUIDs.
<br/>_Flag (no value required)_

### Tokenizer

#### `--tokenizer` `<str>`

HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses. Accepts model names (e.g., `meta-llama/Llama-2-7b-hf`), filesystem paths to tokenizer files, or `builtin` for a zero-network-access tokenizer backed by tiktoken (o200k_base encoding). If not specified, defaults to the value of `--model-names`. If `--tokenizer` is not set and the model name looks like an obvious placeholder (e.g. `mock-model`, `test-model`, `fake-model`), AIPerf substitutes `builtin` automatically and emits a warning. Essential for accurate token-based metrics (input/output token counts, token throughput).

#### `--tokenizer-revision` `<str>`

Specific tokenizer version to load from HuggingFace Hub. Can be a branch name (e.g., `main`), tag name (e.g., `v1.0`), or full commit hash. Ensures reproducible tokenization across runs by pinning to a specific version. Defaults to `main` branch if not specified.
<br/>_Default: `main`_

#### `--tokenizer-trust-remote-code`

Allow execution of custom Python code from HuggingFace Hub tokenizer repositories. Required for tokenizers with custom implementations not in the standard `transformers` library. **Security Warning**: Only enable for trusted repositories, as this executes arbitrary code. Unnecessary for standard tokenizers.
<br/>_Flag (no value required)_

#### `--apply-chat-template`

Apply the HuggingFace tokenizer's chat template when counting input tokens. When enabled: synthetic ISL is compensated for chat-template wrapping (BOS, role headers, EOT, generation-prompt suffix) and the record processor reports ISL using `apply_chat_template(tokenize=True, add_generation_prompt=True)` for chat-shape payloads. When disabled (default), both paths use bare-text encoding, so reported ISL matches the prompt content the user asked for and ignores template overhead. Requires an HF tokenizer with a chat template configured; no-ops on tiktoken / un-templated models.
<br/>_Flag (no value required)_

### Input

#### `--extra-inputs` `<list>`

Additional input parameters to include in every API request payload. Specify as `key:value` pairs (e.g., `--extra-inputs temperature:0.7 top_p:0.9`) or as JSON string (e.g., `'{"temperature": 0.7}'`). These parameters are merged with request-specific inputs and sent directly to the endpoint API.

#### `-H`, `--header` `<list>`

Custom HTTP headers to include with every request. Specify as `Header:Value` pairs (e.g., `--header X-Custom-Header:value`) or as JSON string. Can be specified multiple times. Useful for custom authentication, tracking, or API-specific requirements. Combined with auto-generated headers (e.g., `Authorization` from `--api-key`).

#### `--input-file` `<str>`

Path to file or directory containing benchmark dataset, or a remote reference (`hf://<org>/<repo>[@<rev>][/<path>]`, `s3://<bucket>/<key>`, `https://...`) downloaded into a local cache before the run. Required when using `--custom-dataset-type`. Supported formats depend on dataset type: JSONL for `single_turn`/`multi_turn`, JSONL for `mooncake_trace`/`bailian_trace` (timestamped traces), Parquet for `baseten_trace`, directories for `random_pool`. File is parsed according to `--custom-dataset-type` specification.

#### `--public-dataset` `<str>`

Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`). AIPerf automatically downloads and parses these datasets. Mutually exclusive with `--custom-dataset-type`. Run `aiperf plugins public_dataset_loader` to list available datasets. Use `--hf-subset` to override the HuggingFace subset/config for HF-backed datasets.
<br/>_Choices: [`exgentic_v2`, `exgentic`, `sharegpt`, `aimo`, `mmstar`, `mmvu`, `vision_arena`, `llava_onevision`, `aimo_aime`, `aimo_numina_cot`, `aimo_numina_1_5`, `spec_bench`, `spec_al_gsm8k`, `spec_al_math500`, `spec_al_humaneval`, `spec_al_mbpp`, `spec_al_mtbench`, `instruct_coder`, `blazedit_5k`, `blazedit_10k`, `librispeech`, `voxpopuli`, `gigaspeech`, `ami`, `spgispeech`, `semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents`, `semianalysis_cc_traces_weka_with_subagents`, `semianalysis_cc_traces_weka_with_subagents_256k`, `semianalysis_cc_traces_weka_with_subagents_060226`, `semianalysis_cc_traces_weka_with_subagents_060226_256k`, `semianalysis_cc_traces_weka_with_subagents_060526`, `semianalysis_cc_traces_weka_with_subagents_060526_256k`, `semianalysis_cc_traces_weka_with_subagents_060826`, `semianalysis_cc_traces_weka_with_subagents_060826_256k`, `semianalysis_cc_traces_weka_061326`, `semianalysis_cc_traces_weka_061326_256k`, `semianalysis_cc_traces_weka_061526`, `semianalysis_cc_traces_weka_061526_256k`, `semianalysis_cc_traces_weka_062126`, `semianalysis_cc_traces_weka_062126_256k`, `weka_hf`, `mooncake_hf`, `speed_bench_qualitative`, `speed_bench_coding`, `speed_bench_humanities`, `speed_bench_math`, `speed_bench_multilingual`, `speed_bench_qa`, `speed_bench_rag`, `speed_bench_reasoning`, `speed_bench_roleplay`, `speed_bench_stem`, `speed_bench_summarization`, `speed_bench_writing`, `speed_bench_throughput_1k`, `speed_bench_throughput_1k_low_entropy`, `speed_bench_throughput_1k_mixed`, `speed_bench_throughput_1k_high_entropy`, `speed_bench_throughput_2k`, `speed_bench_throughput_2k_low_entropy`, `speed_bench_throughput_2k_mixed`, `speed_bench_throughput_2k_high_entropy`, `speed_bench_throughput_8k`, `speed_bench_throughput_8k_low_entropy`, `speed_bench_throughput_8k_mixed`, `speed_bench_throughput_8k_high_entropy`, `speed_bench_throughput_16k`, `speed_bench_throughput_16k_low_entropy`, `speed_bench_throughput_16k_mixed`, `speed_bench_throughput_16k_high_entropy`, `speed_bench_throughput_32k`, `speed_bench_throughput_32k_low_entropy`, `speed_bench_throughput_32k_mixed`, `speed_bench_throughput_32k_high_entropy`, `speed_bench_throughput_100k`, `speed_bench_throughput_100k_low_entropy`, `speed_bench_throughput_100k_mixed`, `speed_bench_throughput_100k_high_entropy`, `h_cua_perf`]_

#### `--hf-subset` `<str>`

HuggingFace dataset subset/config name to override the plugin default (e.g. `sharegpt4o`). Only applies when using `--public-dataset` with a HuggingFace-backed loader. Takes priority over the subset defined in the plugin registry.

#### `--hf-mooncake-dataset` `<str>`

HuggingFace repository for the Mooncake trajectory loader. Auto-selects --public-dataset mooncake_hf. Cannot be combined with another public dataset or a custom dataset. With --config, set the repository in YAML.

#### `--hf-mooncake-split` `<str>`

HuggingFace split for mooncake_hf (e.g. train or test). Defaults to test. Only supported by --public-dataset mooncake_hf.

#### `--mooncake-trace-to-hf-mapping` `<list>`

Map a Mooncake trace field to a dotted HuggingFace column path: MOONCAKE_FIELD=HF_COLUMN. Repeat for messages, session_id, tools, output_length, extra, or extra.PARAMETER. Only supported by mooncake_hf. Unmapped fields use canonical column names.

#### `--hf-weka-dataset` `<str>`

HuggingFace dataset repo for the generic Weka loader (e.g. `semianalysisai/cc-traces-weka-061526`). Passing this auto-selects `--public-dataset weka_hf`, so the repo flag works on its own; setting it alongside any other `--public-dataset` or `--custom-dataset-type` is an error. Pinned Weka public dataset aliases keep their registry-defined repo names.

#### `--weka-nested-timestamp-basis` `<str>`

Interpretation of timestamps inside Weka subagent entries. 'absolute' treats them as root-trace timestamps, 'relative' adds the subagent marker timestamp, and 'auto' selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known.
<br/>_Default: `auto`_

#### `--dataset-filter` `<list>`

Dataset-specific filter in key=value form. Repeat for multiple filters. Only supported by public datasets that declare filter support.

#### `--custom-dataset-type` `<str>`

Format specification for custom dataset provided via `--input-file`. Determines parsing logic and expected file structure. Options: `single_turn` (JSONL with single exchanges), `multi_turn` (JSONL with conversation history), `tracelab` (TraceLab agentic-coding corpus, JSONL or gzipped JSONL), `mooncake_trace`/`bailian_trace`/`baseten_trace` (timestamped trace files), `random_pool` (directory of reusable prompts; when using `random_pool`, `--conversation-num` defaults to 100 if not specified; batch sizes > 1 sample each modality independently from a flat pool and do not preserve per-entry associations - use `single_turn` if paired modalities must stay together). Requires `--input-file`. Mutually exclusive with `--public-dataset`.
<br/>_Choices: [`burst_gpt_trace`, `bailian_trace`, `baseten_trace`, `mooncake_trace`, `h_cua_perf`, `raw_payload`, `inputs_json`, `dag_jsonl`, `sagemaker_data_capture`, `multi_turn`, `random_pool`, `single_turn`, `speed_bench_qualitative`, `speed_bench_throughput_1k`, `speed_bench_throughput_2k`, `speed_bench_throughput_8k`, `speed_bench_throughput_16k`, `speed_bench_throughput_32k`, `speed_bench_throughput_100k`, `tracelab`, `weka_trace`]_

#### `--ignore-trace-delays`

Strip per-turn timestamps and inter-turn delays from trace datasets at load time. With this flag, Turn.timestamp and Turn.delay are emitted as None so concurrency / request-rate timing modes dispatch turns back-to-back instead of reproducing the recorded user think-time gaps. No effect under `--fixed-schedule` (timestamps drive that mode before they could be ignored -- combine with `--no-fixed-schedule` if you want both behaviors).
<br/>_Flag (no value required)_

#### `--use-think-time-only`

For weka_trace inputs, emit Turn.delay using only the recorded per-request `think_time` (client-side delay before each request) instead of the full `t_curr - t_prev` inter-request delta. Compresses replay wall time against zero-latency mocks because the recorded `api_time` portion of each gap is dropped. Mirrors kv-cache-tester's default `--timing-strategy think-only`. Falls back to the full delta for turns whose recorded `think_time` is null. Mutually exclusive with `--ignore-trace-delays`. No effect on non-weka trace loaders. Under fixed-schedule replay the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace it therefore suppresses fixed-schedule auto-promotion, and passing an explicit --fixed-schedule alongside it wins and the flag is ignored.
<br/>_Flag (no value required)_

#### `--max-context-length` `<int>`

Maximum peak prompt+output context length (tokens) per Weka root trace. Weka loaders (--custom-dataset-type weka_trace or a weka --public-dataset) drop whole traces whose *recorded* peak exceeds this ceiling at load time (filter-then-cap before --num-dataset-entries). Not a DatasetManager tokenize filter; rejected for non-Weka formats.
<br/>_Constraints: ≥ 1_

#### `--dataset-sampling-strategy` `<str>`

Strategy for selecting entries from dataset during benchmarking. `sequential`: Iterate through dataset in order, wrapping to start after end. `random`: Randomly sample with replacement (entries may repeat before all are used). `shuffle`: Shuffle dataset and iterate without replacement, re-shuffling after exhaustion. Default behavior depends on dataset type (e.g., `sequential` for traces, `shuffle` for synthetic).
<br/>_Choices: [`random`, `sequential`, `shuffle`]_

#### `--allow-dataset-wrap`, `--no-allow-dataset-wrap`

Allow weka/agentic replay to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool. Defaults to False: over-subscription fails unless wrapping is explicitly enabled or an active --cache-bust target already keeps repeated-trace traffic distinct.

#### `--random-seed` `<int>`

Random seed for deterministic data generation. When set, makes synthetic prompts, sampling, delays, and other random operations reproducible across runs. Essential for A/B testing and debugging. Uses system entropy if not specified. Initialized globally at config creation.
<br/>_Constraints: ≥ 0_

#### `--trace-session-sample-ratio` `<float>`

Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set. Only supported by the baseten_trace loader.
<br/>_Constraints: > 0.0, ≤ 1.0_

#### `-f`, `--config` `<str>`

Path to a YAML configuration file. CLI flags override values from the config file. A flag that cannot be applied on top of a config file is rejected by name rather than ignored, so a run never silently differs from what was asked for.

### Fixed Schedule

#### `--fixed-schedule`

Run requests according to timestamps specified in the input dataset. When enabled, AIPerf replays the exact timing pattern from the dataset. This mode is automatically enabled for trace datasets.
<br/>_Flag (no value required)_

#### `--no-fixed-schedule`

Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps. By default a trace input (e.g. mooncake_trace) with timestamps in the first record auto-promotes the profiling phase to fixed_schedule; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. --ignore-trace-delays and --use-think-time-only also suppress promotion, because both say the recorded timeline should not be replayed. Pass --no-fixed-schedule to keep the user-selected timing mode (e.g. concurrency, request_rate) and ignore the trace timestamps.

#### `--fixed-schedule-auto-offset`

Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0. When enabled, benchmark starts immediately with the timing pattern preserved. When disabled, timestamps are used as absolute offsets from benchmark start. Mutually exclusive with `--fixed-schedule-start-offset`.
<br/>_Flag (no value required)_

#### `--fixed-schedule-start-offset` `<int>`

Start offset in milliseconds for fixed schedule replay. Skips all requests before this timestamp, allowing benchmark to start from a specific point in the trace. Requests at exactly the start offset are included. Useful for analyzing specific time windows. Mutually exclusive with `--fixed-schedule-auto-offset`. Must be ≤ `--fixed-schedule-end-offset` if both specified.
<br/>_Constraints: ≥ 0_

#### `--fixed-schedule-end-offset` `<int>`

End offset in milliseconds for fixed schedule replay. Stops issuing requests after this timestamp, allowing benchmark of specific trace subsets. Requests at exactly the end offset are included. Defaults to last timestamp in dataset. Must be ≥ `--fixed-schedule-start-offset` if both specified.
<br/>_Constraints: ≥ 0_

### Goodput

#### `--goodput` `<str>`

Specify service level objectives (SLOs) for goodput as space-separated 'KEY:VALUE' pairs, where KEY is a metric tag and VALUE is a number in the metric's display unit (falls back to its base unit if no display unit is defined). Examples: 'request_latency:250' (ms), 'inter_token_latency:10' (ms), `output_token_throughput_per_user:600` (tokens/s). Only metrics applicable to the current endpoint/config are considered. For more context on the definition of goodput, refer to DistServe paper: https://arxiv.org/pdf/2401.09670 and the blog: https://hao-ai-lab.github.io/blogs/distserve.

### Conversation Input

#### `--conversation-num`, `--num-conversations`, `--num-sessions` `<str>`

The total number of unique conversations to generate. Each conversation represents a single request session between client and server. Supported on synthetic mode and the custom random_pool dataset. The number of conversations will be used to determine the number of entries in both the custom random_pool and synthetic datasets and will be reused until benchmarking is complete. Pass a comma-separated list (e.g. `--num-conversations 50,100,200`) to sweep over session-bounded run lengths; the converter promotes the list to a sweep on phases.profiling.sessions before AIPerfConfig validation. The synthetic dataset pool is sized to max(list) so every variation has its full unique-session set.

#### `--num-dataset-entries`, `--num-prompts` `<int>`

Total number of unique entries to generate for the dataset. Each entry represents one user message that can be used as a turn in conversations. Entries are reused across conversations and turns according to `--dataset-sampling-strategy`. Higher values provide more diversity.
<br/>_Constraints: ≥ 1_
<br/>_Default: `100`_

#### `--conversation-turn-mean`, `--session-turns-mean` `<int>`

Mean number of request-response turns per conversation. Each turn consists of a user message and model response. Turn counts follow normal distribution around this mean (±`--conversation-turn-stddev`). Set to 1 for single-turn interactions. Multi-turn conversations enable testing of context retention and conversation history handling. Pass a comma-separated list (e.g. `--conversation-turn-mean 1,3,8`) to sweep over multiple turn-mean values; the converter promotes the list to a sweep on datasets.main.turns.mean before AIPerfConfig validation.
<br/>_Default: `1`_

#### `--conversation-turn-stddev`, `--session-turns-stddev` `<int>`

Standard deviation for number of turns per conversation. Creates variability in conversation lengths, simulating diverse interaction patterns (quick questions vs. extended dialogues). Turn counts follow normal distribution. Set to 0 for uniform conversation lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--conversation-turn-delay-mean`, `--session-turn-delay-mean` `<float>`

Mean parameter in milliseconds for the normal distribution of delays between consecutive turns. Simulates user think time between receiving a response and sending the next message. Negative draws are resampled. Only applies to multi-turn conversations (`--conversation-turn-mean` > 1). Set both this value and `--conversation-turn-delay-stddev` to 0 for back-to-back turns. With positive stddev, a mean of 0 still produces positive delays.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-stddev`, `--session-turn-delay-stddev` `<float>`

Standard deviation for turn delays in milliseconds. Creates variability in user think time between conversation turns. Delays follow normal distribution. Set to 0 for deterministic delays. Models realistic human interaction patterns with variable response times.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--conversation-turn-delay-ratio`, `--session-delay-ratio` `<float>`

Multiplier for scaling all turn delays within conversations. Applied after mean/stddev calculation: `actual_delay = calculated_delay × ratio`. Use to proportionally adjust timing without changing distribution shape. Values &lt; 1 speed up conversations, > 1 slow them down. Set to 0 to eliminate delays entirely.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1.0`_

#### `--inter-turn-delay-cap-seconds` `<float>`

Clamp per-turn replay delays to at most this many seconds; ``None`` disables the cap. Honored by the DAG JSONL loader and the baseten_trace loader's closed-loop think-times; the clamp count is reported at end of load. Maps to FileDataset ``inter_turn_delay_cap_seconds``.
<br/>_Constraints: ≥ 0.0_

#### `--end-conversation-on-truncation`, `--no-end-conversation-on-truncation`

End a multi-turn conversation after any turn the server truncated at the output-token cap (`finish_reason=length`, Anthropic `stop_reason=max_tokens`, or an incomplete Responses API reply) and skip its remaining turns. The truncated turn is still measured. Follow-up prompts assume a complete prior answer, so sending them after a cut-off reply measures off-distribution generations. Default: on for SPEED-Bench qualitative datasets (public `speed_bench_qualitative` and `speed_bench_<category>`, custom `speed_bench_qualitative`) and `spec_al_mtbench`, off otherwise. Counts of ended conversations and skipped turns (per conversation session) are logged and written to `profile_export_aiperf.json`. Conflicts with `--extra-inputs ignore_eos:true`, which truncates every turn. Rejected at startup for DAG datasets and agentic replay. Maps to the dataset's ``end_conversation_on_truncation``.

#### `--max-idle-gap-cap-seconds` `<float>`

Collapse idle gaps between consecutive requests (across all sessions) to at most this many seconds, so a sparse or session-sampled trace does not replay dead air; ``None`` disables the cap. The cap is in replay wall-clock seconds, applied after --replay-speedup compression, so it bounds actual benchmark idle time regardless of speedup. Only supported by the baseten_trace loader. Maps to FileDataset ``max_idle_gap_cap_seconds``.
<br/>_Constraints: > 0.0_

#### `--replay-speedup` `<float>`

Trace replay wall-clock compression (10 = 10x faster than recorded): divides normalized timestamps and inter-turn delays; ``None`` = real time. Unlike synthesis speedup_ratio, hash_ids stay untouched (KV-cache fidelity). Only supported by the baseten_trace loader. Maps to FileDataset ``replay_speedup``.
<br/>_Constraints: > 0.0_

#### `--open-loop-replay`, `--no-open-loop-replay`

Open-loop replay (the default): each session starts at its absolute, speedup-scaled recorded timestamp; continuation turns fire at max(recorded timestamp, prior-turn completion). Pass `--no-open-loop-replay` for closed-loop back-pressure: continuation turns fire a think-time (recorded start-to-start gap minus recorded e2e duration) after the prior turn completes, keeping sessions causally ordered when replayed service times differ from recorded (e.g. A/A comparisons). Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_replay``.
<br/>_Default: `True`_

#### `--open-loop-strict`

In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics. Only honored by the baseten_trace loader. Maps to FileDataset ``open_loop_strict``.
<br/>_Flag (no value required)_

#### `--omit-kv-hints`

Drop recorded KV-cache hints (``hash_ids``, ``block_size``) from replayed request bodies, for strict frontends that reject unknown parameters. Only honored by the baseten_trace loader. Maps to FileDataset ``omit_kv_hints``.
<br/>_Flag (no value required)_

#### `--force-min-tokens`, `--no-force-min-tokens`

Pin ``min_tokens`` to the recorded output length so replayed generations match recorded lengths; pass `--no-force-min-tokens` to let EOS end generations naturally (some servers reject ``min_tokens``). Only honored by the baseten_trace loader. Maps to FileDataset ``force_min_tokens``.
<br/>_Default: `True`_

### Prompt

#### `-b`, `--prompt-batch-size`, `--batch-size-text`, `--batch-size` `<int>`

Number of text inputs to include in each request for batch processing endpoints. Supported by `embeddings` and `rankings` endpoint types where models can process multiple inputs simultaneously for efficiency. Set to 1 for single-input requests. Not applicable to `chat` or `completions` endpoints.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--prompt-corpus` `<str>`

Source corpus for synthetic prompt text generation. 'sonnet' uses Shakespeare sonnets. 'coding' uses realistic coding content (code, bash output, JSON, error tracebacks, git diffs). Honored only for synthesized content (synthetic datasets and count/hash-id trace loaders); verbatim formats ignore it. When unset, the active dataset loader's default applies (most loaders default to 'sonnet'; agentic-coding loaders such as weka_trace default to 'coding').

**Choices:**

| | | |
|-------|:-------:|-------------|
| `sonnet` |  | Shakespeare sonnets (default). Classic prose for filler text. |
| `coding` |  | Realistic coding content: code, bash output, JSON, error tracebacks, git diffs. |
| `random` |  | Random tokens drawn from the full tokenizer vocabulary minus special tokens. Matches vLLM bench's RandomDataset token-generation strategy. |

### Cache Bust

#### `--cache-bust` `<str>`

Where (and how) to inject a cache-bust marker. Two families: (1) RID targets (system_prefix, system_suffix, first_turn_prefix, first_turn_suffix) — inject a per-trajectory unique SHA-256 digest marker that is identical across warmup and profiling, so warmup KV-cache work transfers to profiling while preventing cross-trajectory cache sharing. Prefix variants prepend at token 0; suffix variants append after existing content. (2) Warmup-isolation targets (warmup_isolation_system, warmup_isolation_first_turn) — inject a constant '[warmup]' marker only during the WARMUP phase; profiling sees no marker (fully cold start or system-pre-warmed). Incompatible with agentic_replay timing mode. 'none' disables the feature (default). See [cache-bust.md](reference/cache-bust.md) for detailed semantics, trade-offs, and examples.
<br/>_Choices: [`none`, `system_prefix`, `system_suffix`, `first_turn_prefix`, `first_turn_suffix`, `warmup_isolation_system`, `warmup_isolation_first_turn`]_
<br/>_Default: `none`_

#### `--cache-bust-media-uuids`

Append the trajectory's RID digest to every media `uuid`, so a replay cannot hit vLLM's multimodal cache entries from an earlier play. Requires a RID --cache-bust target and --endpoint-type chat. See [cache-bust.md](reference/cache-bust.md).
<br/>_Flag (no value required)_

### Prefix Prompt

#### `--system-prompt` `<str>`

Verbatim system prompt text, identical across every conversation. Sent as a system-role message ahead of all turns. Works with both synthetic and file/public datasets; when the dataset already carries its own system message, this text is prepended to it. Tokens are additive: `--isl` continues to size the generated user prompt only. Mutually exclusive with `--system-prompt-file`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--system-prompt-file` `<str>`

Path to a UTF-8 text file holding the verbatim system prompt. Preferred over `--system-prompt` for real production prompts, which are long enough that shell quoting mangles them. Read once at startup, so a missing or unreadable file fails immediately rather than mid-run. Mutually exclusive with `--system-prompt`, `--shared-system-prompt-length`, and `--num-prefix-prompts`/`--prefix-prompt-length`.

#### `--prompt-prefix-pool-size`, `--prefix-prompt-pool-size`, `--num-prefix-prompts` `<int>`

Number of distinct prefix prompts to generate for K-V cache testing. Each prefix is prepended to user prompts, simulating cached context scenarios. Prefixes randomly selected from pool per request. Set to 0 to disable prefix prompts. Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--prompt-prefix-length`, `--prefix-prompt-length` `<int>`

The number of tokens in each prefix prompt. This is only used if `--num-prefix-prompts` is greater than zero. Note that due to the prefix and user prompts being concatenated, the number of tokens in the final prompt may be off by one.Mutually exclusive with `--shared-system-prompt-length`/`--user-context-prompt-length`.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--shared-system-prompt-length` `<int>`

Length of shared system prompt in tokens. This prompt is identical across all sessions and appears as a system message. Mutually exclusive with `--prefix-prompt-length`/`--prefix-prompt-pool-size`.
<br/>_Constraints: ≥ 1_

#### `--user-context-prompt-length` `<int>`

Length of per-session user context prompt in tokens. Each dataset entry gets a unique user context prompt. Requires --num-dataset-entries to be specified. Mutually exclusive with --prefix-prompt-length/--prefix-prompt-pool-size.
<br/>_Constraints: ≥ 1_

### Input Sequence Length (ISL)

#### `--prompt-input-tokens-mean`, `--synthetic-input-tokens-mean`, `--isl` `<int>`

Mean number of tokens for synthetically generated input prompts. AIPerf generates prompts with lengths following a normal distribution around this mean (±`--prompt-input-tokens-stddev`). Applies only to synthetic datasets, not custom or public datasets. Pass a comma-separated list (e.g. `--isl 128,512,2048`) to sweep over multiple input lengths; the converter promotes the list to a sweep on datasets.main.prompts.isl.mean before AIPerfConfig validation.
<br/>_Default: `550`_

#### `--prompt-input-tokens-stddev`, `--synthetic-input-tokens-stddev`, `--isl-stddev` `<float>`

Standard deviation for synthetic input prompt token lengths. Creates variability in prompt sizes when > 0, simulating realistic workloads with mixed request sizes. Lengths follow normal distribution. Set to 0 for uniform prompt lengths. Applies only to synthetic data generation. Pass a comma-separated list (e.g. `--isl-stddev 10,50,200`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode `--isl` sweep to model realistic small/medium/large traffic shapes.
<br/>_Default: `0.0`_

#### `--prompt-input-tokens-block-size`, `--synthetic-input-tokens-block-size`, `--isl-block-size` `<int>`

Token block size for hash-based prompt synthesis when dataset entries carry `hash_ids`: each `hash_id` maps to a cached block of `block_size` tokens, enabling simulation of KV-cache sharing patterns from production workloads. The total prompt length equals `(num_hash_ids - 1) * block_size + final_block_size`. With `--input-file` this overrides the trace loader's `default_block_size` plugin metadata (16 for `bailian_trace`, 512 for `mooncake_trace`) for loaders that reconstruct prompts from `hash_ids`; it has no effect on `baseten_trace`, which replays literal recorded prompts. Set it when a trace was recorded at a block size different from its loader default (e.g. a Mooncake-format trace recorded at 16).
<br/>_Constraints: ≥ 1_

#### `--seq-dist`, `--sequence-distribution` `<str>`

Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation. Format: `ISL,OSL:prob;ISL,OSL:prob` (semicolons separate pairs, probabilities are percentages 0-100 that must sum to 100). Supports optional stddev: `ISL|stddev,OSL|stddev:prob`. Examples: `128,64:25;512,128:50;1024,256:25` or with variance: `256|10,128|5:40;512|20,256|10:60`. Also supports bracket `[(256,128):40,(512,256):60]` and JSON formats.

#### `--random-range-ratio` `<str>`

Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means. The window is computed from `--random-corpus-style` (defaults to `vllm`): vllm style → `[floor(mean*(1-r)), ceil(mean*(1+r))]` (symmetric); sglang style → `[max(1, int(mean*r)), mean]` (lower-bounded). Accepts a single float applied to both ISL and OSL. The JSON object form `{"input": 0.3, "output": 0.5}` for independent values is accepted only under vllm style; sglang style applies one ratio to both and requires a plain float. Requires both `--isl` and `--osl` to be set explicitly — there is no default mean for either. Mutually exclusive with `--seq-dist`. Under vllm style with a tokenizer configured, the ISL mean is automatically reduced by `tokenizer.num_special_tokens_to_add(pair=False)` so `--isl` represents total server-side input tokens, matching `vllm bench serve` semantics; sglang style applies no such adjustment.

#### `--random-corpus-style` `<str>`

Benchmark style for RANDOM corpus generation. Controls range ratio formula, token pool composition, and other per-tool behaviors. `vllm` (default) mirrors `vllm bench serve`: symmetric range window, non-special token pool (special tokens excluded). `sglang` mirrors `sglang.benchmark.serving` run with `--dataset-name random-ids`: lower-bounded range window, full `range(vocab_size)` token pool (no exclusion). Applies in two independent places: token-pool selection whenever `--prompt-corpus random` is set (including with no `--random-range-ratio`, where the pool is the only thing the style selects), and the range-window formula, special-token accounting and RNG algorithm whenever `--random-range-ratio` is set — the latter regardless of corpus.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `vllm` | _default_ | vllm bench serve semantics: symmetric window ``[floor(mean*(1-r)), ceil(mean*(1+r))]``. r=0 is fixed at mean; larger r widens the window on both sides. r must be in [0, 1). Special tokens excluded from the sampling pool. BOS subtracted from ISL mean. |
| `sglang` |  | sglang ``benchmark.serving`` semantics under ``--dataset-name random-ids``: lower-bounded window ``[max(1, int(mean*r)), mean]``. r=0 allows full variability [1, mean]; r=1 fixes length at mean. Full vocab_size range used for token sampling (no special-token exclusion). No BOS adjustment. The default ``--dataset-name random`` is a different algorithm upstream (repeat/truncate ShareGPT token ids) and is not what this style mirrors. |

### Output Sequence Length (OSL)

#### `--prompt-output-tokens-mean`, `--output-tokens-mean`, `--osl` `<str>`

Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets. If specified, included in request payload to limit generation length. When not set, model determines output length. Pass a comma-separated list (e.g. `--osl 128,256,512`) to sweep over multiple output lengths; the converter promotes the list to a sweep on datasets.main.prompts.osl.mean before AIPerfConfig validation.

#### `--prompt-output-tokens-stddev`, `--output-tokens-stddev`, `--osl-stddev` `<int>`

Standard deviation for output token length requests. Creates variability in `max_completion_tokens` field across requests, simulating mixed response length requirements. Lengths follow normal distribution. Only applies when `--prompt-output-tokens-mean` is set. Pass a comma-separated list (e.g. `--osl-stddev 5,25,100`) to sweep over multiple stddev values; the converter promotes the list to a sweep on datasets.main.prompts.osl.stddev. Pair with a zip-mode `--osl` sweep to model realistic output-length variance across traffic tiers.
<br/>_Default: `0`_

### Audio Input

#### `--audio-batch-size`, `--batch-size-audio` `<int>`

The number of audio inputs to include in each request. Supported with the `chat` endpoint type for multimodal models.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--audio-length-mean` `<float>`

Mean duration in seconds for synthetically generated audio files. Audio lengths follow a normal distribution around this mean (±`--audio-length-stddev`). Used when `--audio-batch-size` > 0 for multimodal benchmarking. Generated audio is random noise with specified sample rate, bit depth, and format.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-length-stddev` `<float>`

Standard deviation for synthetic audio duration in seconds. Creates variability in audio lengths when > 0, simulating mixed-duration audio inputs. Durations follow normal distribution. Set to 0 for uniform audio lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--audio-format` `<str>`

File format for generated audio files. Supports `wav` (uncompressed PCM, larger files) and `mp3` (compressed, smaller files). Format choice affects file size in multimodal requests but not audio characteristics (sample rate, bit depth, duration).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `wav` | _default_ | WAV format. Uncompressed audio, larger file sizes, best quality. |
| `mp3` |  | MP3 format. Compressed audio, smaller file sizes, good quality. |

#### `--audio-depths` `<list>`

List of audio bit depths in bits to randomly select from when generating audio files. Each audio file is assigned a random depth from this list. Common values: `8` (low quality), `16` (CD quality), `24` (professional), `32` (high-end). Specify multiple values (e.g., `--audio-depths 16 24`) for mixed-quality testing.
<br/>_Constraints: min: 1_
<br/>_Default: `[16]`_

#### `--audio-sample-rates` `<list>`

A list of audio sample rates to randomly select from in kHz. Common sample rates are 16, 44.1, 48, 96, etc.
<br/>_Constraints: min: 1_
<br/>_Default: `[16.0]`_

#### `--audio-num-channels` `<int>`

Number of audio channels for synthetic audio generation. `1` = mono (single channel), `2` = stereo (left/right channels). Stereo doubles file size but simulates realistic audio for models supporting spatial audio processing. Most speech models use mono.
<br/>_Constraints: ≥ 1, ≤ 2_
<br/>_Default: `1`_

### Image Input

#### `--image-width-mean` `<float>`

Mean width in pixels for synthetically generated images. Image widths follow a normal distribution around this mean (±`--image-width-stddev`). Combined with `--image-height-mean` to determine image dimensions and file sizes for multimodal benchmarking.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-width-stddev` `<float>`

Standard deviation for synthetic image widths in pixels. Creates variability in horizontal resolution when > 0, simulating mixed-resolution image inputs. Widths follow normal distribution. Set to 0 for uniform image widths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-mean` `<float>`

Mean height in pixels for synthetically generated images. Image heights follow a normal distribution around this mean (±`--image-height-stddev`). Used when `--image-batch-size` > 0 for multimodal vision benchmarking. Generated images are resized from source images in `assets/source_images` directory.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-height-stddev` `<float>`

Standard deviation for synthetic image heights in pixels. Creates variability in vertical resolution when > 0, simulating mixed-resolution image inputs. Heights follow normal distribution. Set to 0 for uniform image heights.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--image-batch-size`, `--batch-size-image` `<int>`

Number of images to include in each multimodal request. Supported with `chat` endpoint type for vision-language models. Each image is generated by randomly sampling and resizing source images from `assets/source_images` directory to specified dimensions. Set to 0 to disable image inputs. Higher batch sizes test multi-image understanding and increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--image-format` `<str>`

Image file format for generated images. Choose `png` for lossless compression (larger files, best quality), `jpeg` for lossy compression (smaller files, good quality), or `random` to randomly select between PNG and JPEG for each image. Format affects file size in multimodal requests and encoding overhead.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `png` | _default_ | PNG format. Lossless compression, larger file sizes, best quality. |
| `jpeg` |  | JPEG format. Lossy compression, smaller file sizes, good for photos. |
| `random` |  | Randomly select PNG or JPEG for each image. |

#### `--image-source` `<str>`

Source image generation mode (default `noise`). `noise` generates random noise images on the fly at the requested dimensions — no files on disk required, and the pool is effectively unbounded so servers cannot dedupe on identical inputs. `assets` indexes images from the built-in `assets/source_images` directory (ships with a small set of 4 images) and lazily loads them at the requested dimensions. A path to a directory indexes images from the given directory (e.g. `--image-source ./source_images`). Note: random-noise images are roughly incompressible, so payload bytes are larger than equivalent natural images.
<br/>_Default: `noise`_

#### `--image-source-sampling` `<str>`

How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`. `random-with-replacement` draws each source image independently; repeats may occur immediately. `shuffle-cycle` draws every source image once per shuffled cycle, reshuffling after exhaustion. `sequential-cycle` walks source images in sorted load order and wraps after exhaustion. For `noise`, only `random-with-replacement` is valid because there is no finite source pool.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `random-with-replacement` | _default_ | Draw each source image independently; repeats may occur immediately. |
| `shuffle-cycle` |  | Draw every source image once per shuffled cycle; reshuffle after exhaustion. |
| `sequential-cycle` |  | Walk source images in sorted load order; wrap after exhaustion. |

### Video Input

#### `--video-batch-size`, `--batch-size-video` `<int>`

Number of video files to include in each multimodal request. Supported with `chat` endpoint type for video understanding models. Each video is generated synthetically with specified duration, FPS, resolution, and codec. Set to 0 to disable video inputs. Higher batch sizes test multi-video understanding and significantly increase request payload size.
<br/>_Constraints: ≥ 0_
<br/>_Default: `1`_

#### `--video-duration` `<float>`

Duration in seconds for each synthetically generated video clip. Combined with `--video-fps`, determines total frame count (frames = duration × FPS). Longer durations increase file size and processing time. Typical values: 1-10 seconds for testing. Requires FFmpeg for video generation.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `5.0`_

#### `--video-fps` `<int>`

Frames per second for generated video. Higher FPS creates smoother video but increases frame count and file size. Common values: `4` (minimal motion, recommended for Cosmos models), `24` (cinematic), `30` (standard video), `60` (high frame rate). Total frames = `--video-duration` × FPS.
<br/>_Constraints: ≥ 1_
<br/>_Default: `4`_

#### `--video-width` `<int>`

Video frame width in pixels. Must be specified together with `--video-height` (both or neither). Determines video resolution and file size. Common resolutions: `640×480` (SD), `1280×720` (HD), `1920×1080` (Full HD). If not specified, uses codec/format defaults.
<br/>_Constraints: ≥ 1_

#### `--video-height` `<int>`

Video frame height in pixels. Must be specified together with `--video-width` (both or neither). Combined with width determines aspect ratio and total pixel count per frame. Higher resolution increases processing demands and file size.
<br/>_Constraints: ≥ 1_

#### `--video-synth-type` `<str>`

Algorithm for generating synthetic video content. Different types produce different visual patterns for testing. Options: `moving_shapes` (animated geometric shapes), `grid_clock` (grid with rotating clock hands), `noise` (random pixel frames). Content doesn't affect semantic meaning but may impact encoding efficiency and file size.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `moving_shapes` | _default_ | Generate videos with animated geometric shapes moving across the frame |
| `grid_clock` |  | Generate videos with a grid pattern and frame number overlay for frame-accurate verification |
| `noise` |  | Generate videos with random noise frames |

#### `--video-format` `<str>`

Container format for generated video files. Supports `webm` (VP9, recommended, BSD-licensed) and `mp4` (widely compatible container, VP9 by default). Format choice affects compatibility, file size, and encoding options. `mp4` is the more portable container, but note that the default VP9 video and Opus audio are less widely supported by players than H.264/AAC would be.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `mp4` |  | MP4 container. Widely compatible, good for H.264/H.265 codecs. |
| `webm` | _default_ | WebM container. Open format, optimized for web, good for VP9 codec. |

#### `--video-codec` `<str>`

The video codec to use for encoding. Common options: libvpx-vp9 (CPU, BSD-licensed, default), libvpx (CPU, BSD-licensed, VP8). Any codec the local FFmpeg supports can be used, but the AIPerf container ships a minimal FFmpeg build limited to VP8/VP9 video with Vorbis/Opus audio; codecs such as libx264 or h264_nvenc require an FFmpeg build that includes them.
<br/>_Default: `libvpx-vp9`_

#### `--video-audio-sample-rate` `<float>`

Audio sample rate in Hz or kHz for the embedded audio track. Common values: 8/8000 (telephony), 16/16000 (speech), 44.1/44100 (CD quality), 48/48000 (professional). Higher sample rates increase audio fidelity and file size.
<br/>_Constraints: ≥ 8, ≤ 96000_
<br/>_Default: `44100`_

#### `--video-audio-num-channels` `<int>`

Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo. When set to 1 or 2, a Gaussian noise audio track matching the video duration is muxed into each video via FFmpeg.
<br/>_Constraints: ≥ 0, ≤ 2_
<br/>_Default: `0`_

#### `--video-audio-codec` `<str>`

Audio codec for the embedded audio track. If not specified, auto-selects based on video format: libopus for MP4, libvorbis for WebM. Options: libvorbis, libopus, aac. The AIPerf container ships only libvorbis and libopus; aac requires an FFmpeg build that includes an AAC encoder. libopus always encodes at 48 kHz, so any --video-audio-sample-rate is resampled during muxing.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `aac` |  | AAC codec. Not built into the AIPerf container's FFmpeg; selecting it requires an FFmpeg build that includes an AAC encoder. |
| `libvorbis` |  | Vorbis codec. Default for WebM containers. |
| `libopus` |  | Opus codec. Default for MP4 containers. Always encodes at 48 kHz regardless of the requested sample rate. |

#### `--video-audio-depth` `<str>`

Audio bit depth for the embedded audio track. Supported values: 8, 16, 24, or 32 bits. Higher bit depths provide greater dynamic range but increase file size.
<br/>_Default: `16`_

### Rankings

#### `--rankings-passages-mean` `<int>`

Mean number of passages to include per ranking request. For `rankings` endpoint type, each request contains a query and multiple passages to rank. Passages follow normal distribution around this mean (±`--rankings-passages-stddev`). Higher values test ranking at scale but increase request payload size and processing time.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--rankings-passages-stddev` `<int>`

Standard deviation for number of passages per ranking request. Creates variability in ranking workload complexity. Passage counts follow normal distribution. Set to 0 for uniform passage counts across all requests.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-passages-prompt-token-mean` `<int>`

Mean token length for each passage in ranking requests. Passages are synthetically generated text with lengths following normal distribution around this mean (±`--rankings-passages-prompt-token-stddev`). Longer passages increase input processing demands and request size.
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-passages-prompt-token-stddev` `<int>`

Standard deviation for passage token lengths in ranking requests. Creates variability in passage sizes, simulating realistic heterogeneous document collections. Token lengths follow normal distribution. Set to 0 for uniform passage lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

#### `--rankings-query-prompt-token-mean` `<int>`

Mean token length for query text in ranking requests. Each ranking request contains one query and multiple passages. Queries are synthetically generated with lengths following normal distribution around this mean (±`--rankings-query-prompt-token-stddev`).
<br/>_Constraints: ≥ 1_
<br/>_Default: `550`_

#### `--rankings-query-prompt-token-stddev` `<int>`

Standard deviation for query token lengths in ranking requests. Creates variability in query complexity, simulating realistic user search patterns. Token lengths follow normal distribution. Set to 0 for uniform query lengths.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0`_

### Synthesis

#### `--synthesis-speedup-ratio` `<float>`

Multiplier for timestamp scaling in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-len-multiplier` `<float>`

Multiplier for core prefix branch lengths in radix tree.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-prefix-root-multiplier` `<int>`

Number of independent radix trees to distribute traces across.
<br/>_Constraints: ≥ 1_
<br/>_Default: `1`_

#### `--synthesis-prompt-len-multiplier` `<float>`

Multiplier for leaf path (unique prompt) lengths.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-output-len-multiplier` `<float>`

Multiplier for output lengths in synthesized traces.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `1.0`_

#### `--synthesis-max-isl` `<int>`

Maximum input sequence length for filtering. Traces with input_length > max_isl are skipped.
<br/>_Constraints: ≥ 1_

#### `--synthesis-max-osl` `<int>`

Maximum output sequence length cap for top-level (parent) turns. Turns with output_length > max_osl are capped to max_osl. Subagent child turns are intentionally uncapped so their decode load stays faithful; flat-chain sidecars still honor the cap.
<br/>_Constraints: ≥ 1_

### Load Generator

#### `--benchmark-duration` `<str>`

Maximum benchmark runtime in seconds. When set, AIPerf stops issuing new requests after this duration, Responses received within `--benchmark-grace-period` after duration ends are included in metrics. Pass a comma-separated list (e.g. `--benchmark-duration 30,60,120`) to sweep over multiple durations; the converter promotes the list to a sweep on phases.profiling.duration before AIPerfConfig validation.

#### `--benchmark-grace-period` `<float>`

The grace period in seconds to wait for responses after benchmark duration ends. Only applies when --benchmark-duration is set. Responses received within this period are included in metrics. Use 'inf' to wait indefinitely for all responses.
<br/>_Constraints: ≥ 0_
<br/>_Default: `30.0`_

#### `--concurrency` `<str>`

Number of concurrent requests to maintain. AIPerf issues a new request immediately when one completes, maintaining this level of in-flight requests. Can be combined with `--request-rate` to control the request rate. Pass a comma-separated list (e.g. `--concurrency 10,20,30`) to sweep over multiple concurrencies; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--prefill-concurrency` `<str>`

Max concurrent requests waiting for first token (prefill phase). Limits how many requests can be in the prefill/prompt-processing stage simultaneously. Pass a comma-separated list (e.g. `--prefill-concurrency 1,2,4`) to sweep over multiple values; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--request-concurrency` `<int>`

Max total in-flight requests (must be >= 1). Caps every wire request -- roots AND sub-agent forks -- from dispatch until the response returns, unlike --concurrency (which caps session trees and lets forks oversubscribe) and --prefill-concurrency (which releases at first token). Use it to bound the total in-flight requests an engine can see. If unset, total in-flight is unbounded.
<br/>_Constraints: ≥ 1_

#### `--request-rate` `<str>`

Target request rate in requests per second. AIPerf generates request timing according to `--request-rate-mode` to achieve this average rate. Can be combined with `--concurrency` to control the number of concurrent requests. Supports fractional rates (e.g., `0.5` = 1 request every 2 seconds). Pass a comma-separated list (e.g. `--request-rate 10,20,50`) to sweep over multiple rates; the converter promotes the list to a sweep before AIPerfConfig validation.

#### `--continuation-dispatch` `<str>`

Schedule profiling root continuation turns at the next rate slot (rate_slot, default), or after think time without consuming a session arrival slot (direct). Requires constant, poisson, or gamma request-rate scheduling; concurrency and request limits still apply. DAG children use their independent dispatch path.
<br/>_Default: `rate_slot`_

#### `--arrival-pattern`, `--request-rate-mode` `<str>`

Sets the arrival pattern for the load generated by AIPerf. Valid values: constant, poisson, gamma. `constant`: Generate requests at a fixed rate. `poisson`: Generate requests using a poisson distribution. `gamma`: Generate requests using a gamma distribution with tunable smoothness.
<br/>_Choices: [`concurrency_burst`, `constant`, `gamma`, `poisson`]_
<br/>_Default: `poisson`_

#### `--arrival-smoothness`, `--vllm-burstiness` `<float>`

Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma). Controls the shape of the arrival pattern: - 1.0: Poisson-like (exponential inter-arrivals, default) - &lt;1.0: Bursty/clustered arrivals (higher variance) - >1.0: Smooth/regular arrivals (lower variance) Compatible with vLLM's --burstiness parameter (same value = same distribution).
<br/>_Constraints: > 0_

#### `--request-count`, `--num-requests` `<str>`

The maximum number of requests to send. When none of `--request-count`, `--num-conversations`, or `--benchmark-duration` is set, the run is bounded automatically: trace datasets replay every record, `dag_jsonl` runs every root session, benchmark suites (SPEED-Bench, `spec_al_*`, `spec_bench`) run one full pass over every loaded conversation, concurrency runs send `max(10, 2 * concurrency)` requests (the largest value for a `--concurrency` sweep or `--search-space` concurrency range), and request-rate and user-centric runs send 10. Pass a comma-separated list (e.g. `--request-count 100,500,1000`) to sweep over multiple request counts; the converter promotes the list to a sweep on phases.profiling.requests before AIPerfConfig validation.

#### `--concurrency-ramp-duration` `<float>`

Duration in seconds to ramp session concurrency from 1 to target. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp prefill concurrency from 1 to target.
<br/>_Constraints: > 0_

#### `--request-rate-ramp-duration` `<float>`

Duration in seconds to ramp request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration), ensuring correct behavior for target rates below 1 QPS. Useful for gradual warm-up of the target system.
<br/>_Constraints: > 0_

#### `--request-rate-series` `<str>`

JSON file containing request-rate points for piecewise-linear request-rate control.

#### `--failed-request-threshold` `<float>`

Abort the run early when (failed_records / total_records) exceeds this ratio. Default None disables the check. Only PROFILING-phase records count toward the ratio. A grace floor of max(concurrency, 10) records must accumulate before the check is armed, so a single early failure cannot kill the run. When the threshold is exceeded a PROFILE_CANCEL is broadcast: in-flight requests drain via the normal cancel path, partial results are still aggregated, and the run exits non-zero. Pairs with the AGENTIC_REPLAY context-overflow drop in record_processor_service so the rate measures real failures only.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_

#### `--trajectory-start-min-ratio` `<float>`

AGENTIC_REPLAY only: lower bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. Sampled per trajectory at trajectory-build time; deterministic given --random-seed.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.25`_

#### `--trajectory-start-max-ratio` `<float>`

AGENTIC_REPLAY only: upper bound (inclusive) on the random start position within each trajectory, expressed as a fraction of the trace's total turn count. The effective per-trace ceiling is min(int(max_ratio * n), n - 2) so at least one profile turn remains after warmup.
<br/>_Constraints: ≥ 0.0, ≤ 1.0_
<br/>_Default: `0.75`_

#### `--trajectory-start-weighting` `<str>`

AGENTIC_REPLAY only: how the lanes the run starts with weight the traces they draw. 'none' (default) takes the next trace from the dataset sampler, whatever its length. 'request-count' draws each trace in proportion to its eligible start turns. 'output-tokens' draws each trace in proportion to the recorded output tokens of those turns, an estimate of the time lanes spend on it, so traces that take longer to replay hold more of the starting lanes, as in a long run. Both draw with replacement and need a cache-bust target or --allow-dataset-wrap. The start turn inside the trace stays uniform. Lanes started later always take the next trace from the sampler, from its first turn.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `none` | _default_ | No weighting: each starting lane takes the next trace from the dataset sampler, whatever its length. |
| `request-count` |  | Each starting lane draws a trace with probability proportional to its eligible start turns (about its request count), with replacement: every eligible start turn of the dataset is equally likely. Exact when every turn takes as long. Needs no recorded output length. |
| `output-tokens` |  | Each starting lane draws a trace with probability proportional to the recorded output tokens of its eligible start turns, with replacement. Output length stands for the time a turn holds its lane, so traces whose turns generate more hold more of the starting lanes, as in a long run. Needs a recorded output length on every turn. |

#### `--burst-phase-starts`

AGENTIC_REPLAY only: collapse the WARMUP-start and PROFILING-start dispatches into synchronized bursts instead of preserving recorded spacing. By default (False), WARMUP requests are aligned globally so every trajectory reaches t* together. PROFILING subtracts one phase-wide minimum from every first request offset: the earliest request starts immediately and all other trajectories retain their recorded spacing. Pass --burst-phase-starts to subtract a separate minimum per lane, making every lane start immediately. Subsequent inter-turn delays are timing-faithful in either mode.
<br/>_Flag (no value required)_

#### `--trace-idle-gap-cap-seconds` `<float>`

Hard ceiling (seconds) for observed runtime idle time within each AgentX trajectory tree. The idle clock covers initial future work and restarts when the final in-flight request across the root and all descendant streams completes. If no request from that tree reaches the wire before the cap, AIPerf uniformly advances only that tree's pending replay timers. Dataset timestamps are unchanged, and request order, spawn/join dependencies, and replay barriers remain authoritative. Defaults to None (no per-trace runtime idle cap).
<br/>_Constraints: ≥ 0.0_

#### `--agentic-replay-lifecycle` `<str>`

Agentic replay admission: steady-state recycles traces; finite selects agentic replay timing and runs each eligible root from turn 0 once, ending after all descendants finish. Finite requires HTTP and a profiling concurrency phase without warmup, stop conditions, cancellation, or trace-delay compression.
<br/>_Choices: [`steady-state`, `finite`]_
<br/>_Default: `steady-state`_

#### `--system-idle-gap-cap-seconds` `<float>`

AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled. When no requests are in flight or ready, all pending request timers shift earlier uniformly so the next request arrives within this limit. Per-trace timing is otherwise preserved. None disables the cap.
<br/>_Constraints: ≥ 0.0_

### Scenario

#### `--scenario` `<str>`

Lock all benchmark invariants for a named scenario ('agentx' or 'inferencex-agentx-mvp'). Conflicts with the locked invariants raise ScenarioLockError at startup unless --unsafe-override is also passed. Distinct from the sweep ``scenarios`` strategy (hand-picked named runs).

#### `--unsafe-override`

Convert scenario lock errors to warnings; stamps submission_valid=false in the aggregate output. No-op without --scenario.
<br/>_Flag (no value required)_

### Warmup

#### `--warmup-request-count`, `--num-warmup-requests` `<int>`

The maximum number of warmup requests to send before benchmarking. If not set and no --warmup-duration is set, then no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--warmup-duration` `<float>`

The maximum duration in seconds for the warmup phase. If not set, it will use the `--warmup-request-count` value. If neither are set, no warmup phase will be used.
<br/>_Constraints: > 0_

#### `--agentic-cache-warmup-duration` `<float>`

Additional agentic replay warmup duration in seconds. After the normal snapshot warmup drains, AIPerf continues the live trajectories without recorded idle delays and with outputs capped at 10 tokens, then drains and resumes profiling from the resulting trajectory state using each live stream's full next-turn delay. Mutually exclusive with --warmup-requests-per-lane.
<br/>_Constraints: > 0_

#### `--warmup-requests-per-lane` `<int>`

Deterministic agentic cache-pressure warmup request budget per concurrency lane, additional to mandatory snapshot primers. For example, 10 with concurrency 16 sends 160 additional cache-pressure requests after the primers. Mutually exclusive with --agentic-cache-warmup-duration.
<br/>_Constraints: > 0_

#### `--agentic-warmup-grace-period` `<float>`

AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends. The agentic warmup is synthesized from the profiling phase rather than a user-declared warmup phase, so it does NOT honor `--warmup-grace-period` (which requires `--warmup-duration`). If not set, the warmup barrier waits indefinitely until every primed trajectory returns.
<br/>_Constraints: ≥ 0_

#### `--num-warmup-sessions` `<int>`

The number of sessions to use for the warmup phase. If not set, it will use the `--warmup-request-count` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-concurrency` `<int>`

The concurrency value to use for the warmup phase. If not set, it will use the `--concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-prefill-concurrency` `<int>`

The prefill concurrency value to use for the warmup phase. If not set, it will use the `--prefill-concurrency` value.
<br/>_Constraints: ≥ 1_

#### `--warmup-request-concurrency` `<int>`

The total in-flight request cap to use for the warmup phase. Falls back to `--request-concurrency` only when that flag is given on the command line. A phase declared in a config file keeps its own `request_concurrency` (unset means uncapped).
<br/>_Constraints: ≥ 1_

#### `--warmup-request-rate` `<float>`

The request rate to use for the warmup phase. If not set, it will use the `--request-rate` value.
<br/>_Constraints: > 0_

#### `--warmup-arrival-pattern` `<str>`

The arrival pattern to use for the warmup phase. If not set, it will use the `--arrival-pattern` value. Valid values: constant, poisson, gamma.

#### `--warmup-grace-period` `<float>`

The grace period in seconds to wait for responses after warmup phase ends. Only applies when warmup is enabled. Responses received within this period are included in warmup completion. If not set, waits indefinitely for all warmup responses.
<br/>_Constraints: ≥ 0_

#### `--warmup-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup session concurrency from 1 to target. If not set, uses `--concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-prefill-concurrency-ramp-duration` `<float>`

Duration in seconds to ramp warmup prefill concurrency from 1 to target. If not set, uses `--prefill-concurrency-ramp-duration` value.
<br/>_Constraints: > 0_

#### `--warmup-request-rate-ramp-duration` `<float>`

Duration in seconds to ramp warmup request rate from a proportional minimum to target. Start rate is calculated as target * (update_interval / duration). If not set, uses `--request-rate-ramp-duration` value.
<br/>_Constraints: > 0_

### User-Centric Rate

#### `--user-centric-rate` `<float>`

Enable user-centric rate limiting mode with the specified request rate (QPS). Each user has a gap = num_users / qps between turns. Users block on their previous turn (no interleaving within a user). New users are spawned on a fixed schedule to maintain steady-state throughput. Designed for KV cache benchmarking with realistic multi-user patterns. Requires --num-users to be set.
<br/>_Constraints: > 0_

#### `--num-users` `<str>`

The number of initial users to use for --user-centric-rate mode. Pass a comma-separated list (e.g. `--num-users 4,8,16`) to sweep over user counts; the converter promotes the list to a sweep on phases.profiling.users before AIPerfConfig validation.

### Request Cancellation

#### `--request-cancellation-rate` `<float>`

Percentage (0-100) of requests to cancel for testing cancellation handling. Cancelled requests are sent normally but aborted after `--request-cancellation-delay` seconds. Useful for testing graceful degradation and resource cleanup.
<br/>_Constraints: > 0.0, ≤ 100.0_

#### `--request-cancellation-delay` `<float>`

Seconds to wait after the request is fully sent before cancelling. A delay of 0 means 'send the full request, then immediately disconnect'. Requires --request-cancellation-rate to be set.
<br/>_Constraints: ≥ 0.0_
<br/>_Default: `0.0`_

### Output

#### `--output-artifact-dir`, `--artifact-dir` `<str>`

Output directory for all benchmark artifacts including metrics (`.csv`, `.json`, `.jsonl`), raw data (`_raw.jsonl`), GPU telemetry (`_gpu_telemetry.jsonl`), and time-sliced metrics (`_timeslices.csv/json`). Directory created if it doesn't exist. All output file paths are constructed relative to this directory.
<br/>_Default: `artifacts`_

#### `--profile-export-prefix`, `--profile-export-file` `<str>`

Base filename for ALL exported files. With prefix='foo' every output becomes `foo.csv`, `foo.json`, `foo_timeslices.{csv,json}`, `foo.jsonl`, `foo_raw.jsonl`, `foo_outputs.json`, `foo_gpu_telemetry.jsonl`, and `foo_server_metrics.{jsonl,json,csv,parquet}`. When unset (the default), historical per-file names are used: `profile_export_aiperf.{csv,json}` for the summary, `profile_export.jsonl` and `profile_export_raw.jsonl` for records, `outputs.json`, `gpu_telemetry_export.jsonl`, and `server_metrics_export.*`. Known suffixes (e.g. `_raw.jsonl`, `_outputs.json`, `_timeslices.csv`, `_server_metrics.parquet`) are stripped from the supplied value.

#### `--export-level`, `--profile-export-level` `<str>`

Controls which output files are generated. `summary`: Only aggregate metrics files (`.csv`, `.json`). `records`: Includes per-request metrics (`.jsonl`). `raw`: Includes raw request/response data (`_raw.jsonl`) and, unless `--no-export-outputs-json` is passed, the generated text (`_outputs.json`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `summary` |  | Export only aggregated/summarized metrics (most compact) |
| `records` | _default_ | Export per-record metrics after aggregation with display unit conversion (CLI default) |
| `raw` |  | Export raw parsed records with full request/response data (most detailed) |

#### `--slice-duration` `<float>`

Duration in seconds for time-sliced metric analysis. When set, AIPerf divides the benchmark timeline into fixed-length windows and computes metrics separately for each window. This enables analysis of performance trends and variations over time (e.g., warmup effects, degradation under sustained load).
<br/>_Constraints: > 0_

#### `--auto-plot`, `--no-auto-plot`

Auto-invoke `aiperf plot` against the artifact directory after the benchmark completes. None = defer to recipe default (False if no recipe). True/False = explicit override. Failures are logged but do not fail the command unless --plot-required is set.

#### `--plot-required`

Treat auto-plot failures as fatal: re-raise so `aiperf profile` exits non-zero. Only meaningful when auto-plot is on. Default False = warn and continue.
<br/>_Flag (no value required)_

#### `--export-outputs-json`, `--no-export-outputs-json`

Export generated response text after the run. When enabled, the raw generated-text payload for each request is written to `outputs.json` in the artifact directory, or to `<prefix>_outputs.json` when `--profile-export-prefix` is set (prefix `foo` gives `foo_outputs.json`). Implied by `--export-level raw`; pass `--no-export-outputs-json` to opt out of the extra file while keeping raw export.

#### `--otel-url` `<str>`

OTLP/HTTP metrics endpoint URL.

#### `--stream` `<list>`

Select which AIPerf telemetry domains to stream over OTel. Valid values: 'metrics', 'timing', or 'default'. 'default' streams both metrics and timing. Examples: --stream metrics | --stream timing | --stream metrics timing.

#### `--otel-resource-attributes` `<list>`

Custom OTel resource attributes as key=value pairs. Merged into the default resource attributes on every exported metric.

#### `--gen-ai-provider` `<str>`

GenAI semantic convention provider override.

#### `--mlflow-tracking-uri` `<str>`

MLflow tracking URI.

#### `--mlflow-experiment` `<str>`

MLflow experiment name.

#### `--mlflow-run-name` `<str>`

MLflow run name.

#### `--mlflow-tag` `<list>`

Additional MLflow run tags to attach on upload. Specify as key:value pairs (e.g., --mlflow-tag team:perf) or as JSON string.

#### `--mlflow-parent-run-id` `<str>`

Optional MLflow parent run ID.

#### `--mlflow-artifact-glob` `<list>`

Artifact glob overrides for MLflow upload. Can be specified multiple times or as a comma-separated list.

#### `--wandb-project` `<str>`

Weights & Biases project name. Setting this enables wandb export.

#### `--wandb-entity` `<str>`

Weights & Biases entity (team or user). Defaults to the API key's default entity.

#### `--wandb-run-name` `<str>`

Weights & Biases run name.

#### `--wandb-tag` `<list>`

Additional Weights & Biases run tags to attach on upload. Can be specified multiple times or as a comma-separated list.

### HTTP Trace

#### `--export-http-trace`

Include HTTP trace data (timestamps, chunks, headers, socket info) in profile_export.jsonl. Computed metrics (http_req_duration, http_req_waiting, etc.) are always included regardless of this setting. See the HTTP Trace Metrics guide for details on trace data fields.
<br/>_Flag (no value required)_

#### `--show-trace-timing`

Display HTTP trace timing metrics in the console at the end of the benchmark. Shows detailed timing breakdown: blocked, DNS, connecting, sending, waiting (TTFB), receiving, and total duration following k6 naming conventions.
<br/>_Flag (no value required)_

### Server Metrics

#### `--server-metrics` `<list>`

Server metrics collection (ENABLED BY DEFAULT). Automatically collects from inference endpoint base_url + `/metrics`. Optionally specify additional custom Prometheus-compatible endpoint URLs (e.g., http://node1:8081/metrics, https://node2/prometheus). Explicit URL paths are preserved; pathless URLs default to `/metrics`. Use `--no-server-metrics` to disable collection. Example: `--server-metrics node1:8081 node2:9090/metrics` for additional endpoints.

#### `--server-metrics-header` `<list>`

Custom HTTP headers for explicitly configured server-metrics URLs. Specify as `Header:Value` pairs (e.g., `--server-metrics-header "Authorization:Bearer <token>"`) or as a JSON string. Can be specified multiple times. These headers are independent of inference request headers from `--header` / `-H`.

#### `--no-server-metrics`

Disable server metrics collection entirely.

#### `--server-metrics-formats` `<list>`

Specify which output formats to generate for server metrics. Multiple formats can be specified (e.g., `--server-metrics-formats json csv parquet`).

**Choices:**

| | | |
|-------|:-------:|-------------|
| `json` | _default_ | Export aggregated statistics in JSON hybrid format with metrics keyed by name. Best for: Programmatic access, CI/CD pipelines, automated analysis. |
| `csv` | _default_ | Export aggregated statistics in CSV tabular format organized by metric type. Best for: Spreadsheet analysis, Excel/Google Sheets, pandas DataFrames. |
| `jsonl` |  | Export raw time-series records in line-delimited JSON format. Best for: Time-series analysis, debugging, visualizing metric evolution. Warning: Can generate very large files for long-running benchmarks. |
| `parquet` |  | Export raw time-series data with delta calculations in Parquet columnar format. Best for: Analytics with DuckDB/pandas/Polars, efficient storage, SQL queries. Includes cumulative deltas from reference point for counters and histograms. |

### Network Latency

#### `--network-latency-automatic`

Automatically measure network latency (DISABLED BY DEFAULT). Opens a fresh TCP connection to the endpoint throughout the run, measures the handshake RTT, and subtracts the mean from request-start-anchored latency metrics (request_latency, time_to_first_token, time_to_first_output_token). Raw metrics are preserved; adjusted values are emitted as separate network_adjusted_* metrics plus a network_rtt summary. Mutually exclusive with --network-latency-mean.
<br/>_Flag (no value required)_

#### `--network-latency-mean` `<float>`

Set a fixed mean network RTT in milliseconds to subtract, bypassing active probing. Implicitly enables network latency adjustment. Mutually exclusive with --network-latency-automatic.
<br/>_Constraints: ≥ 0.0_

#### `--network-latency-ping-interval` `<float>`

Seconds between TCP-handshake RTT probes during profiling (default: 1.0s). Only applies with --network-latency-automatic.
<br/>_Constraints: > 0.0_

### GPU Telemetry

#### `--gpu-telemetry` `<list>`

Enable GPU telemetry console display and optionally specify: (1) 'pynvml' or 'amdsmi' to use a local GPU library instead of DCGM HTTP endpoints, (2) 'dashboard' for realtime dashboard mode, (3) custom DCGM exporter URLs (e.g., http://node1:9401/metrics), (4) custom metrics CSV file (e.g., custom_gpu_metrics.csv). Default: DCGM mode with localhost:9400 and localhost:9401 endpoints. Examples: --gpu-telemetry pynvml | --gpu-telemetry amdsmi | --gpu-telemetry dashboard node1:9400.

#### `--no-gpu-telemetry`

Disable GPU telemetry collection entirely.

### UI

#### `--ui-type`, `--ui` `<str>`

Select the user interface type for displaying benchmark progress. `dashboard` shows real-time metrics in a Textual TUI, `simple` uses TQDM progress bars, `none` disables UI completely. Defaults to `dashboard` in interactive terminals, `none` when not a TTY (e.g., piped or redirected output). Automatically set to `simple` when using `--verbose` or `--extra-verbose` in a TTY.
<br/>_Choices: [`dashboard`, `none`, `simple`]_
<br/>_Default: `dashboard`_

### Multi-Run

#### `--num-profile-runs` `<int>`

Number of profile runs to execute for confidence reporting. Must be between 1 and 10. When set to 1 (default), runs a single benchmark. When set to >1, runs multiple benchmarks and computes aggregate statistics (mean, std, confidence intervals, coefficient of variation) across runs. Useful for quantifying variance and establishing confidence in results.
<br/>_Constraints: ≥ 1, ≤ 10_
<br/>_Default: `1`_

#### `--profile-run-cooldown-seconds` `<float>`

Cooldown duration in seconds between profile runs. Only applies when --num-profile-runs > 1. Allows the system to stabilize between runs (e.g., clear caches, cool down GPUs). Default is 0 (no cooldown).
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--confidence-level` `<float>`

Confidence level for computing confidence intervals (0-1). Only applies when --num-profile-runs > 1. Common values: 0.90 (90%), 0.95 (95%, default), 0.99 (99%). Higher values produce wider confidence intervals.
<br/>_Constraints: > 0, &lt; 1_
<br/>_Default: `0.95`_

#### `--profile-run-disable-warmup-after-first`, `--no-profile-run-disable-warmup-after-first`

Disable warmup for profile runs after the first. Only applies when --num-profile-runs > 1. When True (default), only the first run includes warmup, subsequent runs measure steady-state performance for more accurate aggregate statistics. When False, all runs include warmup (useful for long cooldown periods or when testing cold-start performance).
<br/>_Default: `True`_

#### `--set-consistent-seed`, `--no-set-consistent-seed`

Automatically set random seed for consistent workloads across runs. Only applies when --num-profile-runs > 1. When True (default), automatically sets --random-seed=42 if not specified, ensuring identical workloads across all runs for valid statistical comparison. When False, preserves None seed, resulting in different workloads per run (not recommended for confidence reporting as it produces invalid statistics). If --random-seed is explicitly set, that value is always used regardless of this setting.
<br/>_Default: `True`_

#### `--vary-seed-per-trial`, `--no-vary-seed-per-trial`

When True, derive a distinct seed for each trial of a variation via SHA-256 over (envelope_seed, variation.label, trial). When False (default), all trials of a variation share the same seed, giving pure-runtime variance for confidence intervals. Enable when you want trials to also sample different inputs (captures end-to-end variance at the cost of conflating input noise with runtime noise in the resulting confidence statistics).

#### `--convergence-metric` `<str>`

Target metric name for adaptive convergence stopping. When set with --num-profile-runs > 1, enables adaptive mode that stops early once the metric stabilizes according to --convergence-mode. Uses --num-profile-runs as the maximum run cap. Example metrics: time_to_first_token, request_latency, inter_token_latency.

#### `--convergence-stat` `<str>`

Statistic to evaluate for convergence when using ci_width or cv mode. Common values: avg, p50, p90, p95, p99. Only applies when --convergence-metric is set.
<br/>_Choices: [`avg`, `p50`, `p90`, `p95`, `p99`, `min`, `max`]_
<br/>_Default: `avg`_

#### `--convergence-threshold` `<float>`

Threshold for convergence detection. For ci_width mode: maximum CI width as a fraction of the mean. For cv mode: maximum coefficient of variation. For distribution mode: KS test p-value threshold. When unset, each mode uses its own algorithm-specific default. Only applies when --convergence-metric is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--convergence-mode` `<str>`

Statistical method for convergence detection. ci_width: Stop when Student's t confidence interval width relative to mean is below threshold. cv: Stop when coefficient of variation (std/mean) is below threshold. distribution: Stop when KS test p-value indicates latest run matches prior runs (requires --export-level records or --export-level raw; rejected with --export-level summary). Only applies when --convergence-metric is set.
<br/>_Choices: [`ci_width`, `cv`, `distribution`]_
<br/>_Default: `ci_width`_

#### `--parameter-sweep-cooldown-seconds` `<float>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20). Honored by MultiRunOrchestrator when iterating plan.configs. Default 0.
<br/>_Constraints: ≥ 0_
<br/>_Default: `0.0`_

#### `--parameter-sweep-same-seed`, `--no-parameter-sweep-same-seed`

If true, every sweep variation reuses the same random seed (correlated comparisons). If false (default), each variation derives a unique seed `base_seed + variation.index` so independent draws exercise different inputs. Requires --random-seed when true.

#### `--parameter-sweep-mode` `<str>`

Execution order for sweep + multi-trial composition. 'repeated' (default) iterates trials as the outer loop and variations as the inner loop, so all variations run within trial 1, then within trial 2, etc. 'independent' inverts the loops: all trials at one variation complete before the next variation starts. Both modes produce the same total runs, only the artifact-path layout and submit order differ.
<br/>_Choices: [`independent`, `repeated`]_
<br/>_Default: `repeated`_

#### `--sweep-type` `<str>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed.
<br/>_Default: `grid`_

#### `--no-sweep-table`

Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive, when the dashboard UI is active, or for single-cell sweeps.

#### `--search-space` `<list>`

Adaptive-search space dimensions. Repeatable. Each value is 'path:lo,hi[:kind]', e.g. 'phases.profiling.concurrency:1,1000:int'. Mutually exclusive with magic-list flags (--concurrency 10,20,30) and with explicit sweep blocks. See docs/sweeping/bayesian-optimization.md.

#### `--search-metric` `<str>`

Metric tag to optimize, e.g. 'output_token_throughput'. Required when --search-space is set. Must match a key in RunResult.summary_metrics produced by the run (NOT the flattened '_avg' / '_p99' aggregator-suffixed key).

#### `--search-stat` `<str>`

Statistic on the metric: avg / p50 / p90 / p95 / p99. Defaults to 'avg' when omitted (set by the CLIConfig -> AIPerfConfig converter).

#### `--search-direction` `<str>`

Optimization direction. Required when --search-space is set.

#### `--search-max-iterations` `<int>`

Maximum number of search iterations. Each iteration runs --num-profile-runs benchmarks. Required when --search-space is set.
<br/>_Constraints: ≥ 2, ≤ 200_

#### `--search-initial-points` `<int>`

Random Sobol points before fitting the GP. Defaults to 5 when omitted. Must be &lt; --search-max-iterations.
<br/>_Constraints: ≥ 1_

#### `--search-random-seed` `<int>`

Random seed for reproducible search trajectories. When unset, the planner uses non-deterministic randomness.
<br/>_Constraints: ≥ 0_

#### `--search-planner` `<str>`

Outer-loop search planner plugin. Default `bayesian` is a curated Optuna preset that uses BoTorch qLogNEI/qLogNEHVI when the optional `botorch` extra is installed and otherwise falls back to Optuna TPE with a warning. `optuna` is the expert-mode alternative exposing `--optuna-sampler` (tpe / gp / botorch) and `--optuna-acquisition`. Explicit unavailable optional samplers raise. Third-party planners registered under the `search_planner` plugin category are accepted here. Only applies when --search-space is set.
<br/>_Choices: [`bayesian`, `monotonic_sla`, `smooth_isotonic`, `optuna`]_

#### `--optuna-sampler` `<str>`

Optuna sampler selection. Only consulted when --search-planner=optuna. ``botorch`` is the preferred implicit default and requires the optional ``botorch`` extra; when the implicit default is unavailable, the planner warns and falls back to ``tpe``. Explicit ``botorch`` requests raise if the optional stack is unavailable. ``tpe`` is dep-light and ships with Optuna core. ``gp`` is Optuna's native GP-EI with inequality constraints (Optuna 4.2+) but requires ``torch``.

#### `--optuna-acquisition` `<str>`

Acquisition function override for the Optuna BoTorch sampler. Only consulted when --search-planner=optuna AND --optuna-sampler=botorch; rejected otherwise. ``None`` (default) lets Optuna pick (single-objective unconstrained -> LogEI per Optuna v4.x). ``logei``/``qlogei`` make that explicit. ``qnei`` selects plain noisy EI (Letham 2017). ``qlognei`` selects qLogNoisyExpectedImprovement (Ament 2023, https://arxiv.org/abs/2310.20708) -- BoTorch's strongly recommended modern noisy-EI default; requires ``botorch>=0.10``. Multi-objective variants (``qehvi``/``qnehvi``/``qlognehvi``) are accepted when ``objectives`` has length > 1; the planner rejects them on single-objective configs.

#### `--optuna-terminator` `<str>`

Optional posterior-regret stopping rule layered on top of the three-signal convergence check. Only consulted when --search-planner=optuna. ``regret`` selects Optuna's ``RegretBoundEvaluator`` (Makarova et al. 2022, https://proceedings.mlr.press/v188/makarova22a.html). ``emmr`` selects ``EMMREvaluator`` (Ishibashi et al. 2023, https://proceedings.mlr.press/v206/ishibashi23a.html). Both are in the same family as Wilson 2024's PRB stopping rule and ship in Optuna core (no extra dep). ``none`` (default) disables; convergence is then driven by --search-max-iterations / --improvement-patience / --plateau-cv only.

#### `--search-percentile-pooling` `<str>`

Percentile aggregation strategy when --search-stat is a percentile (p50/p90/p95/p99). ``mean`` (default) computes the BO objective as the arithmetic mean of per-trial percentiles across --num-profile-runs trials. ``pooled`` walks each trial's per-request profile_export.jsonl, accumulates raw samples from successful profiling-phase rows (warmup and error rows are excluded), and computes ``np.percentile`` over the pooled bag -- exposing more tail mass than mean-of-percentiles (correct for SLO claims; same argmax for ranking on monotone problems). ``pooled`` requires --export-level records; if a trial's JSONL is missing or unreadable the planner falls back to mean for that iteration with a warning. Rejected when --search-stat is ``avg``.

#### `--bo-constraint-mode` `<str>`

Deprecated and ignored. The bayesian preset and the optuna expert mode both use Optuna's native ``constraints_func`` (Letham et al. 2019, arXiv:1706.07094), which subsumes both the soft-penalty and EIC formulations. Accepted for backwards compatibility but has no effect: the value flows through ``_converter_optionals._SWEEP_OPTIONAL_FIELDS`` to ``AdaptiveSearchSweep.constraint_mode`` (see ``aiperf.config.sweep.config``), and that field is not read by any planner.

#### `--variant`, `--sweep-variant` `<list>`

Repeatable: each occurrence describes one sweep variation. Format: '[name:] key=value, key=value, ...'. Keys are CLI flag names with the leading '--' stripped, in either kebab-case or snake_case (isl, osl, concurrency, request-rate / request_rate, request-count / request_count, benchmark-duration / benchmark_duration, ...). Multi-occurrence emits a ScenarioSweep. Mutually exclusive with magic-list flags, --search-recipe, and YAML-declared sweeps. Single-occurrence is rejected -- use the standalone --isl / --osl / --concurrency flags for a one-off.

#### `--search-sla` `<list>`

SLA filter to attach to the adaptive-search or grid path. Format: 'metric_tag:stat:op:threshold'. Stat in {avg, min, max, p1, p5, p10, p25, p50, p75, p90, p95, p99}; op in {lt, le, gt, ge}; threshold is a float in the metric's native unit. For request_error_rate, 1 means 1% (percentage points), unlike --error-rate-sla, which accepts a fraction. Repeatable. Example: --search-sla 'time_to_first_token:p95:lt:200' --search-sla 'request_error_rate:avg:lt:1'. Composes with recipe-named SLA flags (--ttft-sla-ms etc.); the final filter list is recipe filters first, then --search-sla filters in CLI order.

#### `--search-sla-tier` `<list>`

Multi-tier SLO grouping flag. Each invocation defines one tier of SLA filters. Format: 'LABEL:FILTER[,FILTER...]' or 'FILTER[,FILTER...]' (auto-labels tier_1, tier_2, ...). Requires 2-10 invocations. Example: --search-sla-tier 'fast:output_token_throughput:avg:gt:300,time_to_first_token:p95:lt:5000' --search-sla-tier 'standard:output_token_throughput:avg:gt:100,time_to_first_token:p95:lt:10000'. When used, all --search-sla filters are still parsed and compose with tier definitions.

#### `--search-recipe` `<str>`

Named search-recipe preset that expands to an adaptive-search or sweep block. Mutually exclusive with explicit --search-* flags. Recipes are registered under the search_recipe plugin category. Example: --search-recipe max-throughput-ttft-sla --ttft-sla-ms 200.

#### `--ttft-sla-ms` `<float>`

Time-to-first-token SLA threshold in milliseconds. Required by TTFT-SLA recipes (e.g. max-throughput-ttft-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--isl-osl-pairs` `<str>`

Paired ISL/OSL workload shapes for the pareto-sweep recipe, e.g. '128/128,512/256,2048/512'. Each pair is '&lt;isl>/&lt;osl>' with positive ints; pairs are comma-separated and whitespace-tolerant. Recipe-only flag; ignored unless --search-recipe pareto-sweep is set.

#### `--itl-sla-ms` `<float>`

Inter-token-latency SLA threshold in milliseconds. Required by ITL-SLA recipes (e.g. max-throughput-itl-sla); ignored otherwise. Must be > 0 — a 0 or negative threshold yields an unsatisfiable filter.
<br/>_Constraints: > 0_

#### `--tpot-sla-ms` `<float>`

Time-per-output-token SLA threshold in milliseconds. Maps to the `inter_token_latency` metric tag (TPOT and ITL are equivalent in this codebase). Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Streaming required.
<br/>_Constraints: > 0_

#### `--e2e-sla-ms` `<float>`

End-to-end request-latency SLA threshold in milliseconds (p99). Maps to the `request_latency` metric tag. Consumed by the max-concurrency-under-sla and max-goodput-under-slo recipes; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0_

#### `--error-rate-sla` `<float>`

Maximum acceptable request error rate as a fraction in (0, 1) (e.g. 0.05 = 5%). Maps to the `request_error_rate` metric tag (avg), converting the fraction to the metric's percentage-point scale. Consumed by the max-concurrency-under-sla recipe; ignored otherwise. Available without streaming.
<br/>_Constraints: > 0, &lt; 1_

#### `--slo-attainment-fraction` `<float>`

Minimum fraction of requests that must satisfy ALL configured per-request SLOs (TTFT/TPOT/E2E) for a configuration to be considered feasible by the goodput recipe. Bounded in (0, 1]. Default 0.95 matches DistServe's canonical attainment-fraction convention (https://arxiv.org/pdf/2401.09670). Consumed by the max-goodput-under-slo recipe; ignored otherwise.
<br/>_Constraints: > 0, ≤ 1_

#### `--search-style` `<str>`

Search strategy for the max-concurrency-under-sla recipe. 'smooth_isotonic' (default) runs PAVA + PCHIP smooth-isotonic regression-based 1D SLA-saturation search. 'monotonic' runs a 1D binary-search via the MonotonicSLASearchPlanner (~10-20 iterations). 'bo' runs penalty Bayesian Optimization (~30 iterations). 'optuna' runs the same penalty-BO formulation via the OptunaSearchPlanner (TPE/GP/BoTorch samplers; BoTorch requires the optional botorch extra). 'grid' runs a log-spaced 8-step sweep + sla_breach_knee post-process. Recipe-only flag; ignored unless --search-recipe max-concurrency-under-sla is set.

#### `--degradation-threshold` `<float>`

Relative latency degradation threshold for the concurrency-ramp recipe (e.g. 0.20 = 20%). The recipe's post-process handler reports the first concurrency where p99 latency exceeds baseline * (1 + threshold). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.
<br/>_Constraints: > 0, &lt; 1_

#### `--degradation-metric-tag` `<str>`

ConcurrencyRamp post-process: metric tag for knee detection (default: request_latency). Use, e.g., 'time_to_first_token' to detect the knee on TTFT instead of end-to-end request latency. Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--degradation-stat` `<str>`

ConcurrencyRamp post-process: statistic for knee detection (default: p99). Recipe-only flag; ignored unless --search-recipe concurrency-ramp is set.

#### `--isl-min` `<int>`

Minimum input-sequence-length for the prefill-ttft-curve recipe (default 256 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-max` `<int>`

Maximum input-sequence-length for the prefill-ttft-curve recipe (default 32768 when omitted). The recipe sweeps ISL on a log scale from --isl-min to --isl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--isl-steps` `<int>`

Number of log-spaced steps for the prefill-ttft-curve recipe's ISL grid (default 8 when omitted). Must be >= 2 — a single-point ramp degenerates and post-process can't compute a baseline. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--concurrency-min` `<int>`

Lower bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1 for concurrency-ramp, 1 for decode-itl-curve). Must be &lt; --concurrency-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-max` `<int>`

Upper bound for the concurrency sweep axis used by concurrency-ramp and decode-itl-curve recipes (defaults: 1000 for concurrency-ramp, 200 for decode-itl-curve). Must be > --concurrency-min. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--concurrency-steps` `<int>`

Number of log-spaced steps for the concurrency sweep axis used by concurrency-ramp (default 8) and decode-itl-curve (default 6). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

#### `--osl-min` `<int>`

Minimum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 64 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-max` `<int>`

Maximum output-sequence-length for the decode-itl-curve recipe's OSL grid (default 1024 when omitted). The recipe sweeps OSL on a log scale from --osl-min to --osl-max. Recipe-only flag.
<br/>_Constraints: ≥ 1_

#### `--osl-steps` `<int>`

Number of log-spaced steps for the decode-itl-curve recipe's OSL grid (default 4 when omitted). Must be >= 2. Recipe-only flag.
<br/>_Constraints: ≥ 2_

### Accuracy

#### `--accuracy-benchmark` `<str>`

Accuracy benchmark to run (e.g., mmlu, aime, hellaswag). When set, enables accuracy benchmarking mode alongside performance profiling.
<br/>_Choices: [`mmlu`, `mmlu_pro`, `aime`, `hellaswag`, `bigbench`, `aime24`, `aime25`, `math_500`, `gsm8k`, `gpqa_diamond`, `lcb_codegeneration`]_

#### `--accuracy-tasks` `<list>`

Specific tasks or subtasks within the benchmark to evaluate (e.g., specific MMLU subjects). Accepts comma-separated values (e.g. abstract_algebra,anatomy) or repeated flags. If not set, all tasks are included.

#### `--accuracy-n-shots` `<int>`

Number of few-shot examples to include in the prompt. 0 means zero-shot evaluation, None uses the benchmark default (e.g. MMLU=5). Maximum 32.
<br/>_Constraints: ≥ 0, ≤ 32_

#### `--accuracy-enable-cot`, `--accuracy-no-enable-cot`

Enable chain-of-thought prompting for accuracy evaluation. Adds reasoning instructions to the prompt. Defaults to the benchmark's ``default_enable_cot`` metadata when unset (e.g. AIME defaults to True).
<br/>_Flag (no value required)_

#### `--accuracy-grader` `<str>`

Override the default grader for the selected benchmark (e.g., exact_match, math, multiple_choice, code_execution). If not set, uses the benchmark's default grader.
<br/>_Choices: [`exact_match`, `math`, `multiple_choice`, `code_execution`, `lighteval_expr`, `lighteval_latex`, `lighteval_gpqa`, `lighteval_gsm8k`, `mmlu_pro`]_

#### `--accuracy-system-prompt` `<str>`

Custom system prompt to use for accuracy evaluation. Overrides any benchmark-specific system prompt.

#### `--accuracy-verbose`

Enable verbose output for accuracy evaluation, showing per-problem grading details.
<br/>_Flag (no value required)_

### Service

#### `--log-level` `<str>`

Set the logging verbosity level. Controls the amount of output displayed during benchmark execution. Use `TRACE` for debugging ZMQ messages, `DEBUG` for detailed operation logs, or `INFO` (default) for standard progress updates.

**Choices:**

| | | |
|-------|:-------:|-------------|
| `TRACE` |  | Most verbose. Logs all operations including ZMQ messages and internal state changes. |
| `DEBUG` |  | Detailed debugging information. Logs function calls and important state transitions. |
| `INFO` | _default_ | General informational messages. Default level showing benchmark progress and results. |
| `NOTICE` |  | Important informational messages that are more significant than INFO but not warnings. |
| `WARNING` |  | Warning messages for potentially problematic situations that don't prevent execution. |
| `SUCCESS` |  | Success messages for completed operations and milestones. |
| `ERROR` |  | Error messages for failures that prevent specific operations but allow continued execution. |
| `CRITICAL` |  | Critical errors that may cause the benchmark to fail or produce invalid results. |

#### `-v`, `--verbose`

Equivalent to `--log-level DEBUG`. Enables detailed logging output showing function calls and state transitions. Also automatically switches UI to `simple` mode for better console visibility. Does not include raw ZMQ message logging.
<br/>_Flag (no value required)_

#### `-vv`, `--extra-verbose`

Equivalent to `--log-level TRACE`. Enables the most verbose logging possible, including all ZMQ messages, internal state changes, and low-level operations. Also switches UI to `simple` mode. Use for deep debugging.
<br/>_Flag (no value required)_

#### `--record-processor-service-count`, `--record-processors` `<int>`

Number of `RecordProcessor` services to spawn for parallel metric computation. Higher request rates require more processors to keep up with incoming records. If not specified, automatically determined based on worker count (typically 1-2 processors per 8 workers).
<br/>_Constraints: ≥ 1_

#### `--api-port` `<int>`

AIPerf API port (enables HTTP + WebSocket endpoints).
<br/>_Constraints: ≥ 1, ≤ 65535_

#### `--api-host` `<str>`

AIPerf API host (requires --api-port or AIPERF_API_SERVER_PORT to be set).

#### `--stats-interval` `<float>`

Interval in seconds between realtime stats publishes (dashboards and the per-tick log block). 0 disables the log block while dashboards continue to poll. Defaults to 5s under --ui dashboard, 30s otherwise. Overrides AIPERF_UI_REALTIME_METRICS_INTERVAL.
<br/>_Constraints: ≥ 0.0, ≤ 1000.0_

### Workers

#### `--workers-max`, `--max-workers` `<int>`

Maximum number of workers to create. If not specified, the number of workers will be determined by the formula `min(concurrency, (num CPUs * 0.75) - 1)`, with a default max cap of 32. Any value provided will still be capped by the concurrency value (if specified), but not by the max cap.
<br/>_Constraints: ≥ 1_

### ZMQ Communication

#### `--zmq-host` `<str>`

Host address for internal ZMQ TCP communication between AIPerf services. Defaults to `127.0.0.1` (localhost) for single-machine deployments. For distributed setups, set to a reachable IP address. All internal service-to-service communication (message bus, dataset manager, workers) uses this host for TCP sockets.
<br/>_Default: `127.0.0.1`_

#### `--zmq-ipc-path` `<str>`

Directory path for ZMQ IPC (Inter-Process Communication) socket files. When using IPC transport instead of TCP, AIPerf creates Unix domain socket files in this directory for faster local communication. Auto-generated in system temp directory if not specified. Only applicable when using IPC communication backend.

#### `--zmq-dual-bind`

Select the ZMQ dual-bind communication backend (IPC + TCP). All dual-bind knobs are cluster-managed; this flag only selects the discriminator and the converter routes downstream to the default.
<br/>_Flag (no value required)_

<hr/>

## `aiperf plot`

Generate visualizations from AIPerf profiling data.

On first run, automatically creates ~/.aiperf/plot_config.yaml which you can edit to customize plots, including experiment classification (baseline vs treatment runs). Use --config to specify a different config file.

_**Note:** PNG export requires Chrome or Chromium for kaleido. On Linux ARM64, install system Chromium and set `BROWSER_PATH` if it is not on PATH. Correct or unset a stale `BROWSER_PATH`; remove any incompatible Chrome downloaded by Choreographer, which may take precedence._

_**Note:** The plot command expects default export filenames (e.g., `profile_export.jsonl`). Runs created with `--profile-export-file` or custom `--profile-export-prefix` use different filenames and will not be detected by the plot command._

**Examples:**

```bash
# Generate plots (auto-creates ~/.aiperf/plot_config.yaml on first run)
aiperf plot

# Use custom config
aiperf plot --config my_plots.yaml

# Show detailed error tracebacks
aiperf plot --verbose

# Generate plots and upload them to the MLflow run from mlflow_export.json
aiperf plot --paths artifacts/my-run --mlflow-upload

# Generate plots and upload to an explicit MLflow run
aiperf plot --paths artifacts/my-run --mlflow-upload --mlflow-tracking-uri http://127.0.0.1:5000 --mlflow-run-id <run_id>
```

### `--paths`, `--empty-paths` `<list>`

Paths to profiling run directories. Defaults to ./artifacts if not specified.

### `--output` `<str>`

Directory to save generated plots. Defaults to &lt;first_path>/plots if not specified.

### `--theme` `<str>`

Plot theme to use: 'light' (white background) or 'dark' (dark background). Defaults to 'light'.
<br/>_Default: `light`_

### `--config` `<str>`

Path to custom plot configuration YAML file. If not specified, auto-creates and uses ~/.aiperf/plot_config.yaml.

### `--verbose`, `--no-verbose`

Show detailed error tracebacks in console (errors are always logged to ~/.aiperf/plot.log).

### `--dashboard`, `--no-dashboard`

Launch interactive dashboard server instead of generating static PNGs.

### `--host` `<str>`

Host for dashboard server (only used with --dashboard). Defaults to 127.0.0.1.
<br/>_Default: `127.0.0.1`_

### `--port` `<int>`

Port for dashboard server (only used with --dashboard). Defaults to 8050.
<br/>_Default: `8050`_

### `--mlflow-upload`, `--no-mlflow-upload`

Upload generated PNG plot artifacts to an existing MLflow run. Mutually exclusive with --dashboard.

### `--mlflow-tracking-uri` `<str>`

Optional MLflow tracking URI override for plot upload.

### `--mlflow-run-id` `<str>`

Optional MLflow run id override for plot upload.

<hr/>

## `aiperf plugins`

Explore AIPerf plugins: aiperf plugins [category] [type]

### `--category` `<str>`

Category to explore.
<br/>_Choices: [`accumulator`, `accuracy_benchmark`, `accuracy_grader`, `analyzer`, `api_router`, `arrival_pattern`, `communication`, `communication_client`, `console_exporter`, `convergence_criterion`, `custom_dataset_loader`, `data_exporter`, `dataset_backing_store`, `dataset_client_store`, `dataset_composer`, `dataset_sampler`, `dataset_source_resolver`, `endpoint`, `gpu_telemetry_collector`, `plot`, `public_dataset_loader`, `ramp`, `record_observer`, `record_processor`, `request_signer`, `search_planner`, `search_recipe`, `search_recipe_post_process`, `service`, `service_manager`, `spec_decode_adapter`, `stream_exporter`, `timing_strategy`, `transport`, `ui`, `url_selection_strategy`, `zmq_proxy`]_

### `--name` `<str>`

Type name for details.

### `-a`, `--all`, `--no-all`

Show all categories and plugins.

### `-v`, `--validate`, `--no-validate`

Validate plugins.yaml.

<hr/>

## `aiperf proxy`

Run a single ZMQ proxy in this process until SIGTERM/SIGINT.

_Advanced use only — this command is invoked by the AIPerf Kubernetes sidecar pattern and is not intended for direct human use._

### `--benchmark-run` `<str>` _(Required)_

Path to the BenchmarkRun JSON file. Used to resolve the proxy's bind addresses from the resolved communication config.

### `--kind` `<str>`

Which proxy to run. Currently only 'event_bus' is supported.
<br/>_Default: `event_bus`_

### `--health-port` `<int>`

HTTP port for /healthz and /readyz. Falls back to AIPERF_SERVICE_HEALTH_PORT.

<hr/>

## `aiperf service`

Run an AIPerf service in a single process.

_Advanced use only — intended for developers and Kubernetes/distributed deployments where services run in separate containers or nodes._

For standard single-node benchmarking, use the `aiperf profile` command instead.

### `--type` `<str>` _(Required)_

Service type to run.
<br/>_Choices: [`api`, `dataset_manager`, `gpu_telemetry_manager`, `network_latency_manager`, `record_processor`, `records_manager`, `server_metrics_manager`, `system_controller`, `timing_manager`, `worker`, `worker_manager`, `worker_group_manager`]_

### `--benchmark-run` `<str>` _(Required)_

Path to the pre-built BenchmarkRun JSON file. The service bootstraps exclusively from this serialized run. Kubernetes controllers materialize it before starting service containers.

### `--api-port` `<int>`

HTTP port for API endpoints (e.g. /api/dataset, /api/progress). Only used by services that expose HTTP APIs.

### `--service-id` `<str>`

Unique identifier for the service instance. Useful when running multiple instances of the same service type.

### `--health-host` `<str>`

Host to bind the health server to. Falls back to AIPERF_SERVICE_HEALTH_HOST environment variable.

### `--health-port` `<int>`

HTTP port for health endpoints (/healthz, /readyz). Required for Kubernetes liveness and readiness probes. Falls back to AIPERF_SERVICE_HEALTH_PORT environment variable.

<hr/>

## `aiperf speed-bench-report`

Assemble SPEED-Bench aiperf results into a matrix report.

Point this command at one or more ``aiperf profile`` output directories. A single run over an aggregate SPEED-Bench split (``speed_bench_qualitative``) already carries every category, and each of its per-request records is stamped with the category it came from, so one run produces the whole matrix. Runs over a single category still work and contribute one column each.

**Examples:**

```bash
# One run over all categories: matrix comes from its per-request records
aiperf speed-bench-report ./artifacts/speed_bench_qualitative/

# Scan a parent directory for per-category run subdirectories
aiperf speed-bench-report ./artifacts/

# List run directories explicitly
aiperf speed-bench-report ./artifacts/run_coding/ ./artifacts/run_math/

# Acceptance rate matrix (accepted / draft tokens)
aiperf speed-bench-report ./artifacts/ --metric accept_rate

# Throughput matrix (output tokens/sec per run)
aiperf speed-bench-report ./artifacts/ --metric throughput

# Force the Prometheus scrape, ignoring any per-request records
aiperf speed-bench-report ./artifacts/ --source server
```

### `--paths`, `--empty-paths` `<list>` _(Required)_

Run directories or parent directories containing run subdirectories.

### `--output` `<str>`

Output CSV file path. Defaults to ./speed_bench_report.csv.
<br/>_Default: `speed_bench_report.csv`_

### `--format` `<str>`

Output format - 'csv', 'table', or 'both'. Defaults to 'both'.
<br/>_Default: `both`_

### `--metric` `<str>`

Which metric to report - 'accept_length', 'accept_rate', or 'throughput'. Defaults to 'accept_length'.
<br/>_Default: `accept_length`_

### `--source` `<str>`

Where acceptance numbers come from - 'records' (per-request ``profile_export.jsonl``), 'summary' (the same per-request data reduced to run-level scalars in ``profile_export_aiperf.json``, the only source left at ``--export-level summary``), 'server' (Prometheus scrape in ``server_metrics_export.json``), or 'auto' to try them in that order. Only 'records' can split one run into per-category columns; only 'server' reads server-side data. Defaults to 'auto'.
<br/>_Default: `auto`_

<hr/>

## `aiperf synthesize`

Synthesize a dataset workload.

### `--target` `<str>` _(Required)_

Dataset workload to synthesize.

### `--num-sessions` `<int>`

Number of sessions to generate.
<br/>_Default: `1000`_

### `--output` `<str>`

Parent directory for the run directory.
<br/>_Default: `.`_

### `--config` `<str>`

Path to config/manifest JSON.

### `--seed` `<int>`

Random seed for reproducibility.
<br/>_Default: `42`_

### `--max-isl` `<int>`

Maximum input sequence length.

### `--max-osl` `<int>`

Maximum output sequence length.

<hr/>

## `aiperf validate`

Validate a benchmark artifact.

### `--target` `<str>` _(Required)_

Artifact format to validate.

### `--input` `<str>` _(Required)_

Path to the artifact file.
