---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Command Line Options
---

# Command Line Options

This file is generated from the native command surface by `make generate-cli-docs`.
Do not edit it by hand; update the option declarations and regenerate.

## `aiperf` Commands

| Command | Description |
| --- | --- |
| `profile` | Profile an inference endpoint (benchmark run) |
| `config` | Author, validate, and expand Config-v2 files |
| `cache` | Manage prepared-input cache archives |
| `graph` | Validate, explain, and visualize workload graphs |
| `kube` | Run and manage benchmarks on Kubernetes |
| `eval` | Run Harbor-compatible agentic evaluations |
| `playback` | Inspect and render playback bundles |
| `slurm` | Generate and dispatch SLURM benchmark allocations |
| `analyze-trace` | Analyze a recorded request trace |
| `compare` | Compare two benchmark result files |
| `chat` | Chat with an OpenAI-compatible endpoint |
| `validate` | Validate a trace input file |
| `speed-bench-report` | Build a SPEED-Bench report from run directories |
| `synthesize` | Synthesize an agentic session dataset |
| `metrics` | List and describe metric definitions |
| `plugins` | List registered plugins |
| `analyze` | Analyze exported benchmark records (Python utility) |
| `plot` | Plot exported benchmark records (Python utility) |

Every command answers `-h`/`--help` on stdout with exit 0. Bare `aiperf` prints the command list. Top-level options: `-h, --help`, `-V, --version`, and `--install-completion [--shell <bash|zsh|fish>] [-o, --output <PATH>]`, which installs the completion script for the shell and, for bash and zsh unless oh-my-zsh already supplies the completion directory, adds its loader to the shell's rc file. `-V`/`--version` are answered wherever they appear on the command line, and a help flag ahead of `--` takes priority over them.

## `aiperf profile` Options

### Endpoint

#### `--request-timeout-seconds` `<REQUEST_TIMEOUT_SECONDS>`

Maximum time in seconds to wait for a single request to complete

#### `--read-idle-timeout-seconds` `<READ_IDLE_TIMEOUT_SECONDS>`

HTTP response-body idle limit in seconds; also bounds the streaming response-head wait (HTTP/2: fixed elapsed-time ceiling including upload, even while bytes move). Non-streaming time to first byte uses only the total timeout; the total deadline can always expire first (0 disables this idle/head bound)

#### `--wait-for-model-timeout` `<WAIT_FOR_MODEL_TIMEOUT>`

Maximum time in seconds to wait for the model to become ready (0 disables the readiness probe)

#### `--wait-for-model-interval` `<WAIT_FOR_MODEL_INTERVAL>`

Interval in seconds between model readiness checks

#### `--streaming` `[<STREAMING>]`

Request server-sent-events streaming; automatically disabled with a warning when the endpoint does not support it

Registry applicability: requires the selected transport to provide streaming capability. Composed providers: dry_run, grpc, http, sagemaker, websocket. Rule: transport.streaming.v1.

#### `--allow-empty-content`

Retain explicitly empty content or reasoning strings as timed responses for streaming OpenAI Chat Completions. This changes TTFT and all metrics using the shared response timeline, but TTFO still requires non-empty output and empty strings add no tokens.

#### `--use-server-token-count` `[<USE_SERVER_TOKEN_COUNT>]`

Trust the server's reported token counts over local tokenization

#### `--use-legacy-max-tokens`

Emit max_tokens instead of max_completion_tokens

#### `--download-video-content`

Download video content referenced by responses

#### `--session-header` `<SESSION_HEADER>`

Session-affinity header name

#### `--api-key` `<API_KEY>`

Authenticate requests with this bearer API key

#### `--custom-endpoint` `<CUSTOM_ENDPOINT>`

URL path override applied to every request

*Aliases: `--endpoint`, `--endpoint-path`*

#### `--url-strategy` `<URL_STRATEGY>`

URL-selection policy across the configured endpoint URLs

#### `--connection-reuse-strategy` `<CONNECTION_REUSE_STRATEGY>`

Connection-reuse policy: pooled, never, or sticky-user-sessions

#### `--request-content-type` `<REQUEST_CONTENT_TYPE>`

Request body content type: application/json or multipart/form-data

#### `--wait-for-model-mode` `<WAIT_FOR_MODEL_MODE>`

Readiness-probe mode: models, inference, or both

#### `--auth-type` `<AUTH_TYPE>`

Request signing method: sigv4 signs every request with AWS credentials (credential scope from --aws-service)

#### `--per-chunk-usage`

Request cumulative server usage on every streamed chat content chunk

#### `--uuid-and-strip`

Ask single-turn dataset composition to retain the first image payload for each UUID in a session and emit UUID-only references thereafter

#### `--aws-region` `<AWS_REGION>`

AWS region for SigV4-signed requests (e.g. `us-east-1`). Required when `--auth-type sigv4` (the `--auth-type` surface itself is a canonical option declared in `crate::canonical_options::endpoint`).

#### `--aws-profile` `<AWS_PROFILE>`

Named AWS credentials profile. Unset uses the AWS SDK's default credential chain (environment variables, instance role, `~/.aws` default profile).

#### `--aws-service` `<AWS_SERVICE>`

SigV4 signing name — the credential scope the signature is bound to, which is not always the API id (the `sagemaker-runtime` API signs as `sagemaker`). Required when `--auth-type sigv4`.

#### `--sagemaker-endpoint-name` `<SAGEMAKER_ENDPOINT_NAME>`

Name of the SageMaker endpoint to invoke. Usually the only AWS flag needed besides `--aws-region`: it selects the SageMaker transport, turns on SigV4 signing, and derives the runtime URL. Note that the endpoint type's usual path (e.g. `/v1/chat/completions`) is NOT used -- SageMaker routes on the request body, so every endpoint type is invoked through `/endpoints/{name}/invocations`.

#### `--sagemaker-target-model` `<SAGEMAKER_TARGET_MODEL>`

SageMaker `TargetModel` value, for multi-model endpoints only: SageMaker rejects requests that carry it on a single-model endpoint. Sent only when set, never derived from `-m`, since it is a relative model-artifact path. Not sent on streaming requests -- the streaming operation does not accept it.

#### `--sagemaker-inference-component-name` `<SAGEMAKER_INFERENCE_COMPONENT_NAME>`

SageMaker `InferenceComponentName` to target, for endpoints hosting multiple inference components.

#### `--sagemaker-target-variant` `<SAGEMAKER_TARGET_VARIANT>`

SageMaker production variant to pin every request to, bypassing the endpoint's traffic split. Use to benchmark one variant of an A/B deployment in isolation.

#### `--reset-kv-cache`

Reset the endpoint's KV cache before the run

#### `--reset-kv-cache-timeout-seconds` `<RESET_KV_CACHE_TIMEOUT_SECONDS>`

Timeout in seconds for each KV-cache reset request

#### `--reset-kv-cache-path` `<RESET_KV_CACHE_PATH>`

Origin-relative path override for the KV-cache reset request

#### `--server-profiler`

Run the server-profiler start/stop hooks around the benchmark

#### `--server-profiler-url` `<SERVER_PROFILER_URLS>`

Profiler control server URL(s), separate from inference URLs; repeat or use multiple values. Defaults to inference origins

#### `--server-profiler-start-body` `<SERVER_PROFILER_START_BODY>`

JSON object sent with profiler start requests. Defaults to an empty request body

#### `--server-profiler-timeout-seconds` `<SERVER_PROFILER_TIMEOUT_SECONDS>`

Timeout in seconds for each server-profiler request

#### `--server-profiler-start-path` `<SERVER_PROFILER_START_PATH>`

Origin-relative path override for the server-profiler start request

#### `--server-profiler-stop-path` `<SERVER_PROFILER_STOP_PATH>`

Origin-relative path override for the server-profiler stop request

#### `--dry-run`

Exercise the full benchmark pipeline without network I/O to the benchmarked endpoint: synthetic responses from an analytic latency model

#### `--dry-run-clock` `<DRY_RUN_CLOCK>`

Clock driver for --dry-run: `sim` (deterministic virtual time, default) or `real` (wall clock; required for live OTLP and MLflow streaming, which a virtual clock cannot drive)

#### `--dry-run-ttft-ms` `<DRY_RUN_TTFT_MS>`

Synthetic time-to-first-token floor for --dry-run, in milliseconds

#### `--dry-run-itl-ms` `<DRY_RUN_ITL_MS>`

Synthetic inter-token latency floor for --dry-run, in milliseconds

#### `--endpoint-type` `<ENDPOINT_TYPE>`

The API endpoint type to benchmark; determines request/response format and supported features (for example `chat`, `completions`, `embeddings`, `rankings`)

#### `--url` `<URL>`

Base URL(s) of the API server(s) to benchmark; repeatable, multi-token, and comma-separated for load balancing across multiple instances (`auto` resolves to the default endpoint, http://127.0.0.1:8000)

*Short: `-u`*

*Aliases: `--endpoint-url`*

#### `--header` `<HEADER>`

Custom HTTP headers to include with every request

*Short: `-H`*

#### `--extra-inputs` `<EXTRA_INPUTS>`

Additional input parameters to include in every API request payload

#### `--model` `<MODEL>`

Model name(s) to benchmark; a comma-separated list, repeatable (appends). Omitted or `auto` queries the endpoint's model listing and adopts the single served model

*Short: `-m`*

#### `--model-names` `<MODEL_NAMES>`

Model name(s) to benchmark; a comma-separated list, repeatable (appends) — same list surface as --model, including the `auto` discovery spelling

#### `--tokenizer` `<TOKENIZER>`

HuggingFace tokenizer identifier, local path, or `builtin` for token counting in prompts and responses (defaults to the primary model name; `auto` forces that derivation; a placeholder-looking model name keeps `builtin` with a warning)

Registry applicability: requires the selected endpoint to provide tokenizer capability. Composed providers: chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.tokenizer.v1.

#### `--tokenizer-revision` `<TOKENIZER_REVISION>`

Tokenizer version to load from HuggingFace Hub: a branch, tag, or full commit hash [default: main]

Registry applicability: requires the selected endpoint to provide tokenizer capability. Composed providers: chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.tokenizer.v1.

#### `--tokenizer-trust-remote-code`

Allow execution of custom code from HuggingFace Hub tokenizer repositories; only enable for trusted repositories

Registry applicability: requires the selected endpoint to provide tokenizer capability. Composed providers: chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.tokenizer.v1.

#### `--apply-chat-template`

Apply the tokenizer's chat template when counting input tokens

Registry applicability: requires the selected endpoint to provide tokenizer capability. Composed providers: chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.tokenizer.v1.

#### `--transport` `<TRANSPORT>`

Transport protocol for API requests (`http` or `sagemaker`); when no transport is authored, a `grpc://`/`grpcs://`/`ws://`/`wss://` endpoint URL selects gRPC/WebSocket (docs/rust/tutorials/grpc-transport.md)

*Aliases: `--transport-type`*

#### `--model-selection-strategy` `<MODEL_SELECTION_STRATEGY>`

Policy for assigning a model to each prompt when multiple models are specified: round_robin, random, or weighted

### Load

#### `--request-count` `<REQUEST_COUNT>`

The maximum number of requests to send; also the row cap for a streaming public dataset. Without a stop, suite datasets default to one full pass (docs/benchmark-modes/timing-modes-reference.md)

*Aliases: `--num-requests`*

#### `--concurrency` `<CONCURRENCY>`

Number of concurrent requests to maintain

#### `--warmup-request-count` `<WARMUP_REQUEST_COUNT>`

The maximum number of warmup requests to send before benchmarking

*Aliases: `--num-warmup-requests`*

#### `--warmup-duration` `<WARMUP_DURATION>`

The maximum duration in seconds for the warmup phase

#### `--warmup-requests-per-lane` `<WARMUP_REQUESTS_PER_LANE>`

Number of warmup requests issued per concurrency lane

#### `--num-warmup-sessions` `<NUM_WARMUP_SESSIONS>`

The number of sessions to use for the warmup phase

#### `--warmup-concurrency` `<WARMUP_CONCURRENCY>`

The concurrency value to use for the warmup phase

#### `--warmup-prefill-concurrency` `<WARMUP_PREFILL_CONCURRENCY>`

The prefill concurrency value to use for the warmup phase

#### `--warmup-request-rate` `<WARMUP_REQUEST_RATE>`

The request rate to use for the warmup phase

#### `--warmup-arrival-pattern` `<WARMUP_ARRIVAL_PATTERN>`

Warmup arrival pattern: poisson, gamma, constant, concurrency_burst, neyman_scott, bartlett_lewis, or cox. Case-insensitive; dashes and underscores are equivalent. With a rate, concurrency_burst selects Poisson, not burst scheduling

#### `--warmup-grace-period` `<WARMUP_GRACE_PERIOD>`

The grace period in seconds to wait for responses after warmup phase ends

#### `--warmup-concurrency-ramp-duration` `<WARMUP_CONCURRENCY_RAMP_DURATION>`

Duration in seconds to ramp warmup session concurrency from 1 to target

#### `--warmup-prefill-concurrency-ramp-duration` `<WARMUP_PREFILL_CONCURRENCY_RAMP_DURATION>`

Duration in seconds to ramp warmup prefill concurrency from 1 to target

#### `--warmup-request-rate-ramp-duration` `<WARMUP_REQUEST_RATE_RAMP_DURATION>`

Duration in seconds to ramp warmup request rate from a proportional minimum to target

#### `--agentic-cache-warmup-duration` `<AGENTIC_CACHE_WARMUP_DURATION>`

Additional agentic replay warmup duration in seconds

#### `--agentic-warmup-grace-period` `<AGENTIC_WARMUP_GRACE_PERIOD>`

AGENTIC_REPLAY only: grace period in seconds the auto-synthesized warmup barrier waits for in-flight priming requests after the warmup burst sends

#### `--request-rate` `<REQUEST_RATE>`

Target request rate in requests per second

#### `--request-rate-series` `<REQUEST_RATE_SERIES>`

JSON file containing request-rate points for piecewise-linear request-rate control

#### `--arrival-pattern` `<ARRIVAL_PATTERN>`

Sets the arrival pattern for the load generated by AIPerf

*Aliases: `--request-rate-mode`*

#### `--arrival-smoothness` `<ARRIVAL_SMOOTHNESS>`

Smoothness parameter for gamma distribution arrivals (--arrival-pattern gamma)

*Aliases: `--vllm-burstiness`*

#### `--user-centric-rate` `<USER_CENTRIC_RATE>`

Enable user-centric rate limiting mode with the specified request rate (QPS)

Registry applicability: requires the selected dataset_format to provide multi-turn-dataset capability. Composed providers: multi_turn. Rule: dataset_format.user_centric_multi_turn.v1.

#### `--num-users` `<NUM_USERS>`

The number of initial users to use for --user-centric-rate mode

Registry applicability: requires the selected dataset_format to provide multi-turn-dataset capability. Composed providers: multi_turn. Rule: dataset_format.user_centric_multi_turn.v1.

#### `--prefill-concurrency` `<PREFILL_CONCURRENCY>`

Max concurrent requests waiting for first token (prefill phase)

#### `--concurrency-ramp-duration` `<CONCURRENCY_RAMP_DURATION>`

Duration in seconds to ramp session concurrency from 1 to target

#### `--prefill-concurrency-ramp-duration` `<PREFILL_CONCURRENCY_RAMP_DURATION>`

Duration in seconds to ramp prefill concurrency from 1 to target

#### `--request-rate-ramp-duration` `<REQUEST_RATE_RAMP_DURATION>`

Duration in seconds to ramp request rate from a proportional minimum to target

#### `--failed-request-threshold` `<FAILED_REQUEST_THRESHOLD>`

Abort early when failed_records / total_records exceeds this ratio (0..=1, e.g. 0.1). Opt in to fail a mixed-success run after a server outage; otherwise connect failures back off and the existing exit policy is retained

#### `--benchmark-duration` `<BENCHMARK_DURATION>`

Maximum benchmark runtime in seconds; on a streaming public dataset it removes the implied request-count row cap

#### `--benchmark-grace-period` `<BENCHMARK_GRACE_PERIOD>`

The grace period in seconds to wait for responses after benchmark duration ends

#### `--request-cancellation-rate` `<REQUEST_CANCELLATION_RATE>`

Percentage (0-100) of requests to cancel for testing cancellation handling

#### `--request-cancellation-delay` `<REQUEST_CANCELLATION_DELAY>`

Seconds to wait after the request is fully sent before cancelling

#### `--fixed-schedule`

Run requests according to timestamps specified in the input dataset

Registry applicability: requires the selected sampler to provide stable-sequential-replay capability. Composed providers: sequential. Rule: sampler.fixed_schedule_replay.v1.

#### `--no-fixed-schedule`

Suppress the automatic switch to fixed-schedule mode for trace datasets that carry per-record timestamps; weka_trace is promoted by type instead, since its timing is nested per request and its input is usually a directory. For weka_trace and tracelab, --ignore-trace-delays and --use-think-time-only also suppress promotion. Not supported with --config; author the phase type in YAML instead

#### `--fixed-schedule-auto-offset` `[<FIXED_SCHEDULE_AUTO_OFFSET>]`

Automatically normalize timestamps in fixed schedule by shifting all timestamps so the first timestamp becomes 0

Registry applicability: requires the selected sampler to provide stable-sequential-replay capability. Composed providers: sequential. Rule: sampler.fixed_schedule_replay.v1.

#### `--fixed-schedule-start-offset` `<FIXED_SCHEDULE_START_OFFSET>`

Start offset in milliseconds for fixed schedule replay

Registry applicability: requires the selected sampler to provide stable-sequential-replay capability. Composed providers: sequential. Rule: sampler.fixed_schedule_replay.v1.

#### `--fixed-schedule-end-offset` `<FIXED_SCHEDULE_END_OFFSET>`

End offset in milliseconds for fixed schedule replay

Registry applicability: requires the selected sampler to provide stable-sequential-replay capability. Composed providers: sequential. Rule: sampler.fixed_schedule_replay.v1.

#### `--arrival-cluster-size` `<ARRIVAL_CLUSTER_SIZE>`

Mean cluster size for neyman_scott or bartlett_lewis arrivals (default 10)

#### `--warmup-arrival-cluster-size` `<WARMUP_ARRIVAL_CLUSTER_SIZE>`

Warmup mean cluster size for neyman_scott or bartlett_lewis arrivals

#### `--arrival-cluster-span` `<ARRIVAL_CLUSTER_SPAN>`

Cluster span in seconds for neyman_scott or bartlett_lewis arrivals (default 1)

#### `--warmup-arrival-cluster-span` `<WARMUP_ARRIVAL_CLUSTER_SPAN>`

Warmup cluster span in seconds

#### `--arrival-intensity-shape` `<ARRIVAL_INTENSITY_SHAPE>`

Cox intensity gamma shape (default 1)

#### `--warmup-arrival-intensity-shape` `<WARMUP_ARRIVAL_INTENSITY_SHAPE>`

Warmup Cox intensity gamma shape

#### `--arrival-intensity-interval` `<ARRIVAL_INTENSITY_INTERVAL>`

Cox intensity redraw interval in seconds (default 1)

#### `--warmup-arrival-intensity-interval` `<WARMUP_ARRIVAL_INTENSITY_INTERVAL>`

Warmup Cox intensity redraw interval in seconds

#### `--goodput` `<GOODPUT>`

Service-level objectives for goodput as space-separated KEY:VALUE pairs (metric tag and threshold in the metric's display unit)

### Input

#### `--config` `<CONFIG>`

Config-v2 file (YAML or JSON) to drive the benchmark; CLI flags override file values

*Short: `-f`*

#### `--dataset-cache-archive` `<DATASET_CACHE_ARCHIVE>`

Restore prepared content from an archive created by `aiperf cache create`, without local dataset loading/recomposition; existing untyped local files may still be probed for format. Ordinary scheduled remote sources are independently resolved and may be downloaded; offline mode uses verified remote caches. Diagnostic `aiperf cache restore` performs no remote acquisition or dataset recomposition, but may probe local formats. Single-process execution only

#### `--num-conversations` `<NUM_CONVERSATIONS>`

The total number of conversations to issue during benchmarking, including from ordinary file datasets. When --num-dataset-entries is not explicitly set, also sizes synthetic and random_pool datasets and limits file-backed Weka source selection; --num-dataset-entries takes precedence over this fallback. Generated conversations can be reused until benchmarking is complete. Pass a comma-separated list (e.g. --num-conversations 50,100,200) to sweep over session-bounded run lengths; the list becomes a sweep on phases.profiling.sessions

*Aliases: `--num-sessions`, `--conversation-num`*

#### `--synthetic-input-tokens-mean` `<SYNTHETIC_INPUT_TOKENS_MEAN>`

Mean number of tokens for synthetically generated input prompts. The value counts the special tokens the `--tokenizer` adds (e.g. BOS) and any prompt-budget overhead (chat-template wrapping under `--apply-chat-template`, cache-bust markers), so prompt text is generated around this value minus both. The server sees this length only when it uses the same tokenizer and adds nothing outside the budget (a chat endpoint wraps messages in its own template unless `--apply-chat-template` budgets that wrapping). `--seq-dist` pairs skip the special-token subtraction but still lose the overhead. Pass a comma-separated list (e.g. --isl 128,512,2048) to sweep over multiple input lengths; the list becomes a sweep on datasets.main.prompts.isl.mean

*Aliases: `--prompt-input-tokens-mean`, `--isl`*

#### `--synthetic-input-tokens-stddev` `<SYNTHETIC_INPUT_TOKENS_STDDEV>`

Standard deviation for synthetic input prompt token lengths. Pass a comma-separated list (e.g. --isl-stddev 10,50,200) to sweep over multiple stddev values; the list becomes a sweep on datasets.main.prompts.isl.stddev. Pair with a zip-mode --isl sweep to model realistic small/medium/large traffic shapes

*Aliases: `--prompt-input-tokens-stddev`, `--isl-stddev`*

#### `--prompt-corpus` `<PROMPT_CORPUS>`

Source corpus for synthetic prompt text: 'sonnet' (Shakespeare sonnets) or 'coding' (code, shell output, JSON, tracebacks, diffs)

#### `--output-tokens-mean` `<OUTPUT_TOKENS_MEAN>`

Mean number of tokens to request in model outputs via `max_completion_tokens` field. Controls response length for synthetic and some custom datasets; ordinary single_turn and multi_turn files use it as a fallback when a turn has no authored output_length. When not set, the model determines output length unless the dataset supplies it. Pass a comma-separated list (e.g. --osl 64,128,256) to sweep over multiple output lengths; the list becomes a sweep on datasets.main.prompts.osl.mean

*Aliases: `--prompt-output-tokens-mean`, `--osl`*

#### `--output-tokens-stddev` `<OUTPUT_TOKENS_STDDEV>`

Standard deviation for output token length requests. Pass a comma-separated list (e.g. --osl-stddev 10,50) to sweep over multiple stddev values; the list becomes a sweep on datasets.main.prompts.osl.stddev

*Aliases: `--prompt-output-tokens-stddev`, `--osl-stddev`*

#### `--audio-length-mean` `<AUDIO_LENGTH_MEAN>`

Mean duration in seconds for synthetically generated audio files

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--audio-length-stddev` `<AUDIO_LENGTH_STDDEV>`

Standard deviation for synthetic audio duration in seconds

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--audio-format` `<AUDIO_FORMAT>`

File format for generated audio files

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--audio-batch-size` `<AUDIO_BATCH_SIZE>`

The number of audio inputs to include in each request

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

*Aliases: `--batch-size-audio`*

#### `--audio-depths` `<AUDIO_DEPTHS>`

List of audio bit depths in bits to randomly select from when generating audio files

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--audio-sample-rates` `<AUDIO_SAMPLE_RATES>`

A list of audio sample rates to randomly select from in kHz

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--audio-num-channels` `<AUDIO_NUM_CHANNELS>`

Number of audio channels for synthetic audio generation

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--rankings-passages-mean` `<RANKINGS_PASSAGES_MEAN>`

Mean number of passages to include per ranking request

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--rankings-passages-stddev` `<RANKINGS_PASSAGES_STDDEV>`

Standard deviation for number of passages per ranking request

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--rankings-passages-prompt-token-mean` `<RANKINGS_PASSAGES_PROMPT_TOKEN_MEAN>`

Mean token length for each passage in ranking requests

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--rankings-passages-prompt-token-stddev` `<RANKINGS_PASSAGES_PROMPT_TOKEN_STDDEV>`

Standard deviation for passage token lengths in ranking requests

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--rankings-query-prompt-token-mean` `<RANKINGS_QUERY_PROMPT_TOKEN_MEAN>`

Mean token length for query text in ranking requests

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--rankings-query-prompt-token-stddev` `<RANKINGS_QUERY_PROMPT_TOKEN_STDDEV>`

Standard deviation for query token lengths in ranking requests

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

Registry applicability: requires the selected endpoint to provide output-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.output_modality.v1.

#### `--video-width` `<VIDEO_WIDTH>`

Video frame width in pixels

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-height` `<VIDEO_HEIGHT>`

Video frame height in pixels

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-duration` `<VIDEO_DURATION>`

Duration in seconds for each synthetically generated video clip

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-fps` `<VIDEO_FPS>`

Frames per second for generated video

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-format` `<VIDEO_FORMAT>`

Container format for generated video files

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-codec` `<VIDEO_CODEC>`

Video codec for generated video files

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-synth-type` `<VIDEO_SYNTH_TYPE>`

Algorithm for generating synthetic video content

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-audio-num-channels` `<VIDEO_AUDIO_NUM_CHANNELS>`

Number of audio channels to embed in generated video files. 0 = disabled (no audio track, default), 1 = mono, 2 = stereo

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-audio-sample-rate` `<VIDEO_AUDIO_SAMPLE_RATE>`

Audio sample rate in Hz or kHz for the embedded audio track

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-audio-codec` `<VIDEO_AUDIO_CODEC>`

Audio codec for the embedded audio track

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--video-batch-size` `<VIDEO_BATCH_SIZE>`

Number of video files to include in each multimodal request

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

*Aliases: `--batch-size-video`*

#### `--video-audio-depth` `<VIDEO_AUDIO_DEPTH>`

Audio bit depth for the embedded audio track

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-width-mean` `<IMAGE_WIDTH_MEAN>`

Mean width in pixels for synthetically generated images

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-width-stddev` `<IMAGE_WIDTH_STDDEV>`

Standard deviation for synthetic image widths in pixels

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-height-mean` `<IMAGE_HEIGHT_MEAN>`

Mean height in pixels for synthetically generated images

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-height-stddev` `<IMAGE_HEIGHT_STDDEV>`

Standard deviation for synthetic image heights in pixels

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-batch-size` `<IMAGE_BATCH_SIZE>`

Number of images to include in each multimodal request

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

*Aliases: `--batch-size-image`*

#### `--image-format` `<IMAGE_FORMAT>`

Image file format for generated images

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-source` `<IMAGE_SOURCE>`

Source image generation mode (default `noise`)

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--image-source-sampling` `<IMAGE_SOURCE_SAMPLING>`

How source images are selected from finite image sources selected by `--image-source assets` or `--image-source <directory>`

Registry applicability: requires the selected endpoint to provide input-modality capability. Composed providers: audio_transcription, chat, chat_embeddings, cohere_rankings, completions, embeddings, hf_tei_rankings, huggingface_generate, image_edit, image_generation, image_retrieval, kserve_chat, kserve_completions, kserve_embeddings, kserve_v1_predict, kserve_v2_embeddings, kserve_v2_images, kserve_v2_infer, kserve_v2_rankings, kserve_v2_vlm, messages, nim_embeddings, nim_rankings, nvext_token_data, ollama_chat, ollama_embed, ollama_embeddings, ollama_generate, raw, realtime, responses, riva_analyze_entities, riva_analyze_intent, riva_asr, riva_natural_query, riva_punctuate_text, riva_text_classify, riva_token_classify, riva_transform_text, riva_tts, sglang_generate, sglang_runtime_v1_generate, sglang_runtime_v1_text_generate, solido_rag, template, video_generation, vllm_generate, vllm_grpc_generate. Rule: endpoint.input_modality.v1.

#### `--prompt-batch-size` `<PROMPT_BATCH_SIZE>`

Number of text inputs to include in each request for batch processing endpoints

*Short: `-b`*

*Aliases: `--batch-size-text`, `--batch-size`*

#### `--prompt-prefix-pool-size` `<PROMPT_PREFIX_POOL_SIZE>`

Number of distinct prefix prompts to generate for K-V cache testing

*Aliases: `--prefix-prompt-pool-size`, `--num-prefix-prompts`*

#### `--prompt-prefix-length` `<PROMPT_PREFIX_LENGTH>`

Token length of each generated prefix prompt

*Aliases: `--prefix-prompt-length`*

#### `--shared-system-prompt-length` `<PROMPT_PREFIX_SHARED_SYSTEM_LENGTH>`

Token length of the shared system-prompt prefix prepended to every prompt

Registry applicability: requires the selected endpoint to provide system-message capability. Composed providers: chat, chat_embeddings, kserve_chat, messages, responses, sglang_runtime_v1_text_generate, vllm_grpc_generate. Rule: endpoint.system_message.v1.

#### `--user-context-prompt-length` `<PROMPT_PREFIX_USER_CONTEXT_LENGTH>`

Token length of the per-user context suffix appended after the shared system prompt

#### `--random-range-ratio` `<PROMPT_RANDOM_RANGE_RATIO>`

Sample ISL and OSL uniformly from a ratio-defined integer window around the configured means

#### `--random-corpus-style` `<PROMPT_RANDOM_CORPUS_STYLE>`

Benchmark style for RANDOM corpus generation

#### `--num-dataset-entries` `<NUM_DATASET_ENTRIES>`

Total number of unique entries to generate for the dataset. For random_pool files, sizes generated conversations without limiting pool rows. Does not cap source records in single_turn, multi_turn, raw_payload, or most trace files. For weka_trace files, selects only the first eligible traces up to this limit; use --num-conversations to limit conversations issued from ordinary files. On a streaming public-dataset key that is not entries-first this does not raise the implied request-count cap — use --request-count or --num-conversations (docs/benchmark-datasets.md)

*Aliases: `--num-prompts`*

#### `--session-turns-mean` `<SESSION_TURNS_MEAN>`

Mean number of request-response turns per conversation. Pass a comma-separated list (e.g. --conversation-turn-mean 1,3,8) to sweep over multiple turn-mean values; the list becomes a sweep on datasets.main.turns.mean

*Aliases: `--conversation-turn-mean`*

#### `--session-turns-stddev` `<SESSION_TURNS_STDDEV>`

Standard deviation for number of turns per conversation

*Aliases: `--conversation-turn-stddev`*

#### `--session-turn-delay-mean` `<SESSION_TURN_DELAY_MEAN>`

Mean delay in milliseconds between consecutive turns within a multi-turn conversation

*Aliases: `--conversation-turn-delay-mean`*

#### `--session-turn-delay-stddev` `<SESSION_TURN_DELAY_STDDEV>`

Standard deviation for turn delays in milliseconds

*Aliases: `--conversation-turn-delay-stddev`*

#### `--session-delay-ratio` `<SESSION_DELAY_RATIO>`

Multiplier for scaling all turn delays within conversations

*Aliases: `--conversation-turn-delay-ratio`*

#### `--sequence-distribution` `<SEQUENCE_DISTRIBUTION>`

Distribution of (ISL, OSL) pairs with probabilities for mixed workload simulation

*Aliases: `--seq-dist`*

#### `--context-mode` `<CONTEXT_MODE>`

Context construction mode for replayed turns: deltas_without_responses, deltas_with_responses, message_array_with_responses, or message_array_without_responses

#### `--input-file` `<INPUT_FILE>`

Path to file or directory containing benchmark dataset, or a remote reference: hf://[datasets/]\<org>/\<repo>[@\<rev>][/\<path>], an https:// / http:// URL, or an s3://\<bucket>/\<key>[?versionId=\<id>] reference downloaded into a local cache before the run

#### `--public-dataset` `<PUBLIC_DATASET>`

Pre-configured public dataset to download and use for benchmarking (e.g., `sharegpt`); a bare run on a streaming catalog key loads at most the implied profiling request count (10 at the default concurrency), so set an explicit corpus bound (docs/benchmark-datasets.md)

#### `--hf-dataset` `<HF_DATASET>`

Hugging Face dataset repository ID to load directly, bypassing the public dataset catalog

#### `--hf-subset` `<HF_DATASET_SUBSET>`

Hugging Face dataset subset/config name to override the default (for example 'sharegpt4o')

#### `--hf-split` `<HF_DATASET_SPLIT>`

Hugging Face dataset split to load (for example `train`)

#### `--hf-revision` `<HF_DATASET_REVISION>`

Hugging Face dataset revision: a branch, tag, or commit hash

#### `--hf-text-column` `<HF_TEXT_COLUMN>`

Name of the input text column in the Hugging Face dataset

#### `--hf-output-column` `<HF_OUTPUT_COLUMN>`

Name of the output (response) column in the Hugging Face dataset

#### `--hf-output-len` `<HF_OUTPUT_LEN>`

Synthetic output length for generated responses; only supported by --hf-format hf

#### `--hf-format` `<HF_DATASET_FORMAT>`

Hugging Face dataset row format: hf, hf_conversation, or hf_instruction_response [default: hf]

#### `--hf-weka-dataset` `<HF_WEKA_DATASET>`

Hugging Face dataset repo for the generic Weka loader (for example semianalysisai/cc-traces-weka-formatted); requires --public-dataset weka_hf

#### `--dataset-filter` `<DATASET_FILTER>`

Dataset-specific filter in key=value form; repeat for multiple filters; requires a public dataset whose loader declares filter support (h_cua_perf, exgentic, exgentic_v2, mooncake_hf), the generic --hf-dataset source, or a file dataset (--input-file), where keys pass through as loader options

#### `--custom-dataset-type` `<CUSTOM_DATASET_TYPE>`

Format specification for custom dataset provided via `--input-file`

#### `--graph-format` `<GRAPH_FORMAT>`

Graph input format for `--input-file`; accepts any built-in graph format

#### `--graph-recording-source` `<GRAPH_RECORDING_SOURCE>`

Recorded-agent source decoder (the producer format of the recording)

#### `--graph-include-subagents` `[<GRAPH_INCLUDE_SUBAGENTS>]`

Whether direct subagent sessions participate in replay

#### `--graph-replay-root` `<GRAPH_REPLAY_ROOT>`

Root directory for manifest-relative recordings and task assets

#### `--graph-execute-tools`

Execute recorded tool commands rather than retaining recorded gaps

#### `--graph-tool-image` `<GRAPH_TOOL_IMAGE>`

Fallback image for a low-level tool recipe without an adapter image

#### `--graph-pinch-image` `<GRAPH_PINCH_IMAGE>`

PinchBench environment image

#### `--graph-tool-command-timeout` `<GRAPH_TOOL_COMMAND_TIMEOUT>`

Per-command deadline in seconds

#### `--graph-tool-container-stop-timeout` `<GRAPH_TOOL_CONTAINER_STOP_TIMEOUT>`

Container stop/removal deadline in seconds

#### `--graph-tool-session-close-grace` `<GRAPH_TOOL_SESSION_CLOSE_GRACE>`

Session-shell graceful shutdown deadline in seconds

#### `--hf-mooncake-dataset` `<HF_MOONCAKE_DATASET>`

Hugging Face dataset repo for the generic Mooncake trajectory loader (for example org/trajectory-dataset); auto-selects --public-dataset mooncake_hf

#### `--graph-emit-warmup`

Emit one excluded warmup plan before each trace

#### `--graph-resume`

Resume an interrupted manifest run

#### `--graph-playback-output` `<GRAPH_PLAYBACK_OUTPUT>`

Opt-in Playback Bundle v1 output directory for recorded-agent replay; one execution subdirectory is written per completed replay trace this invocation actually dispatches

#### `--graph-atif-aggregated-steps` `<GRAPH_ATIF_AGGREGATED_STEPS>`

Policy for Harbor ATIF steps with `llm_call_count > 1`: `refuse` (default) refuses the whole trajectory; `reconstruct` lowers each aggregated step to one reconstructed call labeled `aggregated_step` (lossy; never counts toward the acceptance bar). Only valid with `--graph-recording-source harbor_atif`

#### `--system-prompt` `<SYSTEM_PROMPT>`

System prompt text prepended to requests

Registry applicability: requires the selected endpoint to provide system-message capability. Composed providers: chat, chat_embeddings, kserve_chat, messages, responses, sglang_runtime_v1_text_generate, vllm_grpc_generate. Rule: endpoint.system_message.v1.

#### `--system-prompt-file` `<SYSTEM_PROMPT_FILE>`

Path to a file whose contents are used as the system prompt

Registry applicability: requires the selected endpoint to provide system-message capability. Composed providers: chat, chat_embeddings, kserve_chat, messages, responses, sglang_runtime_v1_text_generate, vllm_grpc_generate. Rule: endpoint.system_message.v1.

#### `--dataset-sampling-strategy` `<DATASET_SAMPLING_STRATEGY>`

Strategy for selecting dataset entries during benchmarking: sequential, shuffle, or random

#### `--isl-block-size` `<ISL_BLOCK_SIZE>`

Token block size for hash-based prompt synthesis when dataset entries carry hash_ids

*Aliases: `--prompt-input-tokens-block-size`, `--synthetic-input-tokens-block-size`*

#### `--ignore-trace-delays`

Ignore relative scheduled inter-turn delays or graph edge delays; trajectory WEKA replay also drops per-turn timestamps and API times. Under a fixed schedule the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace and tracelab it therefore suppresses fixed-schedule auto-promotion, and an explicit --fixed-schedule wins and the flag is ignored

#### `--use-think-time-only`

For weka_trace and tracelab inputs, schedule turns using only the recorded per-request think_time instead of the full inter-arrival delta. For dynamo_trace/aiperf_trace recorded replay, true is reported as ineffective and recorded timing is preserved. Under a fixed schedule the recorded timestamps drive dispatch, so this flag has no effect there; for weka_trace and tracelab it therefore suppresses fixed-schedule auto-promotion, and an explicit --fixed-schedule wins and the flag is ignored.

#### `--synthesis-speedup-ratio` `<SYNTHESIS_SPEEDUP_RATIO>`

Multiplier for timestamp scaling in synthesized traces

#### `--synthesis-prefix-len-multiplier` `<SYNTHESIS_PREFIX_LEN_MULTIPLIER>`

Multiplier for core prefix branch lengths in radix tree

#### `--synthesis-prefix-root-multiplier` `<SYNTHESIS_PREFIX_ROOT_MULTIPLIER>`

Number of independent radix trees to distribute traces across

#### `--synthesis-prompt-len-multiplier` `<SYNTHESIS_PROMPT_LEN_MULTIPLIER>`

Multiplier for leaf path (unique prompt) lengths

#### `--synthesis-output-len-multiplier` `<SYNTHESIS_OUTPUT_LEN_MULTIPLIER>`

Multiplier for output lengths in synthesized traces

#### `--synthesis-max-isl` `<SYNTHESIS_MAX_ISL>`

Maximum input sequence length for filtering

#### `--synthesis-max-osl` `<SYNTHESIS_MAX_OSL>`

Maximum output sequence length for filtering. For recorded graph replay, output capping applies only to weka_trace/tracelab; dynamo_trace/aiperf_trace preserve recorded output budgets and report this control as ineffective.

#### `--trace-idle-gap-cap-seconds` `<TRACE_IDLE_GAP_CAP_SECONDS>`

Hard ceiling (seconds) for idle gaps within each individual trace

#### `--max-context-length` `<MAX_CONTEXT_LENGTH>`

Maximum context length in tokens for trace synthesis and replay

#### `--trace-session-sample-ratio` `<TRACE_SESSION_SAMPLE_RATIO>`

Fraction of trace sessions to keep for replay, sampled whole-session to preserve multi-turn integrity; deterministic when `--random-seed` is set

#### `--inter-turn-delay-cap-seconds` `<INTER_TURN_DELAY_CAP_SECONDS>`

Clamp per-turn replay delays to at most this many seconds (authored graphs: dag_jsonl only; conditional_graph uses edge anchors)

#### `--max-idle-gap-cap-seconds` `<MAX_IDLE_GAP_CAP_SECONDS>`

Collapse idle gaps between consecutive requests across all sessions to at most this many seconds

#### `--replay-speedup` `<REPLAY_SPEEDUP>`

Trace replay wall-clock compression (10 = 10x faster than recorded)

#### `--open-loop-replay` `[<OPEN_LOOP_REPLAY>]`

Open-loop replay (default): each session starts at its absolute recorded timestamp, scaled by --replay-speedup

#### `--no-open-loop-replay`

Disable `--open-loop-replay`

#### `--hf-mooncake-split` `<HF_MOONCAKE_SPLIT>`

Hugging Face split for mooncake_hf (for example train or test) [default: test]

#### `--open-loop-strict`

In open-loop replay, fire every trace row at its absolute recorded timestamp as an independent single-turn session, trading away multi-turn grouping and session metrics

#### `--omit-kv-hints`

Drop recorded KV-cache hints (hash_ids, block_size) from replayed request bodies, for strict frontends that reject unknown parameters

#### `--force-min-tokens` `[<FORCE_MIN_TOKENS>]`

Pin min_tokens to the recorded output length so replayed generations match recorded lengths

#### `--no-force-min-tokens`

Disable `--force-min-tokens`

#### `--mooncake-trace-to-hf-mapping` `<MOONCAKE_TRACE_TO_HF_MAPPING>`

Mooncake target field to dotted source column path for mooncake_hf (target=source); targets are session_id, messages, tools, output_length, extra, or extra.PARAMETER

#### `--prefetch-media-urls`

Download remote image URLs before the run starts

#### `--allow-dataset-wrap` `[<ALLOW_DATASET_WRAP>]`

Allow weka/agentic replay and authored dag_jsonl/conditional_graph inputs to wrap (reuse distinct eligible traces across concurrency lanes) when concurrency exceeds the loaded pool; recorded replay defaults to false, authored graphs to true

#### `--no-allow-dataset-wrap`

Disable `--allow-dataset-wrap`

#### `--cache-bust` `<CACHE_BUST>`

Strategy for defeating prefix-cache reuse between requests: none, system_prefix, system_suffix, first_turn_prefix, first_turn_suffix, warmup_isolation_system, or warmup_isolation_first_turn

Registry applicability: requires the selected endpoint to provide cache-bust capability. Composed providers: chat, kserve_chat, messages, responses. Rule: endpoint.cache_bust.v1.

#### `--cache-bust-media-uuids`

Append the trajectory's RID digest to every media uuid; requires a RID --cache-bust target and --endpoint-type chat

#### `--prefix-reuse-fraction` `<PREFIX_REUSE_FRACTION>`

Fraction of synthetic prompts that reuse a shared leading prefix (0-1)

#### `--prefix-reuse-ratio` `<PREFIX_REUSE_RATIO>`

Shared-prefix fraction of each reusing prompt's length (0-1)

#### `--weka-nested-timestamp-basis` `<WEKA_NESTED_TIMESTAMP_BASIS>`

Interpretation of timestamps inside Weka subagent entries: `absolute` treats them as root-trace timestamps, `relative` adds the subagent marker timestamp, and `auto` selects relative for the entire corpus if any child precedes its marker by more than 1 microsecond, otherwise absolute. Full-input validation always runs; auto is a heuristic and cannot detect every mixed or malformed convention. Use an explicit basis when the producer convention is known

#### `--end-conversation-on-truncation` `[<END_CONVERSATION_ON_TRUNCATION>]`

End a multi-turn conversation as soon as a turn is truncated by the output-token cap (finish_reason=length, Anthropic stop_reason=max_tokens, or an incomplete Responses reply), skipping its remaining turns; the truncated turn is still measured. Default: on for the SPEED-Bench qualitative public datasets (and their per-category splits), spec_al_mtbench, and file datasets with format speed_bench_qualitative, off otherwise. Rejected for DAG datasets and agentic replay. The ended-conversation and skipped-turn counts are recorded in the phase statistics and exported as conversations_ended_on_truncation and turns_skipped_on_truncation on scheduled runs, including controller-routed distributed runs; independent distributed reports omit them

#### `--no-end-conversation-on-truncation`

Disable `--end-conversation-on-truncation`

#### `--agent-harness-headers` `<AGENT_HARNESS_HEADERS>`

Harness header dialect a generated_agent run stamps on every request: `none` (default), `claude-code` or `codex`

#### `--dynamo-session-final`

Mark the last request of each generated_agent session so Dynamo can release its session state

#### `--agent-arrival-rate-scale` `<AGENT_ARRIVAL_RATE_SCALE>`

Multiplier applied to a generated_agent arrival schedule's rates; refused for a streams profile

#### `--plan-fidelity-gate`

Fail a generated_agent run (exit 1) unless every planned request succeeded with completion usage equal to its planned output budget and every planned abort aborted

#### `--agent-salt` `<AGENT_SALT>`

Salt for a generated_agent run's block labels past the shared prefix: `run` (default) derives it from the run's execution nonce, `none` sends unsalted labels, and `fixed:<u64>` (ASCII decimal digits) replays a recorded salt so two runs send identical token content

#### `--agent-execution-nonce` `<AGENT_EXECUTION_NONCE>`

Execution nonce (a UUID) for a generated_agent run, replaying an earlier run's identity: its harness wire session IDs and, with the default `run` salt, its block-label salt. The plan-context artifact labels the run as a replayed identity. Omit it and every run mints a fresh nonce

#### `--replay-engine` `<REPLAY_ENGINE>`

Replay engine: trajectory (trajectory replay: each lane enters a recorded session tree at a point in time, primes its history, replays and recycles; the agentic replay engine, default for weka_trace (except when a profiling `fixed_schedule` phase is authored, which resolves to graph) and for dag_jsonl under timing_mode agentic_replay) or graph (the graph engine: the dataset compiled to one graph plan; default for other runs)

#### `--scenario` `<SCENARIO>`

Lock all benchmark invariants for a named scenario ('agentx', 'inferencex-agentx-mvp', 'recorded-agent-default' or 'agentperf-v2'); conflicts fail at startup unless --unsafe-override is passed

#### `--trajectory-start-min-ratio` `<TRAJECTORY_START_MIN_RATIO>`

AGENTIC_REPLAY only: lower bound on the random start position within each trajectory, as a fraction of the trace's total turn count

#### `--trajectory-start-max-ratio` `<TRAJECTORY_START_MAX_RATIO>`

AGENTIC_REPLAY only: upper bound on the random start position within each trajectory, as a fraction of the trace's total turn count

#### `--burst-phase-starts`

AGENTIC_REPLAY and the AgentPerf v2 loop (either engine): collapse warmup-start and profiling-start dispatches into synchronized bursts instead of spreading them by recorded offsets

#### `--finite-replay`

AGENTIC_REPLAY only: run each selected root once at its recorded turn 0 and drain its descendants without recycling lanes; selects at most --concurrency roots, so raise concurrency to cover the dataset

#### `--content-server`

Enable the run-owned content server that publishes generated media files over HTTP for the endpoint to fetch

#### `--no-content-server`

Disable the run-owned content server

#### `--content-server-dir` `<CONTENT_SERVER_DIR>`

Existing directory of media files to publish; setting it activates file publishing

#### `--content-server-host` `<CONTENT_SERVER_HOST>`

Interface to bind (loopback by default); also the host embedded in generated media URLs, so set an address a remote inference server can reach

#### `--content-server-port` `<CONTENT_SERVER_PORT>`

Listener port for the content server

#### `--content-server-max-tracked-records` `<CONTENT_SERVER_MAX_TRACKED_RECORDS>`

Recent completed transfers retained in memory

#### `--system-idle-gap-cap-seconds` `<SYSTEM_IDLE_GAP_CAP_SECONDS>`

AGENTIC_REPLAY only: maximum time in seconds the replay may remain globally idle while future requests are scheduled

### Output

#### `--export-outputs-json`

Export per-request model outputs to the run's outputs JSON file

#### `--no-export-outputs-json`

Disable `--export-outputs-json`

#### `--plot-required`

Make an auto-plot failure determine the profile exit status

#### `--auto-plot` `[<AUTO_PLOT>]`

Invoke the supported aiperf plot utility after a successful profile

#### `--no-auto-plot`

Disable `--auto-plot`

#### `--export-http-trace`

Export the raw HTTP request/response trace for the run

#### `--show-trace-timing`

Native summaries always retain computed HTTP timing metrics. This flag requests their console presentation; it also enables the raw trace export, because the timing presentation folds into `trace`.

#### `--export-level` `<EXPORT_LEVEL>`

Which output files to generate: `summary` (aggregate metrics only), `records` (adds per-request metrics), or `raw` (adds raw request/response data)

*Aliases: `--profile-export-level`*

#### `--profile-export-prefix` `<PROFILE_EXPORT_PREFIX>`

Base filename for all exported files (for example `foo.csv`, `foo.jsonl`); an empty value authors the literal stem `.` (files like `..jsonl`)

*Aliases: `--profile-export-file`*

#### `--profile-artifact-contract` `<PROFILE_ARTIFACT_CONTRACT>`

Profile artifact contract: `native` (the default) or `agentx-1.0.12`

#### `--ui` `<UI>`

UI mode: simple (progress rows), none, or dashboard (an interactive full-screen dashboard on a TTY, falling back to simple otherwise); it also selects the live-statistics cadence. Defaults to dashboard on an interactive terminal and none when stdout is not a TTY. `none` disables live progress only — log verbosity is controlled by --log-level

*Aliases: `--ui-type`*

#### `--artifact-dir` `<ARTIFACT_DIR>`

Output directory for all benchmark artifacts

*Aliases: `--output-artifact-dir`*

### Telemetry

#### `--sketch-metrics`

Enable bounded-memory sketch retention for per-record metrics

#### `--usage-diff-threshold-pct` `<USAGE_DIFF_THRESHOLD_PCT>`

Warn when client and server token counts differ by more than this percentage (0..100)

#### `--osl-mismatch-threshold-pct` `<OSL_MISMATCH_THRESHOLD_PCT>`

Output-length mismatch percentage allowance (0..100), capped by --osl-mismatch-max-tokens

#### `--osl-mismatch-max-tokens` `<OSL_MISMATCH_MAX_TOKENS>`

Absolute cap on the output-length mismatch allowance (at least 1 token)

#### `--steady-state`

Enable closed-loop steady-state windowing for concurrency-target runs

#### `--slice-duration` `<SLICE_DURATION>`

Divide the benchmark timeline into fixed-length windows of this many seconds and compute metrics per window

#### `--server-metrics` `<SERVER_METRICS>`

Enable server-metrics collection and scrape these URLs

#### `--server-metrics-formats` `<SERVER_METRICS_FORMATS>`

Server-metrics output formats (space- or comma-separated)

#### `--no-server-metrics`

Disable server metrics collection entirely

#### `--otel-url` `<OTEL_URL>`

OTLP metrics endpoint URL (the exporter appends /v1/metrics)

#### `--gen-ai-provider` `<GEN_AI_PROVIDER>`

GenAI provider label attached to OTLP records

#### `--otel-buffer-capacity` `<OTEL_BUFFER_CAPACITY>`

Bounded native OTLP queue capacity

#### `--otel-max-batch-records` `<OTEL_MAX_BATCH_RECORDS>`

Maximum records per native OTLP export batch

#### `--otel-flush-interval-seconds` `<OTEL_FLUSH_INTERVAL_SECONDS>`

Maximum interval between native OTLP exports, in seconds

#### `--stream` `<STREAM>`

Stream terminal request metric records to the live OTLP sink

#### `--otel-resource-attributes` `<OTEL_RESOURCE_ATTRIBUTES>`

Additional OpenTelemetry resource attributes (key=value) attached to exported records

#### `--wandb-entity` `<WANDB_ENTITY>`

W&B entity (user or team) owning the run

#### `--wandb-project` `<WANDB_PROJECT>`

W&B project

#### `--wandb-run-name` `<WANDB_RUN_NAME>`

W&B run name

#### `--wandb-tag` `<WANDB_TAG>`

W&B run tag (repeatable)

#### `--wandb-sync-url` `<WANDB_SYNC_URL>`

AIPerf datastore receiver URL for W&B run sync

#### `--wandb-online`

Upload W&B runs online (requires a nonempty --wandb-project; cannot be combined with --wandb-sync-url)

#### `--mlflow-tracking-uri` `<MLFLOW_TRACKING_URI>`

MLflow tracking URI

#### `--mlflow-experiment` `<MLFLOW_EXPERIMENT>`

MLflow experiment name

#### `--mlflow-run-name` `<MLFLOW_RUN_NAME>`

MLflow run name

#### `--mlflow-parent-run-id` `<MLFLOW_PARENT_RUN_ID>`

MLflow parent run id for nested runs

#### `--mlflow-artifact-glob` `<MLFLOW_ARTIFACT_GLOB>`

Glob(s) of local files to upload to the MLflow run as artifacts

#### `--mlflow-tag` `<MLFLOW_TAG>`

MLflow run tag (key=value); repeatable

#### `--no-gpu-telemetry`

Disable GPU telemetry collection entirely

#### `--gpu-telemetry` `[<GPU_TELEMETRY>]`

Collect GPU telemetry; values are DCGM endpoint URLs, a local collector (`pynvml`, `amdsmi`), `dashboard`, or a `.csv` metrics file. With no value, enable collection from the default DCGM endpoints, or from the sources a --config file sets

#### `--stats-interval` `<STATS_INTERVAL>`

Real-time statistics interval in seconds; 0 disables the per-tick log block

### Sweeps and Search

#### `--num-profile-runs` `<NUM_PROFILE_RUNS>`

Number of times to repeat the profile (trials per sweep coordinate)

#### `--profile-run-cooldown-seconds` `<PROFILE_RUN_COOLDOWN_SECONDS>`

Cooldown in seconds between repeated profile trials

#### `--confidence-level` `<CONFIDENCE_LEVEL>`

Confidence level for convergence confidence intervals

#### `--profile-run-disable-warmup-after-first`

Disable warmup runs after the first trial so later trials measure steady state

#### `--no-profile-run-disable-warmup-after-first`

Disable `--profile-run-disable-warmup-after-first`

#### `--set-consistent-seed`

Use one consistent seed across trials (a multi-run group without an authored seed is pinned to 42)

#### `--no-set-consistent-seed`

Disable `--set-consistent-seed`

#### `--vary-seed-per-trial`

Vary the seed per trial to capture input- and runtime-noise variance

#### `--no-vary-seed-per-trial`

Disable `--vary-seed-per-trial`

#### `--convergence-metric` `<CONVERGENCE_METRIC>`

Metric that drives adaptive early-stop convergence

#### `--convergence-threshold` `<CONVERGENCE_THRESHOLD>`

Relative convergence threshold for adaptive early-stop

#### `--convergence-stat` `<CONVERGENCE_STAT>`

Summary statistic the convergence criterion evaluates (avg, min, max, sum, p1, p5, p10, p25, p50, p75, p90, p95, p99, std)

#### `--convergence-mode` `<CONVERGENCE_MODE>`

Convergence criterion for adaptive early-stop: ci_width, cv, or distribution

#### `--sweep-type` `<SWEEP_TYPE>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together. 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). Ignored when only one magic-list flag is set. With --config, rejected when the config file declares its own sweep or no magic-list flag is passed

#### `--parameter-sweep-cooldown-seconds` `<PARAMETER_SWEEP_COOLDOWN_SECONDS>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20)

#### `--parameter-sweep-mode` `<PARAMETER_SWEEP_MODE>`

Execution order for sweep and multi-trial composition: repeated (trials outer, default) or independent

#### `--parameter-sweep-same-seed`

Reuse the same random seed for every sweep variation

#### `--no-parameter-sweep-same-seed`

Disable `--parameter-sweep-same-seed`

#### `--search-space` `<PATH:LO,HI[:KIND]>`

Search dimension as PATH:LO,HI[:KIND]; repeatable

#### `--search-metric` `<SEARCH_METRIC>`

Metric the adaptive search optimizes

#### `--search-stat` `<SEARCH_STAT>`

Statistic of the search metric to optimize (for example avg, p99)

#### `--search-direction` `<SEARCH_DIRECTION>`

Optimization direction: minimize or maximize

#### `--search-max-iterations` `<SEARCH_MAX_ITERATIONS>`

Maximum number of adaptive-search trials

#### `--search-initial-points` `<SEARCH_INITIAL_POINTS>`

Number of initial random trials before model-based search

#### `--search-random-seed` `<SEARCH_RANDOM_SEED>`

Random seed for the adaptive search planner

#### `--search-planner` `<SEARCH_PLANNER>`

Adaptive search planner implementation

#### `--optuna-sampler` `<OPTUNA_SAMPLER>`

Optuna sampler for the search planner

#### `--optuna-acquisition` `<OPTUNA_ACQUISITION>`

Optuna acquisition function

#### `--optuna-terminator` `<OPTUNA_TERMINATOR>`

Optuna terminator policy

#### `--search-percentile-pooling` `<SEARCH_PERCENTILE_POOLING>`

Pooling policy for percentile stats across repeated trials

#### `--bo-constraint-mode` `<BO_CONSTRAINT_MODE>`

Constraint handling mode for Bayesian optimization

#### `--search-sla` `<METRIC:STAT:OP:THRESHOLD>`

SLA constraint as METRIC:STAT:OP:THRESHOLD; repeatable

#### `--search-sla-tier` `<[LABEL:]FILTER[,FILTER...]>`

Named SLA tier as [LABEL:]FILTER[,FILTER...]; repeatable

#### `--search-recipe` `<SEARCH_RECIPE>`

Compose typed static coordinates from a named search recipe

#### `--ttft-sla-ms` `<TTFT_SLA_MS>`

Time-to-first-token SLA threshold in milliseconds

#### `--itl-sla-ms` `<ITL_SLA_MS>`

Inter-token latency SLA threshold in milliseconds

#### `--tpot-sla-ms` `<TPOT_SLA_MS>`

Time-per-output-token SLA threshold in milliseconds

#### `--e2e-sla-ms` `<E2E_SLA_MS>`

End-to-end request latency SLA threshold in milliseconds

#### `--error-rate-sla` `<ERROR_RATE_SLA>`

Maximum allowed request error rate (0-1)

#### `--slo-attainment-fraction` `<SLO_ATTAINMENT_FRACTION>`

Required fraction of requests meeting the SLO thresholds

#### `--search-style` `<SEARCH_STYLE>`

Search execution style [default: smooth_isotonic]

#### `--degradation-threshold` `<DEGRADATION_THRESHOLD>`

Stop the adaptive search when the objective degrades beyond this fraction [default: 0.20]

#### `--degradation-metric-tag` `<DEGRADATION_METRIC_TAG>`

Metric tag watched for degradation early-stopping

#### `--degradation-stat` `<DEGRADATION_STAT>`

Statistic of the degradation metric to watch

#### `--isl-osl-pairs` `<ISL_OSL_PAIRS>`

Comma-separated ISL:OSL pairs to sweep over

#### `--isl-min` `<ISL_MIN>`

Lower bound of the input-length sweep range

#### `--isl-max` `<ISL_MAX>`

Upper bound of the input-length sweep range

#### `--isl-steps` `<ISL_STEPS>`

Number of steps in the input-length sweep range

#### `--concurrency-min` `<CONCURRENCY_MIN>`

Lower bound of the concurrency sweep range

#### `--concurrency-max` `<CONCURRENCY_MAX>`

Upper bound of the concurrency sweep range

#### `--concurrency-steps` `<CONCURRENCY_STEPS>`

Number of steps in the concurrency sweep range

#### `--osl-min` `<OSL_MIN>`

Lower bound of the output-length sweep range

#### `--osl-max` `<OSL_MAX>`

Upper bound of the output-length sweep range

#### `--osl-steps` `<OSL_STEPS>`

Number of steps in the output-length sweep range

#### `--variant` `<[NAME:]KEY=VALUE,...>`

Sweep variation as [NAME:]KEY=VALUE,...; repeatable

#### `--sweep-variant` `<[NAME:]KEY=VALUE,...>`

Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable

#### `--no-sweep-table`

Suppress the per-cell streaming sweep table during multi-variation sweeps. Auto-suppressed when stdout is non-interactive or for single-cell sweeps; under the dashboard UI the table is held and printed once the dashboard closes

### Advanced

#### `--accuracy-benchmark` `<ACCURACY_BENCHMARK>`

Accuracy benchmark to run (for example `mmlu`)

#### `--accuracy-grader` `<ACCURACY_GRADER>`

Grader id for the accuracy benchmark

#### `--accuracy-grader-engine` `<ACCURACY_GRADER_ENGINE>`

Accuracy grading engine: python (comparable with Python AIPerf) or native (not comparable with Python AIPerf); omitted selects per grader, native where the Rust grader is proven equivalent to Python AIPerf's or the python engine cannot serve it (code_execution, extension graders), otherwise python

#### `--accuracy-n-shots` `<ACCURACY_N_SHOTS>`

Few-shot examples prepended to each problem

#### `--accuracy-system-prompt` `<ACCURACY_SYSTEM_PROMPT>`

System prompt prepended to every accuracy request

#### `--accuracy-verbose`

Log every accuracy grading decision; the grader's reason and extracted answer stay in the per-record artifacts

#### `--accuracy-tasks` `<ACCURACY_TASKS>`

Accuracy task ids to run (comma-separated or repeated)

#### `--accuracy-enable-cot`

Enable chain-of-thought reasoning for the accuracy grader

#### `--accuracy-no-enable-cot`

Disable `--accuracy-enable-cot`

#### `--unsafe-override`

Bypass the scenario safety locks (single all-or-nothing override)

#### `--network-latency-automatic` `[<NETWORK_LATENCY_AUTOMATIC>]`

Measure the endpoint round-trip time for network-adjusted latency metrics; bare or true clears a fixed mean, false disables calibration and preserves fixed settings

#### `--network-latency-mean` `<NETWORK_LATENCY_MEAN>`

Fixed mean round-trip network latency in milliseconds used for network-adjusted latency metrics

#### `--network-latency-ping-interval` `<NETWORK_LATENCY_PING_INTERVAL>`

Seconds between RTT calibration probes; requires --network-latency-automatic

#### `--agentx-fast`

Use InferenceX's diagnostic AgentX policy: one cache-pressure warmup request per active lane and a 1,200-second profiling window

#### `--workers-max` `<WORKERS_MAX>`

Maximum number of worker threads sending requests. Unset defaults to max(1, min(int(cpu_count * 0.75) - 1, 32)), where cpu_count is the CPUs the process may use after its affinity mask and cgroup CPU quota (factor and cap overridable via AIPERF_WORKER_CPU_UTILIZATION_FACTOR and AIPERF_WORKER_MAX_WORKERS_CAP); the authored or default count is then capped at the maximum profiling-phase concurrency and floored at --workers-min (or 1)

*Aliases: `--max-workers`*

#### `--worker-groups` `<WORKER_GROUPS>`

Distributed (multi-process) worker group count; 1 is the single-process path

#### `--dispatch` `<DISPATCH>`

Admission strategy for multi-worker scheduled execution: independent or centralized (default: centralized, one issuer routing each credit to a worker, in single-process and distributed runs)

#### `--show-env`

Print the resolved value and precedence source (cli/env/yaml/default) of every Config-v2 environment overlay field after static admission, then exit without running the benchmark

#### `--record-processors` `<RECORD_PROCESSORS>`

Accepted and ignored: record-processor thread count is selected by the native runtime, so this value has no effect

*Aliases: `--record-processor-service-count`*

#### `--verbose`

Increase log verbosity to DEBUG

*Short: `-v`*

#### `--extra-verbose`

Increase log verbosity to TRACE

#### `--vv`

Increase log verbosity to TRACE (alias of --extra-verbose)

#### `--log-level` `<LOG_LEVEL>`

Set the logging verbosity level: trace, debug, info, notice, warning, success, error, or critical (case-insensitive)

#### `--random-seed` `<RANDOM_SEED>`

Seed the run's authored random decisions for reproducible replay (dataset, timing, and sweep streams); the native RNG backend's draws differ from Python AIPerf's — docs/rust/reproducibility.md scopes the AIPERF_RNG_BACKEND=python compatibility surface

### Service

#### `--api-port` `<API_PORT>`

Read-only live-observation HTTP/WebSocket port for the local web surface (1-65535); unset disables the web surface

#### `--api-host` `<API_HOST>`

Read-only live-observation bind host for the local web surface; requires an effective --api-port (or AIPERF_API_SERVER_PORT); unset binds loopback

## `aiperf kube profile` and `aiperf kube generate` Options

Both mount the `aiperf profile` option surface except `--workers-max` (Kubernetes sizes
workers with `--total-workers`) and the analytical `--dry-run` (use
`--manifest-dry-run` to preview here). The analytical `--dry-run-ttft-ms`, `--dry-run-itl-ms`,
and `--dry-run-clock` values are also refused; manifest preview does not simulate
inference. Both add the Kubernetes options below.

### Kubernetes

#### `--name` `<NAME>`

Human-readable name for the benchmark job (DNS label, max 40 chars)

#### `--image` `<IMAGE>`

AIPerf container image to use for Kubernetes deployment

*Short: `-i`*

#### `--image-pull-policy` `<IMAGE_PULL_POLICY>`

Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images

#### `--total-workers` `<TOTAL_WORKERS>`

Total number of workers, distributed across pods at the fixed 10-workers-per-pod packing factor; stamped onto the benchmark as runtime.workers

#### `--ttl-seconds` `<TTL_SECONDS>`

Seconds to keep pods after completion

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace

*Short: `-n`*

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file for this invocation

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use for this invocation

#### `--operator` `[<OPERATOR>]`

Output or submit an AIPerfJob CR for the operator without probing the cluster for the CRD

#### `--no-operator` `[<NO_OPERATOR>]`

Render direct-mode manifests (JobSet, ConfigMap, RBAC) instead of an operator CR

#### `--manifest-dry-run` `[<MANIFEST_DRY_RUN>]`

Print the rendered manifests instead of submitting them

#### `--detach` `[<DETACH>]`

Return after submission (default when stdout is not a terminal)

#### `--no-detach`

Follow benchmark completion and collect results

#### `--operator-namespace` `<OPERATOR_NAMESPACE>`

Operator results Service namespace for foreground collection

### Kubernetes Node Placement

#### `--node-selector` `<NODE_SELECTOR>`

Node selector labels (JSON object or repeated key=value)

#### `--tolerations` `<TOLERATIONS>`

Pod tolerations as JSON object/array or repeated JSON values

### Kubernetes Scheduling

#### `--queue-name` `<QUEUE_NAME>`

Kueue LocalQueue name for gang-scheduling

#### `--priority-class` `<PRIORITY_CLASS>`

Kueue WorkloadPriorityClass name for scheduling priority

### Kubernetes Metadata

#### `--annotations` `<ANNOTATIONS>`

Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE)

#### `--labels` `<LABELS>`

Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE)

### Kubernetes Secrets

#### `--image-pull-secrets` `<IMAGE_PULL_SECRETS>`

Image pull secret names

#### `--env-vars` `<ENV_VARS>`

Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value)

#### `--env-from-secrets` `<ENV_FROM_SECRETS>`

Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key)

#### `--secret-mounts` `<SECRET_MOUNTS>`

Secret volume mounts as JSON object/array or repeated JSON values

#### `--service-account` `<SERVICE_ACCOUNT>`

Service account name for pods

## `aiperf kube init` Options

#### `--template` `<TEMPLATE>`

Bundled template name (default: minimal; see --list)

*Short: `-t`*

#### `--job-name` `<JOB_NAME>`

AIPerfJob name (DNS label, default my-benchmark)

#### `--model` `<MODEL>`

Model name for the starter configuration

#### `--url` `<URL>`

Endpoint URL for the starter configuration

#### `--list`

List all templates grouped by category

*Short: `-l`*

#### `--search` `<SEARCH>`

Search template names, descriptions, tags and features

*Short: `-s`*

#### `--category` `<CATEGORY>`

Filter templates by category substring

*Short: `-c`*

#### `--verbose`

Show tags, features and difficulty

*Short: `-v`*

#### `--output` `<OUTPUT>`

Output file path (default: stdout)

*Short: `-o`*

## `aiperf kube validate` Options

#### `paths` `<FILE>`

AIPerfJob or AIPerfSweep YAML files to validate

#### `--files` `<FILE>`

AIPerfJob YAML files to validate

#### `--strict`

Fail on warnings as well as errors

*Short: `-s`*

#### `--no-strict`

Disable `--strict`

#### `--output` `<OUTPUT>`

Output format: text or json

*Short: `-o`*

## `aiperf kube show` Options

#### `--path` `<AIPerfJob.yaml>`

AIPerfJob YAML file to decode and print (credential headers are redacted; benign headers stay visible)

*Short: `-f`*

## `aiperf kube sweep` Options

#### `--manifest-dry-run`

Print the AIPerfSweep manifest instead of submitting it

#### `--config` `<FILE>`

Config-v2 sweep file

*Short: `-f`*

#### `--name` `<NAME>`

AIPerfSweep name (DNS label, max 40 chars)

#### `--image` `<IMAGE>`

AIPerf container image

*Short: `-i`*

#### `--model` `<MODEL>`

Model name override

*Short: `-m`*

#### `--url` `<URL>`

Endpoint URL override

*Short: `-u`*

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace

*Short: `-n`*

#### `--trials` `<TRIALS>`

Runs per sweep cell (overrides YAML)

#### `--cooldown` `<COOLDOWN>`

Cooldown seconds between trials (overrides YAML)

#### `--min-runs` `<MIN_RUNS>`

Minimum runs before convergence (default 3)

#### `--max-runs` `<MAX_RUNS>`

Hard cap on runs with convergence

#### `--detach`

Exit after submitting (currently always enabled)

*Short: `-d`*

#### `--convergence-metric` `<CONVERGENCE_METRIC>`

Metric used to check convergence

#### `--convergence-threshold` `<CONVERGENCE_THRESHOLD>`

Relative convergence threshold (defaults to the selected mode)

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--image-pull-policy` `<IMAGE_PULL_POLICY>`

Image pull policy (Always, IfNotPresent, Never). Use 'Never' for minikube (or local clusters) with locally loaded images

#### `--ttl-seconds` `<TTL_SECONDS>`

Seconds to keep pods after completion

#### `--node-selector` `<NODE_SELECTOR>`

Node selector labels (JSON object or repeated key=value)

#### `--tolerations` `<TOLERATIONS>`

Pod tolerations as JSON object/array or repeated JSON values

#### `--queue-name` `<QUEUE_NAME>`

Kueue LocalQueue name for gang-scheduling

#### `--priority-class` `<PRIORITY_CLASS>`

Kueue WorkloadPriorityClass name for scheduling priority

#### `--annotations` `<ANNOTATIONS>`

Additional pod annotations (KEY=VALUE, JSON object, or --annotations.KEY VALUE)

#### `--labels` `<LABELS>`

Additional pod labels (KEY=VALUE, JSON object, or --labels.KEY VALUE)

#### `--image-pull-secrets` `<IMAGE_PULL_SECRETS>`

Image pull secret names

#### `--env-vars` `<ENV_VARS>`

Extra environment variables (NAME=value, JSON object, or --env-vars.NAME value)

#### `--env-from-secrets` `<ENV_FROM_SECRETS>`

Environment variables from secrets (ENV_NAME=secret_name/key, JSON object, or --env-from-secrets.ENV_NAME secret_name/key)

#### `--secret-mounts` `<SECRET_MOUNTS>`

Secret volume mounts as JSON object/array or repeated JSON values

#### `--service-account` `<SERVICE_ACCOUNT>`

Service account name for pods

#### `--sweep-type` `<SWEEP_TYPE>`

Topology used when multiple CLI magic-list flags (--concurrency, --request-rate, --isl, --osl, ...) are passed together in `aiperf profile`: 'grid' (default) takes the Cartesian product of all lists; 'zip' pairs them element-wise (all lists must have equal length, like the YAML `sweep: {type: zip}` block). `aiperf kube sweep` does not support magic-list topology selection and rejects this defining override; declare the sweep and its topology in the config file's `sweep:` block instead

#### `--parameter-sweep-mode` `<PARAMETER_SWEEP_MODE>`

Execution order for sweep and multi-trial composition: repeated (trials outer, default) or independent

#### `--parameter-sweep-same-seed`

Reuse the same random seed for every sweep variation

#### `--no-parameter-sweep-same-seed`

Disable `--parameter-sweep-same-seed`

#### `--parameter-sweep-cooldown-seconds` `<PARAMETER_SWEEP_COOLDOWN_SECONDS>`

Cooldown seconds between sweep variations (e.g. between --concurrency 10 and --concurrency 20)

#### `--convergence-stat` `<CONVERGENCE_STAT>`

Summary statistic the convergence criterion evaluates (avg, p50, p90, p95, p99, min, max)

#### `--convergence-mode` `<CONVERGENCE_MODE>`

Convergence criterion for adaptive early-stop: ci_width, cv, or distribution

#### `--search-recipe` `<SEARCH_RECIPE>`

Compose typed static coordinates from a named search recipe

#### `--search-space` `<PATH:LO,HI[:KIND]>`

Search dimension as PATH:LO,HI[:KIND]; repeatable

#### `--variant` `<[NAME:]KEY=VALUE,...>`

Sweep variation as [NAME:]KEY=VALUE,...; repeatable

#### `--sweep-variant` `<[NAME:]KEY=VALUE,...>`

Additional sweep variation as [NAME:]KEY=VALUE,...; repeatable

## `aiperf kube list` Options

#### `job` `<JOB_ID>`

Benchmark job ID

#### `--job-id` `<JOB_ID>`

Show only this benchmark job

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace to list

*Short: `-n`*

#### `--all-namespaces`

List every namespace (default)

*Short: `-A`*

#### `--no-all-namespaces`

Disable `--all-namespaces`

#### `--running`

Show only running workloads

#### `--no-running`

Disable `--running`

#### `--completed`

Show only completed workloads

#### `--no-completed`

Disable `--completed`

#### `--failed`

Show only failed workloads

#### `--no-failed`

Disable `--failed`

#### `--wide`

Show additional columns

*Short: `-w`*

#### `--no-wide`

Disable `--wide`

#### `--watch`

Stream changes after listing the existing inventory

#### `--no-watch`

Disable `--watch`

#### `--interval` `<INTERVAL>`

Watch polling interval in seconds (default 5)

#### `--json`

Emit JSON

#### `--output` `<OUTPUT>`

Output format (json)

*Short: `-o`*

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

## `aiperf kube cancel` Options

#### `job` `<JOB_ID>`

Benchmark job ID or sweep name

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

*Aliases: `--name`*

#### `--kind` `<KIND>`

Resource kind: job or sweep

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--variation` `<VARIATION>`

Sweep child variation index (0..199)

*Short: `-v`*

#### `--trial` `<TRIAL>`

Sweep child trial index (0..9); requires --variation

*Short: `-t`*

## `aiperf kube delete` Options

#### `job` `<JOB_ID>`

Benchmark job ID (alternative to --job-id)

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--kind` `<KIND>`

Resource kind: job, sweep or direct

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--force` `[<FORCE>]`

Delete without the confirmation prompt

*Short: `-f`*

#### `--no-force` `[<NO_FORCE>]`

Ask for confirmation before deleting

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

## `aiperf kube cleanup` Options

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace to clean up

*Short: `-n`*

#### `--manifest-dry-run`

Print the cleanup plan without acting

#### `--all`

Clean up every workload, not only terminal ones

*Short: `-a`*

#### `--no-all`

Disable `--all`

#### `--force`

Skip the confirmation prompt

*Short: `-f`*

#### `--no-force`

Disable `--force`

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

## `aiperf kube shutdown` Options

#### `job` `<JOB_ID>`

Benchmark job ID

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--ignore-not-found`

Succeed when the job has no controller pod

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--local-port` `<LOCAL_PORT>`

Local forwarding port; only 0 (automatic) is accepted: native shutdown sends the request over the Kubernetes API and binds no local socket

## `aiperf kube logs` Options

#### `job` `<JOB_ID>`

Benchmark job ID (alternative to --job-id)

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--pod` `<POD>`

Pod to read logs from

#### `--container` `<CONTAINER>`

Container to read logs from

#### `--follow`

Stream logs as they are written; cannot be combined with --output

*Short: `-f`*

#### `--no-follow`

Disable `--follow`

#### `--tail` `<TAIL>`

Number of trailing lines to show

#### `--previous`

Show logs of the previous container instance

#### `--no-previous`

Disable `--previous`

#### `--timestamps`

Prefix each line with its timestamp

#### `--no-timestamps`

Disable `--timestamps`

#### `--prefix`

Prefix each line with its pod and container

#### `--no-prefix`

Disable `--prefix`

#### `--output` `<OUTPUT>`

Directory to write per-pod log files into; cannot be combined with --follow

*Short: `-o`*

#### `--variation` `<VARIATION>`

Sweep child variation to read logs from

*Short: `-v`*

#### `--trial` `<TRIAL>`

Sweep child trial to read logs from; requires --variation

*Short: `-t`*

#### `--ignore-not-found`

Succeed when the job or sweep child does not exist

#### `--no-ignore-not-found`

Disable `--ignore-not-found`

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

## `aiperf kube attach` Options

#### `job` `<JOB_ID>`

Benchmark job ID

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--ignore-not-found`

Succeed when the job has no controller pod

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--port` `<PORT>`

Local forwarding port; only 0 (automatic) is accepted: native attach streams the controller over the Kubernetes API and binds no local socket

*Short: `-p`*

#### `--variation` `<VARIATION>`

Sweep child variation index (0..199)

*Short: `-v`*

#### `--trial` `<TRIAL>`

Sweep child trial index (0..9); requires --variation

*Short: `-t`*

## `aiperf kube results` Options

#### `job` `<JOB_ID>`

Benchmark job ID or sweep name

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--operator-namespace` `<OPERATOR_NAMESPACE>`

Namespace of the AIPerf operator

#### `--run` `<RUN>`

Result run epoch to download (defaults to the latest)

#### `--output` `<OUTPUT>`

Directory to download results into

*Short: `-o`*

#### `--summary-only`

Download only the summary exports

#### `--all`

Download every result artifact (default)

*Short: `-a`*

#### `--from-pods`

Copy results directly from the job's pods instead of the results API

#### `--no-from-pods`

Disable `--from-pods`

#### `--shutdown`

Shut the controller down after a pod-backed download

#### `--no-shutdown`

Disable `--shutdown`

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--variation` `<VARIATION>`

Sweep child variation index (0..199)

*Short: `-v`*

#### `--trial` `<TRIAL>`

Sweep child trial index (0..9); requires --variation

*Short: `-t`*

#### `--port` `<PORT>`

Local forwarding port; only 0 (automatic) is accepted: native results retrieval reads the operator results Service over the Kubernetes API and binds no local socket

## `aiperf kube results list-runs` Options

#### `job` `<JOB_ID>`

Benchmark job ID or sweep name

#### `--job-id` `<JOB_ID>`

Benchmark job ID (defaults to the last Kubernetes benchmark)

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace of the job

*Short: `-n`*

#### `--operator-namespace` `<OPERATOR_NAMESPACE>`

Namespace of the AIPerf operator

#### `--output` `<OUTPUT>`

Output format: text or json

*Short: `-o`*

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--preview`

Show which runs current retention settings would reap (read-only)

#### `--variation` `<VARIATION>`

Sweep child variation index (0..199)

*Short: `-v`*

#### `--trial` `<TRIAL>`

Sweep child trial index (0..9); requires --variation

*Short: `-t`*

## `aiperf kube preflight` Options

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace to check

*Short: `-n`*

#### `--output` `<OUTPUT>`

Output format: text or json

*Short: `-o`*

#### `--config` `<CONFIG>`

Planned Config-v2 or AIPerfJob input (no resources are created)

*Short: `-f`*

#### `--image` `<IMAGE>`

Image to verify (no config required)

*Short: `-i`*

#### `--mode` `<MODE>`

Submission mode to check: operator or direct (default: operator)

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--image-pull-secrets` `<IMAGE_PULL_SECRETS>`

Registry pull Secret to verify (repeatable)

*Aliases: `--image-pull-secret`*

#### `--secrets` `<SECRETS>`

Referenced Secret to verify (repeatable)

*Aliases: `--secret`*

#### `--endpoint-url` `<ENDPOINT_URL>`

Endpoint URL to test

*Short: `-e`*

#### `--workers` `<WORKERS>`

Planned worker count (default 1)

*Short: `-w`*

#### `--node-selector` `<NODE_SELECTOR>`

JSON labels or repeated key=value entries

#### `--tolerations` `<TOLERATIONS>`

JSON toleration objects or arrays

## `aiperf kube debug` Options

#### `--namespace` `<NAMESPACE>`

Kubernetes namespace to inspect

*Short: `-n`*

#### `--all-namespaces`

Inspect every namespace

*Short: `-A`*

#### `--job-id` `<JOB_ID>`

Restrict to one benchmark job

*Short: `-j`*

#### `--output` `<OUTPUT>`

Output format (json)

*Short: `-o`*

#### `--verbose`

Include status and conditions

*Short: `-v`*

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

#### `--variation` `<VARIATION>`

Sweep child variation index (0..199); requires --job-id

#### `--trial` `<TRIAL>`

Sweep child trial index (0..9); requires --variation

*Short: `-t`*

## `aiperf kube dashboard` Options

#### `--operator-namespace` `<OPERATOR_NAMESPACE>`

Namespace of the AIPerf operator

#### `--port` `<PORT>`

Local port for the dashboard port-forward

#### `--no-browser`

Print the URL instead of opening a browser

#### `--kubeconfig` `<KUBECONFIG>`

Path to the kubeconfig file

#### `--kube-context` `<KUBE_CONTEXT>`

Kubeconfig context to use

## `aiperf config init` Options

#### `--template` `<NAME>`

Template to instantiate

*Short: `-t`*

#### `--list`

List available templates

*Short: `-l`*

#### `--search` `<QUERY>`

Search templates by text

*Short: `-s`*

#### `--category` `<NAME>`

Restrict --list to one category

*Short: `-c`*

#### `--verbose`

Show template metadata when listing

*Short: `-v`*

#### `--model` `<MODEL>`

Model name substituted into the generated file

*Short: `-m`*

#### `--url` `<URL>`

Endpoint URL substituted into the generated file

*Short: `-u`*

#### `--output` `<PATH>`

Write the generated file here (default: stdout)

*Short: `-o`*

## `aiperf config validate` Options

#### `config_file` `<CONFIG_FILE>`

Config-v2 YAML or JSON file

#### `--show-env`

Print the resolved value and precedence source of every environment overlay field

## `aiperf config expand` Options

#### `config_file` `<CONFIG_FILE>`

Config-v2 YAML or JSON file

#### `--full`

Include each variation's full resolved benchmark config

*Short: `-F`*

#### `--index` `<N>`

Preview only variation N (implies --full)

*Short: `-i`*

#### `--format` `<FORMAT>`

Output format: text, yaml, or json [default: text]

*Short: `-f`*

#### `--show-env`

Print the resolved environment overlay values first

## `aiperf chat` Options

#### `--model` `<MODEL>`

Model name to request (required)

*Short: `-m`*

#### `--url` `<URL>`

Endpoint base URL [default: http://localhost:8000]

*Short: `-u`*

#### `--quick` `<MESSAGE>`

Send one message and exit (default: interactive)

*Short: `-q`*

#### `--system-prompt` `<PROMPT>`

System prompt prepended to the conversation

#### `--history`

Keep conversation history across turns (default)

#### `--no-history`

Send every turn without conversation history

#### `--api-key` `<KEY>`

Bearer token (default: OPENAI_API_KEY, if set)

#### `--tokenizer` `<TOKENIZER>`

Tokenizer for token counting (default: the model name)

## `aiperf synthesize` Options

#### `dataset` `<DATASET>`

Dataset to synthesize (agentic-code)

#### `--num-sessions` `<N>`

Number of sessions to synthesize [default: 1000]

#### `--output` `<PATH>`

Output directory [default: .]

#### `--config` `<PATH>`

Session distribution config or manifest JSON file (default: built-in)

#### `--seed` `<SEED>`

Random seed [default: 42]

#### `--max-isl` `<N>`

Maximum input sequence length

#### `--max-osl` `<N>`

Maximum output sequence length

#### `--no-report`

Skip the quality, cache-structure, and comparison report files

#### `--no-render-html`

Skip the HTML renderings (report.html, cache_explorer.html, simulation.html)

## `aiperf speed-bench-report` Options

#### `paths` `<PATHS>`

Run directories (or parent directories) to scan; also bindable by name: --paths PATH (one value per occurrence, repeatable, = form accepted, a JSON list of strings contributes every element) or --empty-paths (explicit empty list, =true/=false accepted); named and positional forms do not mix

#### `--output` `<PATH>`

CSV output path [default: speed_bench_report.csv]

#### `--format` `<FORMAT>`

Output format: csv, table, or both [default: both]

#### `--metric` `<METRIC>`

Metric to report: accept_length, accept_rate, or throughput [default: accept_length]

#### `--source` `<SOURCE>`

Acceptance evidence source: auto, records, summary, or server [default: auto]

## `aiperf analyze-trace` Options

#### `positionals` `<INPUT_FILE [BLOCK_SIZE] [OUTPUT_FILE]>`

INPUT_FILE, then optional BLOCK_SIZE and OUTPUT_FILE; positionals bind in order, skipping keyword-specified slots

#### `--input-file` `<INPUT_FILE>`

Recorded trace file to analyze (long form of the first positional)

#### `--block-size` `<N>`

Token count per trace hash block; scales prefix-reuse statistics from blocks to tokens [default: 512]

#### `--output-file` `<OUTPUT_FILE>`

Also write the analysis report as JSON to this path (long form of the third positional)

## `aiperf compare` Options

#### `files` `<SUMMARY>`

AIPerf summary export files (profile_export_aiperf.json) or run artifact directories containing one

#### `--stat` `<STAT>`

Summary stat key to diff (for example avg, min, max, p90, p99) [default: avg]

## `aiperf validate` Options

#### `target` `<TARGET>`

Validation target (mooncake-trace)

#### `path` `<PATH>`

Trace file to validate (same as --input)

#### `--input` `<PATH>`

Trace file to validate

## `aiperf metrics list` Options

#### `--markdown`

Emit a docs-ready Markdown table

## `aiperf metrics describe` Options

#### `id` `<ID>`

Metric id to describe: a namespaced id (for example aiperf.time_to_first_token or analyzer.isl), a bare aiperf id (request_latency), or a row name the dataset-analysis CSV emits (isl, turn0_isl, conv[a]_osl), with or without the analyzer. prefix

## `aiperf plugins list` Options

#### `category` `<CATEGORY>`

Restrict the listing to one plugin category (singular or plural, case- and dash/underscore-insensitive)

#### `--markdown`

Emit a docs-ready Markdown table

## `aiperf kube eval` Options

## `aiperf kube eval submit` Options

#### `--kubeconfig` `<KUBECONFIG>`

Explicit kubeconfig file (otherwise the standard kubeconfig is read)

#### `--kube-context` `<CONTEXT>`

Exact kubeconfig context; never the ambient current-context

#### `--namespace` `<NAMESPACE>`

Explicit submission namespace; never a kubeconfig default

*Short: `-n`*

#### `--file` `<FILE>`

Complete strict AIPerfEval JSON or YAML document with immutable input and slot references

*Short: `-f`*

#### `--dry-run`

Validate and print the create-only request without contacting Kubernetes

## `aiperf kube eval status` Options

#### `--kubeconfig` `<KUBECONFIG>`

Explicit kubeconfig file (otherwise the standard kubeconfig is read)

#### `--kube-context` `<CONTEXT>`

Exact kubeconfig context; never the ambient current-context

#### `--namespace` `<NAMESPACE>`

Explicit submission namespace; never a kubeconfig default

*Short: `-n`*

#### `name` `<NAME>`

AIPerfEval name, not a benchmark job or sweep

#### `--uid` `<UID>`

Refuse a replacement CR instead of observing its new incarnation

## `aiperf kube eval observe` Options

#### `--kubeconfig` `<KUBECONFIG>`

Explicit kubeconfig file (otherwise the standard kubeconfig is read)

#### `--kube-context` `<CONTEXT>`

Exact kubeconfig context; never the ambient current-context

#### `--namespace` `<NAMESPACE>`

Explicit submission namespace; never a kubeconfig default

*Short: `-n`*

#### `name` `<NAME>`

AIPerfEval name, not a benchmark job or sweep

#### `--uid` `<UID>`

Refuse a replacement CR instead of observing its new incarnation

#### `--timeout` `<TIMEOUT>`

Maximum observation time; expiry is not cancellation or termination evidence

*Default: `300`*

## `aiperf kube eval cancel` Options

#### `--kubeconfig` `<KUBECONFIG>`

Explicit kubeconfig file (otherwise the standard kubeconfig is read)

#### `--kube-context` `<CONTEXT>`

Exact kubeconfig context; never the ambient current-context

#### `--namespace` `<NAMESPACE>`

Explicit submission namespace; never a kubeconfig default

*Short: `-n`*

#### `name` `<NAME>`

AIPerfEval name, not a benchmark job or sweep

#### `--uid` `<UID>`

Refuse a replacement CR instead of observing its new incarnation

## `aiperf kube eval results` Options

#### `--kubeconfig` `<KUBECONFIG>`

Explicit kubeconfig file (otherwise the standard kubeconfig is read)

#### `--kube-context` `<CONTEXT>`

Exact kubeconfig context; never the ambient current-context

#### `--namespace` `<NAMESPACE>`

Explicit submission namespace; never a kubeconfig default

*Short: `-n`*

#### `name` `<NAME>`

AIPerfEval name, not a benchmark job or sweep

#### `--uid` `<UID>`

Refuse a replacement CR instead of observing its new incarnation

#### `--output` `<OUTPUT>`

New output directory; existing content is never overwritten

*Short: `-o`*

#### `--results-service` `<RESULTS_SERVICE>`

Fetch through the selected Kubernetes API's Service proxy instead of the slot origin

#### `--results-service-namespace` `<RESULTS_SERVICE_NAMESPACE>`

Explicit namespace for the results Service proxy

#### `--results-service-port` `<RESULTS_SERVICE_PORT>`

Results Service port for proxy reads

*Default: `8081`*

## `aiperf kube eval inputs` Options

## `aiperf kube eval inputs publish` Options

#### `--config` `<CONFIG>`

Exact eval authoring document; credential values are never resolved or captured

#### `--lock` `<LOCK>`

Original executable Harbor lock: full V1 release or immutable V2 acquired selection

#### `--prepared-images` `<PREPARED_IMAGES>`

Strict verified registry-backed task image metadata

#### `--repository` `<REPOSITORY>`

Registry host/repository without tag, digest, userinfo, or scheme

#### `--registry-credentials` `<REGISTRY_CREDENTIALS>`

Explicit Docker auths/imagePullSecret JSON file; no ambient credential discovery

#### `--token-origin` `<TOKEN_ORIGIN>`

Explicit credential-bearing token-service origin (repeatable)

#### `--registry-ca` `<REGISTRY_CA>`

Explicit additional PEM CA roots; TLS verification is never disabled

#### `--dry-run`

Show selected scope and immutable identities without uploading or reading credentials

## `aiperf eval run` Options

### Input mode

#### `config` `<CONFIG>`

The strict v1 or v2 run configuration. Relative `dataset.lock` and `dataset.repositories` paths resolve against this file's directory

#### `--config` `<CONFIG_OPTION>`

Alias of positional CONFIG; never merged with shortcut flags

*Short: `-c`*

### Output and lifecycle

#### `--output` `<OUTPUT>`

Exact output directory, created fresh; document default eval-run

*Short: `-o`*

#### `--jobs-dir` `<JOBS_DIR>`

Parent of jobs; default jobs (conflicts with -o)

#### `--job-name` `<JOB_NAME>`

Safe single-segment job name; an identical named job resumes

#### `--export` `<EXPORT>`

Export the public Harbor projection at completion

#### `--upload`

Upload the Harbor projection to the Harbor Hub at completion (implies the projection export; reserves, streams, and publishes per profile)

#### `--upload-org` `<UPLOAD_ORG>`

Own the uploaded job with this organization (name or display name)

#### `--upload-public`

Make the uploaded job public

#### `--upload-private`

Make the uploaded job private (the default for new rows)

### Presentation

#### `--quiet`

Show only the final summary (the same as `--ui none`)

*Short: `-q`*

#### `--ui` `<UI>`

UI mode: dashboard (a full-screen eval run dashboard on a TTY, falling back to simple otherwise), simple (progress lines), or none; default dashboard on a TTY, simple otherwise

*Aliases: `--ui-type`*

#### `--web`

Serve a read-only local web view of an eval run, logging its URL on stderr (a console log line, so the log level can filter it). Composes with --ui: the viewer never affects execution, and closing the tab never cancels the run. Multi-trial eval runs and single-trial terminal (externally driven) runs attach live; every other single-trial route refuses --web (the ordinary external and native direct routes have no live adapter, and the retained re-emission/regrade fast paths execute no run). The viewer serves until the run completes; reopen a finished run with `aiperf eval view RUN_DIR`

#### `--web-host` `<HOST>`

Host the `--web` viewer binds; loopback by default. Any other host exposes the run's evidence on that interface — the viewer has no TLS, authentication, or tenant isolation. A wildcard address (0.0.0.0) answers on every interface: the viewer then admits any literal address as its Host, never a name

*Default: `127.0.0.1`*

#### `--web-port` `<PORT>`

Port the `--web` viewer binds; 0 (the default) asks the OS for an ephemeral port. A port already in use refuses the run

*Default: `0`*

### Task environment

#### `--agent-env` `<AGENT_ENV>`

Agent task environment override as KEY=VALUE; repeatable, last definition wins

*Aliases: `--ae`*

#### `--verifier-env` `<VERIFIER_ENV>`

Verifier task environment override as KEY=VALUE; repeatable

*Aliases: `--ve`*

#### `--env-file` `<ENV_FILE>`

Private dotenv values for explicitly authored task-variable references

### Task selection

#### `--dataset` `<DATASET>`

Dataset NAME[@VERSION]; use --dataset-lock for an existing immutable lock

*Short: `-d`*

#### `--path` `<PATH>`

Local task directory, or a directory of task directories (Harbor -p); invalid subdirectories are skipped with a named warning

*Short: `-p`*

#### `--task` `<ORG/NAME[@REF]>`

One Harbor Hub task ORG/NAME[@REF] (Harbor -t); sugar for `-d ORG/NAME[@REF] -i ORG/NAME`

*Short: `-t`*

#### `--dataset-lock` `<DATASET_LOCK>`

Existing executable harbor-dataset-lock-v1 or harbor-dataset-lock-v2 lock

#### `--include-task-name` `<INCLUDE_TASK_NAME>`

Include task-name fnmatch globs, in registry order

*Short: `-i`*

#### `--exclude-task-name` `<EXCLUDE_TASK_NAME>`

Exclude globs after includes

*Short: `-x`*

#### `--n-tasks` `<N_TASKS>`

First N filtered tasks, not concurrent trials

*Short: `-l`*

#### `--sample` `<SAMPLE>`

Lock-seeded deterministic sample after filters

### Preparation and acquisition

#### `--registry-path` `<REGISTRY_PATH>`

Local Harbor registry Git checkout (requires -d)

#### `--registry-revision` `<REGISTRY_REVISION>`

Registry commit/ref, resolved to a full commit; default HEAD

#### `--registry-url` `<REGISTRY_URL>`

Registry provenance HTTPS URL; default remote.origin.url

#### `--repository` `<URL=PATH>`

Exact locked URL=local-Git-repository mapping; repeat as needed

#### `--eligibility`

Run the optional reference-solution eligibility sweep

#### `--eager-images`

Prepare every selected image up front with ledger-pinned receipts, instead of building/pulling each task's image when its trial starts (Harbor-style). `--prepare-only` and `-a external` always prepare eagerly

#### `--image-concurrency` `<IMAGE_CONCURRENCY>`

Parallel image preparation workers; default 4

#### `--min-free-bytes` `<MIN_FREE_BYTES>`

Daemon-side free-byte watermark; default 20 GiB

#### `--cache-dir` `<CACHE_DIR>`

Eval cache root; otherwise AIPERF_CACHE_DIR/eval or XDG/HOME

#### `--offline`

Forbid network fetches (never silently falls back online)

#### `--allow-full-tree`

Explicitly permit labelled full-tree acquisition if sparse fetch is unsupported

#### `--prepare-only`

Prepare sources/images only; do not probe the model or run scored trials

#### `--print-config`

Print deterministic strict YAML; no Docker or execution

### Agent and endpoint

#### `--agent` `<AGENT>`

aiperf-shell-v1, aiperf-shell-editor-v1, oracle, external, claude-code, codex or pi; -m alone selects aiperf-shell-v1, neither selects oracle

*Short: `-a`*

#### `--model-binding` `<MODEL_BINDING>`

Keyless runtime binding for the explicitly selected package external Driver

#### `--agent-version` `<AGENT_VERSION>`

Installed CLI version or channel (Harbor's version); providers only

#### `--agent-kwarg` `<KEY=VALUE>`

Native aiperf-shell agent option KEY=VALUE (Harbor --ak); repeatable, last definition wins. Supported keys: temperature, max_output_tokens, model_calls, command_timeout_seconds, context_tokens, enable_summarize, proactive_summarization_threshold, max_parallel_tool_calls

*Aliases: `--ak`*

#### `--model` `<MODEL>`

One model. Native agents and claude-code send it verbatim; codex keeps only the last `/` segment and pi strips a recognized LiteLLM provider prefix (per Harbor's parsers)

*Short: `-m`*

#### `--url` `<URL>`

Provider endpoint base URL (streaming and tool calling)

#### `--endpoint-type` `<ENDPOINT_TYPE>`

Provider dialect: chat (default), responses, or messages

#### `--endpoint-path` `<ENDPOINT_PATH>`

Override the provider request path, preserving the URL prefix

#### `--header-env` `<HEADER_ENV>`

Environment-backed provider header HEADER=ENV; repeat as needed

#### `--api-key-env` `<API_KEY_ENV>`

Host-held credential variable NAME only; no implicit key discovery

#### `--auth-type` `<AUTH_TYPE>`

Explicit Messages bearer credential mode

#### `--bearer-token-env` `<BEARER_TOKEN_ENV>`

Host-held bearer token variable NAME only (requires --auth-type bearer)

#### `--endpoint-profile` `<ENDPOINT_PROFILE>`

Run-local shareable profile label; default default, never a host/model

#### `--temperature` `<TEMPERATURE>`

Sampling override; an omitted field follows the server's default

#### `--max-output-tokens` `<MAX_OUTPUT_TOKENS>`

Output-token override; omitted follows the server's default

### Evaluation policy

#### `--model-calls` `<MODEL_CALLS>`

Explicit native model-call ceiling; default Harbor's 1,000,000

#### `--agent-wall-time-seconds` `<AGENT_WALL_TIME_SECONDS>`

Absolute agent wall override; otherwise task-authored

#### `--command-timeout-seconds` `<COMMAND_TIMEOUT_SECONDS>`

Command observation window override; default 60 seconds. Bounds a `bash` call's model-authored duration and is the window for `bash_poll` and the editor

#### `--context-tokens` `<CONTEXT_TOKENS>`

Context-window size in tokens for the agent's summarization triggers (Harbor derives it from litellm model info; the native runner takes it explicitly)

#### `--enable-summarize` `<ENABLE_SUMMARIZE>`

Harbor terminus_2 enable_summarize; the aiperf-shell presets default on (context-overflow summarization recovery)

#### `--proactive-summarization-threshold` `<PROACTIVE_SUMMARIZATION_THRESHOLD>`

Harbor terminus_2 proactive_summarization_threshold; 0 disables the proactive trigger, preset default 8000

#### `--max-parallel-tool-calls` `<MAX_PARALLEL_TOOL_CALLS>`

How many `Shared` tool calls one turn may run concurrently; the default of one is the reference harness's strictly-sequential semantics, and a higher value is a distinct comparability input

#### `--timeout-multiplier` `<TIMEOUT_MULTIPLIER>`

Scale phase budgets unless a phase-specific multiplier overrides it

#### `--agent-timeout-multiplier` `<AGENT_TIMEOUT_MULTIPLIER>`

Scale agent execution after resolving the task budget or wall override

#### `--verifier-timeout-multiplier` `<VERIFIER_TIMEOUT_MULTIPLIER>`

Scale the task's verifier budget

#### `--agent-setup-timeout-multiplier` `<AGENT_SETUP_TIMEOUT_MULTIPLIER>`

Scale installed-agent setup independently of agent execution

#### `--environment-build-timeout-multiplier` `<ENVIRONMENT_BUILD_TIMEOUT_MULTIPLIER>`

Scale the task's environment build budget

#### `--n-repetitions` `<N_REPETITIONS>`

Repetitions per task; default 1 (not infrastructure retries)

*Short: `-k`*

#### `--n-concurrent` `<N_CONCURRENT>`

Trials pool N|auto; default 4, not host-derived auto

*Short: `-n`*

#### `--verifier-concurrency` `<VERIFIER_CONCURRENCY>`

Verifier pool N|auto; default auto

#### `--docker-ops` `<DOCKER_OPS>`

Docker operation pool; default 8

#### `--max-retries` `<MAX_RETRIES>`

Extra infrastructure retries R; default 0 (one execution), as Harbor

*Short: `-r`*

#### `--seed` `<SEED>`

Deterministic eval run seed; default 0

#### `--verify` `<VERIFY>`

Verification: defaults to the task's authored Harbor shared/separate mode

#### `--verifier-egress` `<VERIFIER_EGRESS>`

Verifier network: authored (default), none, offline_prewarmed

#### `--capture-raw`

Enable client raw capture; absent follows the product default

#### `--no-capture-raw`

Explicitly disable client raw capture

#### `--env` `<ENVIRONMENT>`

Harbor environment type; only docker is implemented

*Short: `-e`*

## `aiperf eval resume` Options

#### `run_dir` `<RUN_DIR>`

The eval run directory (`plan.json` + `journal.jsonl`)

### Presentation

#### `--quiet`

Show only the final summary (the same as `--ui none`)

*Short: `-q`*

#### `--ui` `<UI>`

UI mode: dashboard (a full-screen eval run dashboard on a TTY, falling back to simple otherwise), simple (progress lines), or none; default dashboard on a TTY, simple otherwise

*Aliases: `--ui-type`*

#### `--web`

Serve a read-only local web view of an eval run, logging its URL on stderr (a console log line, so the log level can filter it). Composes with --ui: the viewer never affects execution, and closing the tab never cancels the run. Multi-trial eval runs and single-trial terminal (externally driven) runs attach live; every other single-trial route refuses --web (the ordinary external and native direct routes have no live adapter, and the retained re-emission/regrade fast paths execute no run). The viewer serves until the run completes; reopen a finished run with `aiperf eval view RUN_DIR`

#### `--web-host` `<HOST>`

Host the `--web` viewer binds; loopback by default. Any other host exposes the run's evidence on that interface — the viewer has no TLS, authentication, or tenant isolation. A wildcard address (0.0.0.0) answers on every interface: the viewer then admits any literal address as its Host, never a name

*Default: `127.0.0.1`*

#### `--web-port` `<PORT>`

Port the `--web` viewer binds; 0 (the default) asks the OS for an ephemeral port. A port already in use refuses the run

*Default: `0`*

## `aiperf eval regrade` Options

#### `run_dir` `<RUN_DIR>`

The eval run directory (`plan.json` + `journal.jsonl`)

### Presentation

#### `--quiet`

Show only the final summary (the same as `--ui none`)

*Short: `-q`*

#### `--ui` `<UI>`

UI mode: dashboard (a full-screen eval run dashboard on a TTY, falling back to simple otherwise), simple (progress lines), or none; default dashboard on a TTY, simple otherwise

*Aliases: `--ui-type`*

#### `--web`

Serve a read-only local web view of an eval run, logging its URL on stderr (a console log line, so the log level can filter it). Composes with --ui: the viewer never affects execution, and closing the tab never cancels the run. Multi-trial eval runs and single-trial terminal (externally driven) runs attach live; every other single-trial route refuses --web (the ordinary external and native direct routes have no live adapter, and the retained re-emission/regrade fast paths execute no run). The viewer serves until the run completes; reopen a finished run with `aiperf eval view RUN_DIR`

#### `--web-host` `<HOST>`

Host the `--web` viewer binds; loopback by default. Any other host exposes the run's evidence on that interface — the viewer has no TLS, authentication, or tenant isolation. A wildcard address (0.0.0.0) answers on every interface: the viewer then admits any literal address as its Host, never a name

*Default: `127.0.0.1`*

#### `--web-port` `<PORT>`

Port the `--web` viewer binds; 0 (the default) asks the OS for an ephemeral port. A port already in use refuses the run

*Default: `0`*

## `aiperf eval cleanup` Options

#### `config` `<CONFIG>`

Original run config, unchanged; relative paths resolve against its directory

#### `--output` `<OUTPUT>`

Original existing output directory; never created by cleanup

*Short: `-o`*

## `aiperf eval dataset info` Options

#### `dataset` `<DATASET>`

Harbor NAME[@VERSION] or org/name[@TAG|REVISION|sha256:DIGEST]

#### `--cache-dir` `<CACHE_DIR>`

Eval cache root; defaults to the user eval cache

#### `--offline`

Reuse only this exact selector's validated snapshot without network access

## `aiperf eval dataset download` Options

#### `dataset` `<DATASET>`

Harbor NAME[@VERSION] or org/name[@TAG|REVISION|sha256:DIGEST]

#### `--cache-dir` `<CACHE_DIR>`

Eval cache root; defaults to the user eval cache

#### `--offline`

Reuse only this exact selector's validated snapshot without network access

#### `--output` `<OUTPUT>`

Export selected task trees, dataset files and an immutable lock to a new directory

*Short: `-o`*

#### `--include-task-name` `<INCLUDE_TASK_NAME>`

Include task-name fnmatch globs, in registry order

*Short: `-i`*

#### `--exclude-task-name` `<EXCLUDE_TASK_NAME>`

Exclude globs after includes

*Short: `-x`*

#### `--n-tasks` `<N_TASKS>`

Download only the first N filtered tasks

*Short: `-l`*

#### `--sample` `<SAMPLE>`

Deterministic metadata-derived sample after filters

## `aiperf eval dataset lock` Options

#### `--harbor-dataset` `<NAME[@VERSION]>`

NAME[@VERSION]; a bare name resolves as Harbor does (head, else the greatest PEP 440 version)

#### `--registry-repository` `<REGISTRY_REPOSITORY>`

Local Git repository holding `registry.json` at the exact registry commit

#### `--registry-url` `<REGISTRY_URL>`

The registry's original Git URL, recorded as operator-supplied provenance

#### `--registry-revision` `<REGISTRY_REVISION>`

Exact full 40- or 64-hex registry commit ID, never a branch or tag

#### `--metadata-only`

Publish only the release metadata (`harbor-dataset-metadata-lock-v1`); acquire no member

#### `--repository` `<URL=PATH>`

Exact locked URL=local-Git-repository mapping; repeat for each distinct locked URL

#### `--fetch`

Authorize unmapped URL cache reads (including --offline), and network Git fetching online

#### `--cache-dir` `<CACHE_DIR>`

Eval cache root; defaults to $AIPERF_CACHE_DIR/eval, then the user XDG cache

#### `--offline`

Refuse missing or poisoned source-cache objects without contacting the network

#### `--allow-full-tree`

Explicitly permit a labelled full-tree download if the Git server cannot filter blobs

#### `--max-source-bytes` `<MAX_SOURCE_BYTES>`

Optional positive aggregate retained-source byte budget over every member

#### `--max-source-entries` `<MAX_SOURCE_ENTRIES>`

Optional positive aggregate retained-source entry budget over every member

#### `--output` `<OUTPUT>`

The new lock file

*Short: `-o`*

## `aiperf eval dataset acquire` Options

#### `--lock` `<LOCK>`

The existing lock (executable or metadata-only)

#### `--repository` `<URL=PATH>`

Exact locked URL=local-Git-repository mapping; repeat for each distinct locked URL

#### `--fetch`

Authorize unmapped URL cache reads (including --offline), and network Git fetching online

#### `--cache-dir` `<CACHE_DIR>`

Eval cache root; defaults to $AIPERF_CACHE_DIR/eval, then the user XDG cache

#### `--offline`

Refuse missing or poisoned source-cache objects without contacting the network

#### `--allow-full-tree`

Explicitly permit a labelled full-tree download if the Git server cannot filter blobs

#### `--max-source-bytes` `<MAX_SOURCE_BYTES>`

Optional positive aggregate retained-source byte budget over every member

#### `--max-source-entries` `<MAX_SOURCE_ENTRIES>`

Optional positive aggregate retained-source entry budget over every member

#### `--output` `<OUTPUT>`

Stage the private source-only trees and their receipt into this new directory

## `aiperf eval dataset inspect` Options

#### `--lock` `<LOCK>`

The existing lock (executable or metadata-only)

#### `--artifact` `<ARTIFACT>`

A staged source artifact (`acquire --output`) to revalidate against the lock

#### `--task` `<TASK>`

Preview an executable lock's selection: an exact member name; repeat for more

#### `--sample` `<SAMPLE>`

Preview a lock-seeded sample of this size, after any --task filter

## `aiperf eval images` Options

#### `config` `<CONFIG>`

An eval document selecting Docker and dataset.kind: harbor

#### `--min-free-bytes` `<MIN_FREE_BYTES>`

Actual daemon free-space watermark for preflight and per-worker admission

*Default: `21474836480`*

#### `--concurrency` `<CONCURRENCY>`

Independently owned image preparation workers (capped: each owns an OS thread, a runtime and Docker CLI processes)

*Default: `4`*

#### `--publish-repository` `<PUBLISH_REPOSITORY>`

Publish each selected task image to this registry repository and write the prepared-registry manifest, instead of the Docker image ledger. Kubernetes runs consume that manifest; it is the publication step they otherwise have no command for

#### `--registry-credentials` `<REGISTRY_CREDENTIALS>`

Explicit Docker auths document the publication authenticates with. Never a credential value: the path is read, the value stays out of argv

#### `--prepared-images` `<PREPARED_IMAGES>`

The prepared-registry manifest `--publish` writes

*Default: `prepared-images.json`*

## `aiperf eval eligibility` Options

#### `config` `<CONFIG>`

An eval document selecting Docker and dataset.kind: harbor or openlab

#### `--output` `<OUTPUT>`

The eligibility document (Protected); reused when its key matches

*Short: `-o`*

*Default: `eligibility.json`*

## `aiperf eval status` Options

#### `dir` `<DIR>`

Eval run directory, not a single-trial run directory

#### `--format` `<FORMAT>`

Status rendering; neither format exposes task, endpoint or model values

*Default: `text`*

## `aiperf eval view` Options

#### `run_dir` `<RUN_DIR>`

The run directory (a multi-trial eval run's `plan.json` + `journal.jsonl`, or a terminal run's `plan.json` + `trials/` tree)

#### `--web-host` `<HOST>`

Host the viewer binds; loopback by default. Any other host exposes the run's evidence on that interface — the viewer has no TLS, authentication, or tenant isolation. A wildcard address (0.0.0.0) answers on every interface: the viewer then admits any literal address as its Host, never a name

*Default: `127.0.0.1`*

#### `--web-port` `<PORT>`

Port the viewer binds; 0 (the default) asks the OS for an ephemeral port. A port already in use refuses the viewer

*Default: `0`*

## `aiperf eval report` Options

#### `dir` `<DIR>`

The eval run directory written by `aiperf eval run`

## `aiperf eval inspect` Options

#### `dir` `<DIR>`

An eval run directory (select a trial with --trial) or a bare trial directory holding trajectory.jsonl

#### `--trial` `<PROFILE/TASK[/ord-N]/rep-N[/trial-M]>`

Select one trial within a run directory: PROFILE/TASK[/ord-N]/rep-N[/trial-M] (the trial index defaults to trial-0)

#### `--format` `<FORMAT>`

Output format

*Default: `text`*

#### `--redact`

Render the redacted projection: payloads elided with their lengths, user-derived labels pseudonymized (Protected output)

## `aiperf eval export` Options

#### `dir` `<DIR>`

The eval run directory written by `aiperf eval run` (the atif projection exports a single-trial run)

#### `--format` `<FORMAT>`

The export format

#### `output` `<OUTPUT>`

Destination (default `<DIR>/exports/atif.json` for atif, `<DIR>/exports/harbor/` for harbor). The write is create-new and no-follow: an existing path or a symlink fails without writing, and the parent directory must already exist

*Short: `-o`*

## `aiperf eval upload` Options

#### `dir` `<DIR>`

One Harbor job directory (an `eval export --format harbor` job dir)

#### `--public`

Make the job public (updates an existing row's visibility)

#### `--private`

Make the job private (the default for new rows)

#### `--org` `<ORG>`

Own the job with this organization (name or display name)

#### `--concurrency` `<CONCURRENCY>`

Per-trial upload concurrency

*Short: `-c`*

*Default: `10`*

#### `--verify-archives`

Re-download every remotely-finalized archive and compare member-wise (costs the job's full byte-volume per re-upload)

## `aiperf eval compare` Options

#### `dir_a` `<DIR_A>`

Arm A's run directory (or the only directory, for a one-run profile-vs-profile comparison)

#### `dir_b` `<DIR_B>`

Arm B's run directory

#### `--endpoint-profile-a` `<ENDPOINT_PROFILE_A>`

Arm A's endpoint profile id (optional when the run holds exactly one)

#### `--endpoint-profile-b` `<ENDPOINT_PROFILE_B>`

Arm B's endpoint profile id

#### `--tolerance` `<TOLERANCE>`

Evaluate this one comparison against D instead of d0 (records tolerance_source: cli; d0 is still printed)

#### `--allow-diff` `<ALLOW_DIFF>`

Waive one comparability field (repeatable); without it, a comparability-key mismatch refuses the comparison and prints the differing field

#### `--format` `<FORMAT>`

The stdout form

*Default: `text`*

## `aiperf eval replay` Options

#### `source` `<SOURCE>`

The replay source: an eval run directory, or any recorded-agent source family (recording, manifest, ATIF trajectory, imported session tree)

#### `--trial` `<TRIAL>`

Restrict replay to these trial identities (`<profile>/<task>/rep-<n>/trial-<m>`); repeatable

#### `--model-runtime` `<MODEL_RUNTIME>`

The endpoint under test (`--model-runtime`)

#### `--hardware` `<HARDWARE>`

Free-form host description stored verbatim with the run (`unknown` valid), matching the comparability contract

#### `--model` `<MODEL>`

The served model id (default: the source's recorded id)

#### `--concurrency` `<CONCURRENCY>`

Trials replayed simultaneously, each in its own Docker sandbox

*Default: `1`*

#### `--warmup-passes` `<WARMUP_PASSES>`

Unmeasured timing-warmup passes each replayed trace runs before its measured clock starts. The default single pass is the measurement-boundary warmup every replay runs; larger values lengthen it. Zero is rejected: the boundary warmup cannot be disabled

*Default: `1`*

#### `--image` `<IMAGE>`

Retarget the tool sandbox image (`REF[@DIGEST]`); recorded and executed identities are both recorded. An eval run source requires a digest pin (`REF@sha256:<hex>`, or the bare `sha256:<hex>` configuration digest of a locally built task image): the restored environment refuses an unpinned retarget

#### `--output` `<OUTPUT>`

Replay output directory (default: `<SOURCE>/replays/<timestamp>`)

#### `--cache-isolation` `<CACHE_ISOLATION>`

Inference-cache isolation policy

*Default: `fresh`*

#### `--attest-co-located`

Operator attestation that the endpoint and the Docker daemon share one host; recorded as attested, never proven

#### `--allow-host-tools`

Allow recorded tool commands to execute on the host without a Docker sandbox. Recorded commands are untrusted input; without this flag (or `--image`) a tools-on replay of an imported source refuses

#### `--resume`

Resume an interrupted replay from the output directory's checkpoint: verified successful trials are skipped; a topology-facts change refuses the join rather than silently averaging segments

## `aiperf eval replay-compare` Options

#### `run_a` `<RUN_A>`

The baseline replay run directory

#### `run_b` `<RUN_B>`

The candidate replay run directory

#### `--controlled-difference` `<CONTROLLED_DIFFERENCES>`

Topology facts intentionally different between the runs (the controlled condition), repeatable: hardware, endpoint, docker, docker_platform, host, images, concurrency, cache, client

#### `--family` `<FAMILIES>`

Restrict the report to these metric families (model_side, tool_e2e)

#### `--format` `<FORMAT>`

Report format written beside the JSON on stdout: json, csv, markdown

*Default: `json`*

#### `--output` `<OUTPUT>`

Write the report to this file instead of stdout. The write is create-new: an existing path is refused, never replaced

## `aiperf cache create` Options

#### `--config` `<CONFIG>`

Config-v2 authoring used to load and materialize the source dataset

*Short: `-f`*

#### `--output` `<OUTPUT>`

Destination portable `tar+zstd` prepared-input archive

*Short: `-o`*

## `aiperf cache inspect` Options

#### `--archive` `<ARCHIVE>`

Existing portable `tar+zstd` prepared-input archive

*Short: `-a`*

## `aiperf cache restore` Options

#### `--archive` `<ARCHIVE>`

Existing portable `tar+zstd` prepared-input archive

*Short: `-a`*

#### `--config` `<CONFIG>`

Config-v2 execution settings that must be checked against archive provenance

*Short: `-f`*

## `aiperf playback build` Options

#### `--input` `<DIR>`

Local bundle directory

#### `--output` `<FILE>`

Output HTML file (atomically replaced; must not resolve inside the bundle)

## `aiperf playback inspect` Options

#### `--input` `<DIR>`

Local bundle directory

#### `--output-format` `<OUTPUT_FORMAT>`

Select human text or a JSON document

*Default: `json`*

## `aiperf playback verify` Options

#### `--input` `<DIR>`

Local bundle directory

## `aiperf graph validate` Options

#### `path` `<PATH>`

Existing local file or directory containing the graph input

#### `--graph-format` `<GRAPH_FORMAT>`

Supported built-in graph formats

#### `--tokenizer` `<TOKENIZER>`

Built-in tokenizer name or existing local tokenizer directory

*Default: `builtin`*

#### `--endpoint-type` `<ENDPOINT_TYPE>`

Endpoint type used to validate graph-input compatibility; applies only to `--graph-format agent_recording`, where it defaults to `chat`

#### `--source-format` `<SOURCE_FORMAT>`

Imported recorded-agent source format; applies only to `--graph-format agent_recording`

#### `--seed` `<SEED>`

Deterministic graph lowering seed, 0 when omitted; refused for `--graph-format generated_agent`, whose profile `seed` decides the plan

#### `--pace` `<PACE>`

Require authored profiling-plan arrival offsets

#### `--output-format` `<OUTPUT_FORMAT>`

Select human text or a JSON report

*Default: `text`*

## `aiperf graph explain` Options

#### `path` `<PATH>`

Existing local file or directory containing the graph input

#### `--graph-format` `<GRAPH_FORMAT>`

Supported built-in graph formats

#### `--tokenizer` `<TOKENIZER>`

Built-in tokenizer name or existing local tokenizer directory

*Default: `builtin`*

#### `--endpoint-type` `<ENDPOINT_TYPE>`

Endpoint type used to validate graph-input compatibility; applies only to `--graph-format agent_recording`, where it defaults to `chat`

#### `--source-format` `<SOURCE_FORMAT>`

Imported recorded-agent source format; applies only to `--graph-format agent_recording`

#### `--seed` `<SEED>`

Deterministic graph lowering seed, 0 when omitted; refused for `--graph-format generated_agent`, whose profile `seed` decides the plan

#### `--output-format` `<OUTPUT_FORMAT>`

Select human text or a JSON report.

For `--graph-format generated_agent` the JSON document is the plan summary itself, byte-equal to the `plan-summary.json` that `graph export-plan` writes. That document is Python AIPerf's own artifact and carries no AIPerf schema token, unlike the `aiperf.graph.error.v1` envelope this command emits for a failure.

*Default: `text`*

## `aiperf graph visualize` Options

#### `path` `<PATH>`

Existing local file or directory containing the graph input

#### `--graph-format` `<GRAPH_FORMAT>`

Supported built-in graph formats

#### `--tokenizer` `<TOKENIZER>`

Built-in tokenizer name or existing local tokenizer directory

*Default: `builtin`*

#### `--endpoint-type` `<ENDPOINT_TYPE>`

Endpoint type used to validate graph-input compatibility; applies only to `--graph-format agent_recording`, where it defaults to `chat`

#### `--source-format` `<SOURCE_FORMAT>`

Imported recorded-agent source format; applies only to `--graph-format agent_recording`

#### `--seed` `<SEED>`

Deterministic graph lowering seed, 0 when omitted; refused for `--graph-format generated_agent`, whose profile `seed` decides the plan

#### `--trace` `<TRACE>`

Select a retained trace by identifier

#### `--output` `<OUTPUT>`

Write rendered output to this path

#### `--output-format` `<OUTPUT_FORMAT>`

Select Markdown or raw Mermaid output

*Default: `markdown`*

#### `--no-validate`

Render best-effort topology even when validation reports errors

## `aiperf graph export-plan` Options

#### `profile` `<PROFILE>`

Existing local generated-agent profile (TOML)

#### `--output` `<OUTPUT>`

Directory receiving `plan-summary.json` and `trees.jsonl`. Created if missing; the two files are written create-new, so a directory that already holds an export is refused rather than overwritten

## `aiperf slurm generate` Options

#### `--config` `<CONFIG>`

Path to the AIPerf Config v2 YAML file

#### `--worker-groups` `<WORKER_GROUPS>`

Number of load-generating worker groups (controller is an extra task)

#### `--job-name` `<JOB_NAME>`

SLURM job name

*Default: `aiperf`*

#### `--partition` `<PARTITION>`

SLURM partition

#### `--account` `<ACCOUNT>`

SLURM account

#### `--time` `<TIME>`

Job time limit: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM, D-HH:MM:SS, or INFINITE/UNLIMITED/-1 (0 means unlimited)

*Default: `01:00:00`*

#### `--nodes` `<NODES>`

Node count (default: worker groups + 1)

#### `--ntasks-per-node` `<NTASKS_PER_NODE>`

Tasks per node

*Default: `1`*

#### `--gpus-per-node` `<GPUS_PER_NODE>`

GPUs per node (optional)

#### `--controller-port` `<CONTROLLER_PORT>`

Velo bootstrap port for the controller (AIPERF_CONTROLLER_PORT)

#### `--output` `<OUTPUT>`

Write the script to this file instead of stdout

#### `--run-dir` `<RUN_DIR>`

Run directory holding this run's private bootstrap material (default: `<job-name>-slurm-run` beside the resolved config). Ancestor symlinks are resolved so a shared filesystem such as `/scratch` works; a symlink run root itself is still refused

#### `--executable` `<EXECUTABLE>`

Compute-node `aiperf` executable the script invokes (default: `aiperf` from the compute node's PATH)
