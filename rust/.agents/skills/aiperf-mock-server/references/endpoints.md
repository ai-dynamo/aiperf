<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Routes and endpoint selection

`crates/mock-server/src/app.rs` owns the full Axum route catalog; native endpoint
IDs live in `crates/core`, especially `src/endpoints/type_id.rs` and category registrations.
A route existing in the full router does not mean an alternate engine serves it.
Do not invent an endpoint ID from a service-kind name.

| Family | Routes and endpoint guidance |
| --- | --- |
| OpenAI text/chat | /v1/chat/completions (`chat`), /v1/completions (`completions`), /v1/responses (`responses`) |
| Anthropic | /v1/messages; match native messages endpoint and usage dialect |
| Token-native | /inference/v1/generate (`vllm_generate`); inspect token IDs/usage rather than text-only assertions |
| KServe aliases | /openai/v1/chat/completions, /completions, /embeddings, /models with registered kserve_* IDs |
| Embeddings | /v1/embeddings, /v1/chat/embeddings; Ollama /api/embed and /api/embeddings use distinct payloads |
| Rankings | /v1/ranking uses nim_rankings, not an unregistered rankings ID; /rerank hf_tei_rankings, /v2/rerank cohere_rankings |
| Native generators | /generate and /generate_stream (TGI), /sglang/generate, /api/chat and /api/generate (Ollama) |
| Images/multimodal | /v1/images/generations, /v1/images/edits, /v1/image/infer and /v1/infer retrieval aliases, /v1/custom-multimodal |
| Audio/video | /v1/audio/transcriptions; /v1/videos creation and /v1/videos/{id} status plus /content download |
| RAG | /rag/api/prompt (solido_rag) |
| KServe protocol | /v2/models/{model}/infer, readiness, /v1/models/{model}:predict; exact tensor/prediction lowering |
| SageMaker | /endpoints/{endpoint_name}/invocations and invocations-response-stream |
| Health/models | /health, /, /v1/models and model detail; explicit ready-delay/disabled-model fixtures change readiness |
| Management | /flush_cache, /reset_prefix_cache, /start_profile, /stop_profile, /v1/metrics |
| Capture/mock exporters | /api/2.0/mlflow/*, /api/wandb/runs, /mock/wandb/upload/{token}, /graphql |
| WebSocket/eventstream | /mock/websocket/*, /mock/eventstream and source-defined realtime routes/flags |

This is a family guide, not a closed route list. Read matching request/response
models and exact methods before building a fixture. Some routes are management or
capture endpoints, not native benchmark endpoint IDs. Treat source-defined auth,
header, readiness, WebSocket frame/timing/error behavior as separate selected
features; validate actual WebSocket/duplex behavior rather than an HTTP 200 handshake.

For each chosen dialect, inspect the native factory's resolved path and fields.
Include positive body/framing assertions and the appropriate unsupported/malformed
control. SSE text deltas, Responses lifecycle events, token-native integer outputs,
embedding vectors, ranking scores, media bytes and KServe tensors are not
interchangeable success checks. Use current CLI e2e sources under
`crates/aiperf/tests/e2e/` for actual producer/consumer examples.

Media URL fields are opaque by default; enable the explicitly authorized content
fetch fixture to exercise network/media metrics. A successful mock response can
still accompany a failed best-effort fetch. Do not conclude the content server was
used from a URL appearing in a request. See [latency-and-load.md](latency-and-load.md)
and [grpc-and-transports.md](grpc-and-transports.md) for those boundaries.
