---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Profile KServe Endpoints
---

# Profile KServe Endpoints

AIPerf supports nine KServe endpoint dialects through Config v2: three
OpenAI-compatible endpoints, KServe V1 Predict, and five KServe V2 (Open
Inference Protocol) dialects.

## Endpoint matrix

| Endpoint type | Shape | HTTP | Native gRPC | Streaming |
|---|---|---:|---:|---:|
| `kserve_chat` | OpenAI Chat Completions | Yes | No | HTTP SSE |
| `kserve_completions` | OpenAI Completions | Yes | No | HTTP SSE |
| `kserve_embeddings` | OpenAI Embeddings | Yes | No | No |
| `kserve_v1_predict` | `instances` / `predictions` | Yes | No | No |
| `kserve_v2_infer` | OIP typed tensors | Yes | Yes | gRPC server stream |
| `kserve_v2_embeddings` | OIP typed tensors | Yes | Yes | No |
| `kserve_v2_rankings` | OIP typed tensors | Yes | Yes | No |
| `kserve_v2_vlm` | OIP text and image tensors | Yes | Yes | gRPC server stream |
| `kserve_v2_images` | OIP image-generation tensors | Yes | Yes | No |

The three OpenAI-compatible endpoints use `/openai/v1/...`. KServe V1 uses
`/v1/models/{model_name}:predict`, and KServe V2 HTTP uses
`/v2/models/{model_name}/infer`. AIPerf expands `{model_name}` from the
effective model selected for each request.

## Native gRPC example

Native gRPC is configured through a Config v2 file. Select the
`grpc` transport explicitly, or author a `grpc://` or `grpcs://` endpoint URL
and let the scheme select it when no transport is authored:

```yaml
# kserve-grpc.yaml
schemaVersion: "2.0"

benchmark:
  models: [my-triton-model]
  transport:
    type: grpc
    config: {}
  endpoint:
    urls: ["grpc://triton.default.svc.cluster.local:8001"]
    type: kserve_v2_infer
    streaming: true
    waitForModelTimeout: 0
    headers:
      authorization: ${INFERENCE_AUTHORIZATION:Bearer local-token}
  dataset:
    type: synthetic
    entries: 100
    prompts: {isl: 512, osl: 128}
  phases:
    - name: profiling
      type: concurrency
      requests: 100
      concurrency: 8
  tokenizer:
    name: cl100k_base
    trustRemoteCode: false
    applyChatTemplate: false
  gpuTelemetry: {enabled: false}
  serverMetrics: {enabled: false}
  artifacts:
    dir: ./artifacts/kserve-grpc
```

Run the benchmark:

```bash
aiperf profile --config kserve-grpc.yaml
```

With `streaming: false`, the runner calls `ModelInfer`. With `streaming: true`,
`kserve_v2_infer` and `kserve_v2_vlm` call `ModelStreamInfer`, enabling TTFT
and inter-token measurements.

## KServe V1 Predict over HTTP

KServe V1 Predict is an HTTP dialect:

```yaml
schemaVersion: "2.0"

benchmark:
  models: [tensorflow-model]
  transport:
    type: http
    config: {}
  endpoint:
    urls: ["http://tensorflow-serving.default.svc.cluster.local:8501"]
    type: kserve_v1_predict
    streaming: false
    extra:
      v1_input_field: sentence
      v1_output_field: answer
  dataset:
    type: synthetic
    entries: 50
    prompts: {isl: 32, osl: 1}
  phases:
    - {name: profiling, type: concurrency, requests: 50, concurrency: 4}
  gpuTelemetry: {enabled: false}
  serverMetrics: {enabled: false}
```

The default input and output fields are `text` and `output`. AIPerf sends
`{"instances": [{"text": "..."}]}` and accepts dictionary or scalar entries
under `predictions`, with normal endpoint auto-detection as a fallback.

## KServe V2 selectors

Use endpoint `extra` fields when a model configuration uses non-default tensor
names. Unconsumed values become request-level OIP parameters.

```yaml
endpoint:
  urls: ["grpc://triton:8001"]
  type: kserve_v2_infer
  streaming: true
  extra:
    v2_input_name: INPUT_TEXT
    v2_output_name: OUTPUT_TEXT
    temperature: 0.7
    top_k: 40
```

The other KServe V2 dialects expose corresponding selectors for embeddings,
rankings, VLM media, and image tensors. The selected endpoint validates these
values before the run starts.

## Limits

- `transport.type: grpc` accepts only `grpc://` or `grpcs://` URLs.
- All URLs in one run must use the same gRPC security scheme.
- KServe model-readiness probing is unsupported with `transport.type: grpc`.
  A positive `waitForModelTimeout` is rejected during validation: KServe
  supplies an HTTP readiness policy, but the gRPC executor requires a
  gRPC readiness policy. Leave the timeout at its default `0` to skip probing.
- GPU/server/network/live-streaming sidecars are not advertised for the gRPC
  pair yet. AIPerf rejects them instead of silently dropping them.

See [Native gRPC Transport](grpc-transport.md) for channel reuse, TLS,
cancellation, status mapping, and trace behavior.
