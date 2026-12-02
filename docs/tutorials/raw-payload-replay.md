---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Raw Payload Replay
---

# Raw Payload Replay

Benchmark LLM servers by replaying pre-built API request bodies without endpoint formatting.

## Overview

The `raw_payload` dataset type replays complete API request bodies from your JSONL files without reconstructing them through an endpoint formatter. Both `raw_payload` and `inputs_json` decode source JSON before dispatch, so source formatting and duplicate object member names are not preserved. Raw request exports retain the dispatched body, not the authored dataset file or discarded duplicate members. Explicit body overrides can still change fields on endpoint types that permit them. For example, request-ID body injection can replace an authored Chat field; avoid such overrides when payload fidelity is required.

This is useful when you:

- **Have captured production traffic** and want to replay decoded request bodies without endpoint formatting
- **Need full control** over every field in the request body (model, temperature, tools, system prompts, etc.)
- **Are testing non-standard APIs** where AIPerf's built-in endpoint formatters do not apply
- **Want to benchmark with pre-built payloads** exported from another tool or logging pipeline

---

## Input Modes

The loader supports two input modes, selected automatically based on whether `--input-file` points to a file or a directory.

### Single File Mode

Each line in the JSONL file is a complete API request payload. Each line becomes a separate single-turn conversation.

```
payloads.jsonl
  line 1 -> conversation 1 (single turn)
  line 2 -> conversation 2 (single turn)
  line 3 -> conversation 3 (single turn)
```

### Directory Mode

Each `.jsonl` file in the directory is one multi-turn conversation. Lines within a file are ordered turns. Files are processed in sorted alphabetical order.

```
payloads/
  session_001.jsonl -> conversation 1 (lines = turns)
  session_002.jsonl -> conversation 2 (lines = turns)
  session_003.jsonl -> conversation 3 (lines = turns)
```

---

## File Format

For `--custom-dataset-type raw_payload`, each JSONL line must be a valid JSON object containing at minimum a `messages` key with a list value. Additional fields (model, temperature, max_tokens, tools, stream, etc.) are retained unless an explicitly configured, supported body override replaces them. These loader requirements do not apply to `inputs_json` decision payloads.

### Single-Turn Example

```jsonl
{"messages": [{"role": "user", "content": "What is machine learning?"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 100}
{"messages": [{"role": "user", "content": "Explain neural networks."}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 200}
{"messages": [{"role": "user", "content": "How does backpropagation work?"}], "model": "Qwen/Qwen3-0.6B", "temperature": 0.7}
```

### Multi-Turn Example (Directory Mode)

Each file represents a conversation. Each line carries the full message history for that point in the conversation:

**`session_001.jsonl`:**
```jsonl
{"messages": [{"role": "user", "content": "Hello"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 100}
{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}, {"role": "user", "content": "How are you?"}], "model": "Qwen/Qwen3-0.6B", "temperature": 0.7}
```

### Auto-Detection

When `--custom-dataset-type` is not specified, AIPerf auto-detects raw payload format by checking the first non-empty line for a `messages` key with a list value. In directory mode, it checks the first `.jsonl` file found.

Auto-detection rejects records that contain a `conversation_id` key or a `data` key with a list value (to avoid conflicts with other dataset formats). If your payloads include these keys, use `--custom-dataset-type raw_payload` explicitly.

---

## Basic Usage

### Single File

```bash
cat > payloads.jsonl << 'EOF'
{"messages": [{"role": "user", "content": "What is machine learning?"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 100}
{"messages": [{"role": "user", "content": "Explain neural networks."}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 200}
{"messages": [{"role": "user", "content": "How does backpropagation work?"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 150}
EOF

aiperf profile \
    --input-file payloads.jsonl \
    --model Qwen/Qwen3-0.6B \
    --custom-dataset-type raw_payload \
    --streaming \
    --url localhost:8000 \
    --concurrency 2
```

Since auto-detection recognizes files with `messages` arrays, you can omit `--custom-dataset-type`:

```bash
aiperf profile \
    --input-file payloads.jsonl \
    --model Qwen/Qwen3-0.6B \
    --streaming \
    --url localhost:8000 \
    --concurrency 2
```

### Directory for Multi-Turn Conversations

```bash
mkdir -p conversations/

cat > conversations/session_001.jsonl << 'EOF'
{"messages": [{"role": "user", "content": "What is Python?"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 200}
{"messages": [{"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "Python is a programming language."}, {"role": "user", "content": "Show me a hello world example."}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 200}
EOF

cat > conversations/session_002.jsonl << 'EOF'
{"messages": [{"role": "user", "content": "Explain REST APIs."}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 300}
{"messages": [{"role": "user", "content": "Explain REST APIs."}, {"role": "assistant", "content": "REST is an architectural style..."}, {"role": "user", "content": "What about GraphQL?"}], "model": "Qwen/Qwen3-0.6B", "max_tokens": 300}
EOF

aiperf profile \
    --input-file conversations/ \
    --model Qwen/Qwen3-0.6B \
    --custom-dataset-type raw_payload \
    --streaming \
    --url localhost:8000 \
    --concurrency 2
```

---

## Endpoint Type

Choose an endpoint type compatible with the retained request shape and response contract. Raw payloads bypass payload formatting, but endpoint-specific validation, headers, URL paths, response parsing, and permitted explicit body overrides still apply. On Chat replay, `AIPERF_ENDPOINT_REQUEST_ID_FIELD=model` replaces the authored `model` with the request ID, not the configured model. Structured turns converted into preformatted payloads can also inherit `--extra-inputs` overrides. The `raw_payload` loader requires a chat `messages` array; payloads with other shapes need a compatible loader. For OpenAI Decisions and Jev System One, use `inputs_json` as shown in the [structured decision examples](#structured-decision-apis).

Using a regular endpoint type (e.g., the default `chat`) is recommended because it provides structured response parsing (token counts, finish reasons, choices) instead of generic auto-detection.

For non-standard APIs where no built-in endpoint matches, use `--endpoint-type raw`. The raw endpoint does not append a URL path (you must include the full path in `--url`) and parses responses using auto-detection. For non-standard response formats, you can specify a [JMESPath](https://jmespath.org/) expression via `--extra-inputs response_field:<expression>` to extract the relevant field.

---

## Configuration Reference

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `--input-file` | Yes | -- | Path to an InputsFile JSON file for structured decision replay, or a JSONL file or directory of JSONL files for chat replay |
| `--model` | Yes | -- | Model name (e.g., `Qwen/Qwen3-0.6B`) |
| `--endpoint-type` | No | `chat` | Match the payload and response schema; `raw` is available for non-standard APIs |
| `--custom-dataset-type` | No | Auto-detected | Use `inputs_json` for structured decision replay or `raw_payload` for the chat JSONL workflow |
| `--streaming` | No | `false` | Enable streaming responses |
| `--url` | No | `localhost:8000` | Server base URL or a supported full endpoint URL; `raw` requires the full path |
| `--concurrency` | No | -- | Number of concurrent users |
| `--dataset-sampling-strategy` | No | `sequential` | `sequential`, `random`, or `shuffle` |

---

## Context Mode

Raw payload conversations use `message_array_with_responses` [context mode](../reference/conversation-context-mode.md) by default. AIPerf does not accumulate prior turns or inject server responses into subsequent raw requests. Explicit body overrides supported by the selected endpoint can still replace authored fields.

This is the correct behavior because raw payloads already contain the complete message history for each turn. In directory mode, each line in a session file should include all prior context needed for that point in the conversation (see the multi-turn examples above).

To retain live model responses (including tool calls) between structured-message turns, use `--custom-dataset-type mooncake_trace` with `"assistant_responses": "live"` on every row in the session. The first row carries the initial history, which may include earlier recorded assistant messages; later rows carry only new messages. See [Live Responses for Structured Messages](../benchmark-modes/trace-replay.md#live-responses-for-structured-messages).

### Tokenizer selection during replay

The serving model in a replay payload and the model used to resolve a tokenizer are separate identities. Verbatim payload replay preserves the configured model's tokenizer for an otherwise unmapped serving alias, including `inputs_json` and `raw_payload` with or without preformatting. An explicit `--tokenizer`, an explicit tokenizer mapping, or a model in the configured model list takes precedence. If a Chat request-ID override replaces `model`, records retain the wire value while tokenizer resolution keeps the pre-override identity. Set the tokenizer explicitly when a serving alias does not identify its tokenizer.

Structured Chat records retain the effective formatted wire model, including model overrides from endpoint extras or per-turn extra body fields. Explicit tokenizer settings, mapped wire aliases, and configured wire models take precedence. When formatting selects a different, unmapped serving alias, tokenizer resolution falls back to the authored model identity; preformatted replay retains that identity in its index metadata, including secondary models. This is a declared identity fallback, not recovery from a tokenizer-loading error. Request-ID injection does not change the selection, whether it targets `model`, another field, or no body field. An unavailable selected tokenizer produces a record error; AIPerf does not substitute another tokenizer because of a temporary loading failure. Tokenizer load failures reported as `TokenizerError` use a per-parser cache of up to 128 effective-source/load-option entries with a one-second expiry; expiry or eviction permits later tokenizer retries without resending HTTP requests. Ambiguous alias errors retain their original diagnostic and are not cached. Decision endpoints do not perform client-side tokenization.

Structured turns whose unconfigured authored model already equals the wire model retain a legacy difference: preformatted payload-byte dispatch uses the configured primary tokenizer fallback, while session dispatch attempts the authored model. Configure an explicit tokenizer or model-to-tokenizer mapping for comparable counts across preformatting modes.

---

## Structured decision APIs

Use `--endpoint-type decisions` for OpenAI-schema `POST /v1/decisions` or `--endpoint-type systemone` for Jev `POST /v1/systemone`. Both adapters are text-only and non-streaming, preserve structured responses rather than converting JSON into generated text, and reject `nvext` and SGLang-native Decisions formats. The OpenAI adapter requires text `instructions` for every question and accepts only `user` messages in `input`; `system` and `developer` messages are rejected. Engine selection is independent: qualify each SGLang or vLLM serving profile separately.

Decision inference probes and measured requests do not follow HTTP redirects. Configure the final POST URL directly so a redirect cannot change the request method or discard the authored body.

Both decision endpoint types accept a server base URL or the complete matching route, such as `--url http://localhost:8000/v1/decisions` or `--url http://localhost:8000/v1/systemone`; the route is not appended twice.

The `raw_payload` JSONL loader requires a chat `messages` array. For decisions, use the existing `inputs_json` loader instead: it accepts complete payloads without inventing chat fields. Save this example as `decisions.json`:

```json
{"data":[{"session_id":"department","payloads":[{"model":"qualified-model","input":"Please correct my invoice.","questions":[{"type":"choice","name":"department","instructions":"Which department should handle this?","choices":[{"value":"billing"},{"value":"support"}]}]}]}]}
```

```bash
aiperf profile --model qualified-model --endpoint-type decisions \
    --url http://localhost:8000 --custom-dataset-type inputs_json \
    --input-file decisions.json --request-count 20 --concurrency 1 \
    --use-server-token-count --no-gpu-telemetry --export-level raw \
    --artifact-dir artifacts/decisions
```

For System One, save `systemone.json` and use `--endpoint-type systemone --input-file systemone.json` with a different artifact directory:

```json
{"data":[{"session_id":"department","payloads":[{"model":"qualified-model","state":"Please correct my invoice.","questions":{"department":{"type":"choice","instructions":"Which department should handle this?","criteria":{"billing":"Billing requests","support":"Technical support"}}}}]}]}
```

System One accepts 1–255 choices or 1–10 score levels. OpenAI requests accept 1–400 questions; choice questions require 2–255 candidates, and score questions require 2–10 levels. Optional OpenAI choice and level descriptions must be strings. Predicates take instructions without an option list. Optional System One instructions and choice descriptions may be strings, objects, arrays, or null, but not standalone booleans or numbers. Score levels may be strings, objects, or arrays, but not standalone booleans, numbers, or null. Objects and arrays may contain nested boolean values. OpenAI input lists and user-message content arrays may be empty; question instruction arrays must contain at least one part. Supported parts are `input_text` and `input_json` containing an object or array of objects, which OpenAI renders as text. They are replayed unchanged; image parts remain unsupported. These are adapter wire-contract checks, not a promise that every backend model profile supports every valid shape.

OpenAI `input_json.data` is validated before dispatch against the documented limits: 32 container levels, 10,000 JSON values, and 256 KiB of compact UTF-8 JSON. The local validation counts the data root as the first container and first value, counts nested arrays/objects and their values, and excludes object keys from the value count. In-range data is replayed unchanged. These adapters enforce the stated text-profile guards, not every upstream request-schema constraint; additional server validation failures remain benchmark record errors. See the [OpenAI Decisions reference](https://developers.openai.com/api/reference/resources/decisions/methods/create).

The `inputs_json` replay path also has a local payload-encoder nesting limit, independent of the upstream System One schema. The mmap writer's `json_parts` encoder rejects values deeper than depth 254, with the complete API request root at depth zero. Count the request envelope and every nested object/array edge, including the final scalar's depth, not only score-criterion nesting. A deeply nested criterion accepted by the adapter in a pre-encoded unit fixture may therefore be impossible to dispatch through this CLI path. Flatten the payload for replay; deep-fixture acceptance does not qualify deeper CLI inputs or model support.

With a positive `--wait-for-model-timeout`, inference readiness probes call the selected decision route with a text-only predicate question and require a valid HTTP-200 predicate answer. Rejected requests and malformed success bodies do not establish inference readiness. For every endpoint type, including Chat, the `models` and `both` values of `--wait-for-model-mode` now recognize both OpenAI `data[].id` and TypeSafe `models[].name` catalogs. Decision endpoints reject a non-null catalog error in either shape. Other endpoint types retain legacy error-tolerant OpenAI `data[].id` matching, while the newly supported TypeSafe shape requires a null error. If `/v1/models` returns HTTP 404, the catalog check falls back to a GET on the base URL and accepts a 2xx response as liveness only; it does not confirm model registration. Mode `both` continues with the inference check after either catalog confirmation or the liveness fallback. Readiness probes run before measurement and do not validate the capabilities needed by every replay payload.

For complete decision URLs whose version boundary or configured route suffix identifies the service prefix, catalog-fallback liveness probes that derived prefix instead of the POST-only inference route. Explicit unversioned endpoint suffixes preserve interior `v1` service-prefix segments: `--url http://host/gateway/v1/tenant --custom-endpoint /evaluate` uses `/gateway/v1/tenant/v1/models` and falls back to `/gateway/v1/tenant`. A complete explicit endpoint ending in `/v1` still falls back to its derived service prefix, not the POST-only route. A full unversioned custom URL combined with `--custom-endpoint /` does not identify a separate service prefix. Prefer `--url http://host/tenant --custom-endpoint /evaluate`: inference targets `/tenant/evaluate`, while catalog-fallback liveness targets `/tenant`. Query parameters are preserved.

For catalog readiness, a custom endpoint containing multiple `v1` segments must be API-relative, beginning with `/v1/`; otherwise readiness rejects the ambiguous service boundary before any HTTP request. Slash-only overrides are also ambiguous when the complete URL contains multiple `v1` boundaries, unless it ends in the recognized `/v1/decisions` or `/v1/systemone` suffix. An explicitly empty `--custom-endpoint` value is invalid; omit the flag to select the built-in route. For example, use `--url http://host/tenant --custom-endpoint /v1/team/v1/evaluate` instead of an ambiguous complete custom URL with `--custom-endpoint /` or a tenant-qualified `/tenant/v1/team/v1/evaluate` override. This also replaces configurations that previously happened to work with an inferred inner version boundary. The API-relative override works with either the service-base URL or the complete inference URL. Single-version boundaries and recognized built-in suffixes remain supported. Inference-only readiness does not need to infer a catalog prefix. Complete matching decision URLs retain their authored trailing slash. Chat keeps its existing trailing-slash normalization for both readiness and measurement.

Unset `AIPERF_ENDPOINT_REQUEST_ID_FIELD` for either decision endpoint. Decision configuration rejects request-ID body injection before dispatch because it would change the exact replay payload, potentially overwriting `model` or `questions`. Kubernetes services validate the serialized run in their own container environment before starting a worker. This restriction does not apply to ordinary Chat replay. Header-based request IDs remain available; other endpoint types keep their existing body-injection behavior.

Each replay payload must contain the model alias the server should evaluate. Without readiness enabled, the server receives that payload model, not the configured `--model`. Enabled readiness checks use the configured model rather than checking each payload model. The adapters do not merge generation settings, replace the model, coerce choice values, or rewrite questions. OpenAI string and boolean choices remain distinct, and answer arrays are checked positionally against question names; choice distributions must contain every typed candidate exactly once, in any order. OpenAI score entries bind probabilities and level labels by their zero-based `value`, regardless of distribution order. System One answer and candidate maps are matched by key, regardless of JSON object serialization order; score criteria remain an ordered array. Both adapters check answer counts. Malformed HTTP-200 responses become record errors; infrastructure errors and genuine OpenAI refusals remain distinct. Confidence is checked as a finite probability, not against an invented universal calibration formula. Missing usage remains unknown, and actual nonzero output-token usage is retained when a backend performs an internal decode.

Use `--use-server-token-count`, as in the command above, to select validated server usage for the record parser's token counts. Without this flag, these non-tokenizing adapters leave those counts unknown even when the server reports usage. The flag does not override endpoint metadata: tokenization-only and generated-token metrics, including ISL and OSL, remain suppressed for these endpoints. Use raw response exports to audit reported usage, including nonzero internal decode counts. Only validated decision fields feed parsed usage; other provider aliases remain in raw response evidence. Missing, null, empty, or malformed usage does not invalidate an otherwise valid answer. Available nonnegative integer counters are retained individually; missing or invalid counters, null details, and inconsistent totals remain unknown rather than becoming measured zero. The original usage remains in response data and raw exports. This accounting tolerance is not a claim of complete OpenAI response-schema conformance.

Structured System One score labels are compared as decoded JSON values, with boolean/number distinctions preserved. Fractional numbers use the existing `orjson` binary64 precision, not arbitrary-precision decimal or source-spelling equality; `1` and `1.0000000000000001` can therefore compare equal after decoding. Use strings when an exact decimal label identity is required. This follows the numeric interoperability limits described in [RFC 8259, section 6](https://www.rfc-editor.org/rfc/rfc8259.html#section-6); raw response evidence is retained.

Named OpenAI questions require matching answer names, including refusals. Only unnamed questions allow an omitted or null answer name. The adapter accepts the documented Decisions refusal shape (`type` and `name`), not a Chat Completions-style refusal text field. See the [OpenAI Decisions response contract](https://developers.openai.com/api/reference/resources/decisions/methods/create#returns).

A correctly named refusal is valid structured response data and does not set a record error. The request counts as successful even if every question was refused. Successful-request counts therefore do not measure answered-question throughput; inspect raw response evidence to distinguish answers from refusals.

Reported `input_tokens_details.cached_tokens` and `cache_write_tokens` are included in `input_tokens`, not added to it. Both validated counts are available through parsed usage accessors. The adapter first drops individual invalid counters, including any count exceeding the measured or derived input bound. It then discards the remaining input-detail group if the sum of its validated counts exceeds that bound. For example, with `input_tokens: 10`, `cached_tokens: 11`, and `cache_write_tokens: 2`, the read count is dropped but the write count is retained. The original usage remains in the raw response. See the [OpenAI Decisions caching guide](https://developers.openai.com/api/docs/guides/decisions#reuse-shared-input-with-prompt-caching).

OpenAI prompt-cache breakpoints belong on shared `input_text` parts, not question instructions or `input_json` parts. A marker may be `null` or an object containing only `mode: "explicit"`; an empty object uses the documented explicit default. Invalid modes such as `implicit` are rejected before dispatch; request-level `prompt_cache_options` are separate. Valid markers, ordinary text, and that property name inside opaque `input_json.data` remain unchanged. See the [OpenAI Decisions reference](https://developers.openai.com/api/reference/resources/decisions/methods/create).

For both contracts, a score is the probability-weighted mean of zero-based level indices, not a value normalized to 0–1. For example, probabilities `[0.2, 0.3, 0.5]` over three levels produce a score of `1.3`. Scores must lie between zero and the highest level index, inclusive. The adapters check the weighted-mean relationship and distribution normalization within an absolute tolerance of `1e-6`. System One choices must select a highest-probability candidate, allowing ties within that tolerance. Servers that round probabilities or scores beyond this tolerance produce record errors; send full-precision values for this adapter. This is an AIPerf validation boundary, not a precision guarantee in either provider's schema. See the [OpenAI score contract](https://developers.openai.com/api/docs/guides/decisions#score-against-a-rubric) and [System One score contract](https://docs.typesafe.ai/primitives/score).

These adapters provide structural validation, not complete official SDK/schema conformance or an aggregate question-throughput report. Validation uses decoded JSON: `orjson` retains the last occurrence of duplicate object member names, so duplicate raw JSON keys are not separately detected. Raw response exports retain the received server response text, including repeated keys. In contrast, the `inputs_json` loader collapses duplicate input keys before dispatch; raw request exports retain the dispatched body, not the original source file or its discarded duplicate keys. Retain the original input file and its SHA-256 checksum to audit authored input keys.

Internal parsed-response question/refusal counts are not exported. Request latency and HTTP throughput are not question throughput. Generated-text TTFT, inter-token latency and output-token-throughput metrics are not applicable. Configuration rejects `AIPERF_RECORD_STRIP_PAYLOAD_BYTES=true` for these endpoints before dispatch because response reconciliation needs the dispatched payload. Automatic retention keeps the bytes required by the endpoint metadata. Model quality, numerical parity, physical GPU cancellation and performance qualification need separate campaigns. See [enhancement #1536](https://github.com/ai-dynamo/aiperf/issues/1536) and the [Dynamo benchmark workstream](https://github.com/ai-dynamo/dynamo/pull/15886) for remaining scope.

## Tips

- **The `raw` endpoint requires the full API path in `--url`.** The `decisions` and `systemone` endpoint types accept either a base URL or their complete matching route.
- **The `raw_payload` loader requires a `messages` list on every JSONL record.** Use `inputs_json` for Decisions and System One bodies without chat fields.
- **The `raw_payload` loader skips empty lines** in both file and directory modes.
- **The `raw_payload` loader sorts directory files alphabetically.** Name files with zero-padded numbers (e.g., `session_001.jsonl`) for predictable ordering.
- **The `raw_payload` loader ignores non-`.jsonl` files** in directory mode.
- **Replay bypasses formatting, not validation or permitted explicit overrides.** The loader checks its input structure; the selected endpoint can validate request and response contracts. Endpoints that allow explicit body overrides can replace authored fields. The `inputs_json` Decisions and System One adapters validate supported schemas without rewriting valid decoded payloads.
- **Default sampling is `sequential`**. Use `--dataset-sampling-strategy shuffle` or `random` for varied ordering.
