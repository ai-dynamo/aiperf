---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Custom Dataset Guide
---

# Custom Dataset Guide

Benchmark LLMs with your own data using single-turn requests, multi-turn conversations, random sampling, or production trace replay.

### Dataset size and reuse

`--num-dataset-entries` does not limit source records in `single_turn`,
`multi_turn`, `raw_payload`, or most trace files. For `weka_trace` and `tracelab`
files, the effective entry count selects only the first eligible traces for
reconstruction: a limit of 2 with
five eligible traces loads two; the others cannot participate in replay.
For CLI-created trace datasets, that count can also come from
`--num-conversations` or `--request-count`, following the precedence below.
For `random_pool`, it controls the
number of generated conversations sampled from the complete pool; it does not
trim the pool. Outside fixed-schedule mode, use `--num-conversations N` to limit
conversations issued from an ordinary custom file. A conversation includes all
turns grouped under its session ID, so this is a conversation limit, not a row or
turn limit. Fixed-schedule replay derives its default request total from loaded,
filtered request metadata; an explicit `--request-count` caps wire requests.
See [trace replay](../benchmark-modes/trace-replay.md#automatic-fixed-schedule-promotion).

Pool sizing and file-backed Weka and TraceLab trace selection use these count rules:

| Invocation | Dataset size or Weka/TraceLab source limit |
|---|---|
| CLI-created dataset | Explicit `--num-dataset-entries`, then `--num-conversations`, then `--request-count`. With none set, synthetic and `random_pool` datasets generate 100 entries; file-backed Weka and TraceLab sources have no entry-count cap. |
| With `--config` | Explicit `--num-dataset-entries`, then `--num-conversations`, then the configured entries or the format's default. `--request-count` does not override dataset entries. |

These sizing rules do not trim ordinary authored-file rows. Generated pools may
be reused during benchmarking. A list such as `--num-conversations 50,100,200`
creates a session-count sweep; its dataset-size fallback uses 200 unless
`--num-dataset-entries` is explicit.

For example, to issue two conversations from a five-row single-turn file:

```bash
aiperf profile --model MODEL --input-file prompts.jsonl --num-conversations 2
```

### Compatibility changes for authored datasets

These validation changes intentionally reject two cases that previously ran
without reporting ignored input:

- Unknown row fields in `single_turn`, `multi_turn` (including nested turns),
  and `random_pool` now cause a load error naming the fields and their source.
  This also applies to inline records. For `single_turn` and `multi_turn`
  Parquet input, unknown fields with non-null values are rejected; the reader
  removes null-valued fields before validation. Remove unused metadata fields
  such as `id` or `category`, or project the source to the format's supported
  fields before loading it.
- Explicit `--no-allow-dataset-wrap` (`synthesis.allow_dataset_wrap: false`)
  is rejected for these three formats before requests are sent, even when the
  requested count fits the file. Their conversations may be reused; remove the
  flag or choose a trace replay format that supports disabling reuse.

There is no warning-only compatibility mode for unknown row fields. Use
`output_length` on a single-turn row or nested multi-turn turn to set its output
token limit. For `random_pool`, use `--osl` for a global output token cap;
`output_length` is not a supported pool-row field. Request-body extensions belong
inside `extra` on a single-turn row or nested multi-turn turn.

## Overview

AIPerf supports these custom dataset types for benchmarking with your own data:

| Dataset Type | Best For | Multi-Turn | Timing Control | Random Sampling |
|-------------|----------|-----------|---------------|-----------------|
| **Single Turn** | Independent single requests | No | Yes | No |
| **Multi Turn** | Conversations with context | Yes | Yes (per turn) | No |
| **Random Pool** | Load testing with variety | No | No | Yes |
| **Mooncake / Bailian / Baseten Trace** | Production trace replay | Yes | Yes | No |

**Single Turn, Multi Turn, and Random Pool support:**
- Client-side batching
- Automatic media handling: local files are converted to base64 format, while remote URLs are sent directly to the API

Trace replay requests are text-only, so client-side batching and media handling do not apply. See [Trace Replay](../benchmark-modes/trace-replay.md) and [Baseten Trace Replay](baseten-trace.md).

---

## Server Setup

Start a vLLM server for testing:

```bash
docker pull vllm/vllm-openai:latest
docker run --gpus all -p 8000:8000 vllm/vllm-openai:latest \
  --model Qwen/Qwen3-0.6B \
  --host 0.0.0.0 --port 8000 &
```

Verify the server is ready:
```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "test"}],
    "max_tokens": 10
  }' | jq
```

---

## Single-Turn Datasets

Each line represents one independent single-turn request.

### When to Use

Use single_turn when you need **deterministic, sequential execution** where requests always run in the exact order they appear in the file:

- **Debugging**: Test specific prompts in a known sequence
- **Regression testing**: Same input file → same output order every time
- **Timing control**: Schedule requests with precise timestamps or delays
- **Predictable testing**: Know exactly which request runs when

**Execution:** Sequential by default (request 1, then 2, then 3, etc.)
**Input:** Single JSONL file only

### Basic Text Example

<!-- aiperf-run-vllm-default-openai-endpoint-server -->
```bash
cat > prompts.jsonl << 'EOF'
{"text": "What is machine learning?"}
{"text": "Explain neural networks."}
{"text": "How does backpropagation work?"}
{"text": "What are transformers?"}
{"text": "Define reinforcement learning."}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file prompts.jsonl \
    --custom-dataset-type single_turn \
    --streaming \
    --url localhost:8000 \
    --concurrency 2 \
    --request-count 10
```
<!-- /aiperf-run-vllm-default-openai-endpoint-server -->

**Output:**
```


                                     NVIDIA AIPerf | LLM Metrics
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃               Metric ┃      avg ┃      min ┃      max ┃      p99 ┃      p90 ┃      p50 ┃      std ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│  Time to First Token │    19.99 │    12.53 │    49.62 │    48.89 │    42.24 │    13.93 │    12.92 │
│                 (ms) │          │          │          │          │          │          │          │
│ Time to Second Token │     3.81 │     2.01 │     8.25 │     7.94 │     5.15 │     3.36 │     1.62 │
│                 (ms) │          │          │          │          │          │          │          │
│ Time to First Output │    19.99 │    12.53 │    49.62 │    48.89 │    42.24 │    13.93 │    12.92 │
│           Token (ms) │          │          │          │          │          │          │          │
│ Request Latency (ms) │ 2,940.39 │ 1,536.67 │ 7,319.35 │ 7,034.86 │ 4,474.42 │ 2,239.67 │ 1,611.04 │
│  Inter Token Latency │     3.52 │     3.47 │     3.64 │     3.63 │     3.56 │     3.50 │     0.05 │
│                 (ms) │          │          │          │          │          │          │          │
│         Output Token │   284.54 │   274.60 │   288.35 │   288.33 │   288.13 │   285.38 │     3.98 │
│  Throughput Per User │          │          │          │          │          │          │          │
│    (tokens/sec/user) │          │          │          │          │          │          │          │
│      Output Sequence │   833.40 │   438.00 │ 2,106.00 │ 2,022.21 │ 1,268.10 │   626.50 │   465.81 │
│      Length (tokens) │          │          │          │          │          │          │          │
│       Input Sequence │     5.00 │     4.00 │     7.00 │     7.00 │     7.00 │     5.00 │     1.10 │
│      Length (tokens) │          │          │          │          │          │          │          │
│         Output Token │   527.06 │      N/A │      N/A │      N/A │      N/A │      N/A │      N/A │
│           Throughput │          │          │          │          │          │          │          │
│         (tokens/sec) │          │          │          │          │          │          │          │
│   Request Throughput │     0.63 │      N/A │      N/A │      N/A │      N/A │      N/A │      N/A │
│       (requests/sec) │          │          │          │          │          │          │          │
│        Request Count │    10.00 │      N/A │      N/A │      N/A │      N/A │      N/A │      N/A │
│           (requests) │          │          │          │          │          │          │          │
└──────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘

CLI Command: aiperf profile --model 'Qwen/Qwen3-0.6B' --endpoint-type 'chat' --input-file
'prompts.jsonl' --custom-dataset-type 'single_turn' --streaming --url 'localhost:8000' --concurrency
2
Benchmark Duration: 15.81 sec
CSV Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/profile_export_aiperf.csv
JSON Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/profile_export_aiperf.json
Log File: artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/logs/aiperf.log
```

### Inline alternative

Same content as `prompts.jsonl`, embedded in the AIPerf YAML config:

```yaml
benchmark:
  model: Qwen/Qwen3-0.6B
  endpoint:
    url: http://localhost:8000
    type: chat
  dataset:
    type: file
    format: single_turn
    records:
      - {text: "What is machine learning?"}
      - {text: "Explain neural networks."}
      - {text: "How does backpropagation work?"}
      - {text: "What are transformers?"}
      - {text: "Define reinforcement learning."}
  phases:
    type: concurrency
    concurrency: 2
    requests: 100
```

See [Inline Datasets](inline-datasets.md) for the full feature reference.

### Per-Request Output Length

Control the maximum output tokens per request using the `output_length` field:

```bash
cat > prompts_with_osl.jsonl << 'EOF'
{"text": "Write a haiku about mountains.", "output_length": 50}
{"text": "Explain quantum computing in detail.", "output_length": 500}
{"text": "What is 2+2?", "output_length": 10}
{"text": "Summarize machine learning."}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file prompts_with_osl.jsonl \
    --custom-dataset-type single_turn \
    --streaming \
    --url localhost:8000 \
    --osl 200 \
    --request-count 10
```

**Precedence:** Per-line `output_length` takes priority over the global `--osl` flag. Lines without `output_length` fall back to `--osl` if set (200 in this example), or let the server decide the output length.

The `output_length` field also works per-turn in multi_turn datasets.

### Per-Request `extra`

Send vendor-specific or sampling parameters per request via the `extra` field. The dict is shallow-merged into the top of the request body at dispatch. Per-line keys win over `--extra-inputs`:

```bash
cat > prompts_with_extra.jsonl << 'EOF'
{"text": "Brainstorm a haiku.", "extra": {"temperature": 1.2, "top_p": 0.9}}
{"text": "Explain quantum computing.", "extra": {"temperature": 0.2, "seed": 42}}
{"text": "Summarize ML.", "extra": {"min_tokens": 50, "ignore_eos": true}}
EOF
```

The `extra` field also works per-turn in multi_turn datasets.

### Per-Request Audio Duration (RTFx)

For ASR/audio-transcription benchmarks (`--endpoint-type audio_transcription`), AIPerf computes the RTFx (Inverse Real-Time Factor) metric from each request's audio duration. Synthetic audio and HuggingFace ASR datasets (e.g. LibriSpeech) report this automatically, but custom audio files have no built-in way to know their duration. Self-report it with the `audio_duration_seconds` field:

```bash
cat > audio_with_duration.jsonl << 'EOF'
{"audios": ["/path/to/call_30s.wav"], "audio_duration_seconds": 30.0}
{"audios": ["/path/to/call_120s.wav"], "audio_duration_seconds": 120.0}
EOF

aiperf profile \
    --model openai/whisper-large-v3 \
    --endpoint-type audio_transcription \
    --input-file audio_with_duration.jsonl \
    --custom-dataset-type single_turn \
    --url localhost:8000 \
    --request-count 2
```

Without `audio_duration_seconds`, RTFx is omitted from the results for these requests. The value is self-reported and unvalidated against the actual audio content; it must be a finite value greater than 0 (`0`, negative, or infinite values are rejected when the dataset is loaded). It must also describe exactly one clip: the transcription endpoint only sends the first clip, so pairing it with more than one clip (several `audios` entries, or one `audios` object with several `contents`) is rejected at load time rather than silently computing RTFx against the wrong duration. Use one JSONL line per clip.

The field is supported in `single_turn` and `multi_turn` datasets. In a `multi_turn` conversation, set it on each turn that carries audio; every turn is dispatched as its own request and reports RTFx against its own duration:

```json
{"session_id": "call_1", "turns": [{"audios": ["/path/to/part1_30s.wav"], "audio_duration_seconds": 30.0}, {"audios": ["/path/to/part2_45s.wav"], "audio_duration_seconds": 45.0}]}
```

The `random_pool` dataset type rejects `audio_duration_seconds` as an unknown row field. Use `single_turn` or `multi_turn` when per-clip durations and RTFx are needed.

### Multiple Messages and Tool Calling in One Request

To send several messages of different roles in one request (for example a system prompt plus a user message), author them as a `raw_messages` array in OpenAI chat format. AIPerf sends the array verbatim as the request's `messages`. On that row, the `text`, `image`, `audio`, and `video` fields must not be set. Tool definitions go in a `raw_tools` array on the same row and are sent as the request's `tools`:

<!-- aiperf-run-vllm-default-openai-endpoint-server -->
```bash
cat > system_and_user.jsonl << 'EOF'
{"raw_messages": [{"role": "system", "content": "Answer in one sentence."}, {"role": "user", "content": "What is machine learning?"}]}
{"raw_messages": [{"role": "system", "content": "Answer in one sentence."}, {"role": "user", "content": "What is a transformer?"}]}
EOF

cat > tool_calling.jsonl << 'EOF'
{"raw_messages": [{"role": "system", "content": "Use tools when needed."}, {"role": "user", "content": "What is the weather in Paris?"}, {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "18C and sunny"}], "raw_tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file system_and_user.jsonl \
    --custom-dataset-type single_turn \
    --streaming \
    --url localhost:8000 \
    --concurrency 2 \
    --request-count 2
```
<!-- /aiperf-run-vllm-default-openai-endpoint-server -->

The tool-calling file runs the same way. Both examples use the OpenAI chat shape, so keep `--endpoint-type chat`: `raw_tools` is sent verbatim as the request's `tools`.

```bash
aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file tool_calling.jsonl \
    --custom-dataset-type single_turn \
    --streaming \
    --url localhost:8000 \
    --concurrency 1 \
    --request-count 1
```

Validation rules, checked when the dataset is loaded:

- `raw_messages` must be a non-empty list, and every entry must have a `role` key whose value is a non-empty string.
- `raw_messages` cannot be combined with `text`, `texts`, `image`, `images`, `audio`, `audios`, `video`, or `videos` on the same row. The endpoint would silently drop that content, so the row is rejected instead. Put the full message array in `raw_messages`.
- `raw_tools` requires `raw_messages` on the same row, and must be a non-empty list when set.

Only chat-style endpoints can send `raw_messages`: `--endpoint-type chat`, `chat_embeddings`, `responses`, and `messages`. The endpoints below build their payloads from `text` or the media fields alone, so a row with `raw_messages` raises an error that names the endpoint and `raw_messages` instead of sending a request without the authored messages. They include `completions`, `embeddings`, the rankings types, `huggingface_generate`, `solido_rag`, the image, video, and audio endpoints, and `template`. Author those as `text`.

`mooncake_trace` uses the shorter keys `messages` and `tools`. `single_turn` rejects an unsupported `messages` field, so author `raw_messages` instead. It does not read `messages` as an alias, because a row with a bare `messages` key would then also match the Mooncake format during automatic format detection.

In a `multi_turn` conversation, each turn accepts `raw_messages` and `raw_tools`. Messages from earlier turns stay in the conversation history sent with later turns:

```json
{"session_id": "chat_1", "turns": [{"raw_messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}]}, {"raw_messages": [{"role": "user", "content": "Tell me more."}]}]}
```

---

## Multi-Turn Datasets

Each entry represents a complete conversation with multiple turns.

### When to Use

Use multi_turn when you need **conversations with context** where each turn builds on previous turns in the conversation:

- **Chat testing**: Test conversational AI that maintains context across turns
- **Realistic interactions**: Simulate real user conversations with follow-up questions
- **Task completion**: Test multi-step tasks that require conversation history

**Execution:** Sequential within each conversation (turn 1, then 2, then 3, etc.), but multiple conversations run concurrently
**Input:** Single JSONL file only

### Basic Conversation

<!-- aiperf-run-vllm-default-openai-endpoint-server -->
```bash
cat > conversations.jsonl << 'EOF'
{"session_id": "chat_1", "turns": [{"text": "What is machine learning?"}, {"text": "Can you give me an example?"}]}
{"session_id": "chat_2", "turns": [{"text": "Explain neural networks."}, {"text": "How do they differ from traditional algorithms?"}, {"text": "Which architecture for image classification?"}]}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file conversations.jsonl \
    --custom-dataset-type multi_turn \
    --streaming \
    --url localhost:8000 \
    --concurrency 2 \
    --request-count 10
```
<!-- /aiperf-run-vllm-default-openai-endpoint-server -->

**Output:**
```
                                     NVIDIA AIPerf | LLM Metrics
┏━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━┓
┃                 Metric ┃      avg ┃      min ┃      max ┃      p99 ┃      p90 ┃      p50 ┃    std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━┩
│    Time to First Token │    23.17 │    11.83 │    56.70 │    55.34 │    43.06 │    18.00 │  13.66 │
│                   (ms) │          │          │          │          │          │          │        │
│   Time to Second Token │     4.77 │     2.29 │    15.41 │    14.65 │     7.73 │     3.44 │   3.74 │
│                   (ms) │          │          │          │          │          │          │        │
│   Time to First Output │    23.17 │    11.83 │    56.70 │    55.34 │    43.06 │    18.00 │  13.66 │
│             Token (ms) │          │          │          │          │          │          │        │
│   Request Latency (ms) │ 2,008.84 │ 1,348.13 │ 3,045.04 │ 3,007.53 │ 2,669.92 │ 2,082.32 │ 572.34 │
│    Inter Token Latency │     3.50 │     3.13 │     3.67 │     3.67 │     3.62 │     3.52 │   0.14 │
│                   (ms) │          │          │          │          │          │          │        │
│           Output Token │   286.03 │   272.35 │   319.58 │   316.89 │   292.60 │   283.77 │  12.33 │
│    Throughput Per User │          │          │          │          │          │          │        │
│      (tokens/sec/user) │          │          │          │          │          │          │        │
│ Output Sequence Length │   565.60 │   380.00 │   838.00 │   826.57 │   723.70 │   581.50 │ 150.96 │
│               (tokens) │          │          │          │          │          │          │        │
│  Input Sequence Length │   379.80 │     5.00 │ 1,331.00 │ 1,287.80 │   899.00 │   203.00 │ 438.88 │
│               (tokens) │          │          │          │          │          │          │        │
│           Output Token │   533.83 │      N/A │      N/A │      N/A │      N/A │      N/A │    N/A │
│             Throughput │          │          │          │          │          │          │        │
│           (tokens/sec) │          │          │          │          │          │          │        │
│     Request Throughput │     0.94 │      N/A │      N/A │      N/A │      N/A │      N/A │    N/A │
│         (requests/sec) │          │          │          │          │          │          │        │
│          Request Count │    10.00 │      N/A │      N/A │      N/A │      N/A │      N/A │    N/A │
│             (requests) │          │          │          │          │          │          │        │
└────────────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┴────────┘

CLI Command: aiperf profile --model 'Qwen/Qwen3-0.6B' --endpoint-type 'chat' --input-file
'conversations.jsonl' --custom-dataset-type 'multi_turn' --streaming --url 'localhost:8000'
--concurrency 2
Benchmark Duration: 10.60 sec
CSV Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/profile_export_aiperf.csv
JSON Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/profile_export_aiperf.json
Log File: artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency2/logs/aiperf.log
```

**Key Points:**
- Each turn includes full conversation history
- Turns execute sequentially within each conversation
- Multiple conversations run concurrently (up to `--concurrency`)
- Each turn supports `output_length`, `audio_duration_seconds`, and `extra` (same semantics as single_turn — vendor extras shallow-merged into the top of the wire body, latest turn wins for chat-style endpoints; see [Per-Request Audio Duration](#per-request-audio-duration-rtfx))

### Inline alternative

```yaml
benchmark:
  model: Qwen/Qwen3-0.6B
  endpoint:
    url: http://localhost:8000
    type: chat
  dataset:
    type: file
    format: multi_turn
    records:
      - session_id: chat_1
        turns:
          - {text: "What is machine learning?"}
          - {text: "Can you give me an example?"}
      - session_id: chat_2
        turns:
          - {text: "Explain neural networks."}
          - {text: "How do they differ from traditional algorithms?"}
          - {text: "Which architecture for image classification?"}
  phases:
    type: concurrency
    concurrency: 2
    requests: 100
```

### Persistent System Prompt

To apply a system prompt to every turn of a conversation, author it as a leading turn with `"role": "system"`. AIPerf lifts that turn into the conversation-level system message, so it is prepended to every turn's request rather than dispatched as its own (user-less) request:

<!-- aiperf-run-vllm-default-openai-endpoint-server -->
```bash
cat > system_prompt.jsonl << 'EOF'
{"session_id": "chat_1", "turns": [{"role": "system", "text": "You are a terse assistant. Answer in one sentence."}, {"text": "What is machine learning?"}, {"text": "Give me an example."}]}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file system_prompt.jsonl \
    --custom-dataset-type multi_turn \
    --streaming \
    --url localhost:8000 \
    --concurrency 2 \
    --request-count 10
```
<!-- /aiperf-run-vllm-default-openai-endpoint-server -->

**Behavior:**
- The system prompt persists across all turns and is not counted as a turn (the example above runs 2 turns, not 3).
- Only a **leading**, **text-only** system turn is hoisted. A `system` turn that appears mid-conversation, one that carries image/audio/video media, or one that sets dispatch-time fields (`timestamp`, `delay`, `output_length`, `extra`) stays a normal turn.
- Hoisting only takes effect on endpoints that send a system message (`chat`, `responses`, `messages`, `chat_embeddings`). On other endpoints (e.g. `completions`) the leading system turn is left in place, so it is dispatched as a normal turn rather than being silently dropped.
- The same form works in the inline `records` config.

---

## Random Pool Datasets

Randomly sample from one or more data pools for varied request patterns.

### When to Use

Use random_pool when you need **random sampling with replacement** for unpredictable, varied request patterns:

- **Load testing**: Generate diverse request patterns with variety
- **Production simulation**: Model real-world workloads where requests vary
- **Stress testing**: Test system behavior under mixed input patterns
- **Multiple data sources**: Combine files from a directory (each file becomes a pool)

**Execution:** Random sampling with replacement (same entry can be selected multiple times)
**Input:** Single JSONL file OR directory of multiple JSONL files
**Note:** Does NOT support timing control or multi-turn conversations

### Basic Single-File Sampling

<!-- aiperf-run-vllm-default-openai-endpoint-server weight=250 -->
```bash
cat > pool.jsonl << 'EOF'
{"text": "What is machine learning?"}
{"text": "Explain neural networks."}
{"text": "How does backpropagation work?"}
{"text": "What are transformers?"}
{"text": "Define reinforcement learning."}
{"text": "What is transfer learning?"}
{"text": "Explain gradient descent."}
{"text": "What are GANs?"}
EOF

aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --input-file pool.jsonl \
    --custom-dataset-type random_pool \
    --num-conversations 50 \
    --streaming \
    --concurrency 4 \
    --random-seed 42 \
    --url localhost:8000
```
<!-- /aiperf-run-vllm-default-openai-endpoint-server -->

**Output:**
```
                                     NVIDIA AIPerf | LLM Metrics
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃              Metric ┃      avg ┃      min ┃       max ┃      p99 ┃      p90 ┃      p50 ┃      std ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│ Time to First Token │    17.73 │    12.25 │     53.21 │    53.17 │    19.85 │    14.63 │     9.90 │
│                (ms) │          │          │           │          │          │          │          │
│      Time to Second │     3.73 │     2.20 │     10.38 │     7.68 │     4.08 │     3.66 │     1.10 │
│          Token (ms) │          │          │           │          │          │          │          │
│       Time to First │    17.73 │    12.25 │     53.21 │    53.17 │    19.85 │    14.63 │     9.90 │
│   Output Token (ms) │          │          │           │          │          │          │          │
│     Request Latency │ 3,321.54 │ 1,356.57 │ 10,393.82 │ 9,063.81 │ 5,372.92 │ 2,917.73 │ 1,644.46 │
│                (ms) │          │          │           │          │          │          │          │
│ Inter Token Latency │     3.81 │     3.53 │      4.17 │     4.15 │     3.97 │     3.79 │     0.12 │
│                (ms) │          │          │           │          │          │          │          │
│        Output Token │   262.66 │   239.55 │    283.24 │   279.36 │   270.36 │   264.13 │     8.25 │
│ Throughput Per User │          │          │           │          │          │          │          │
│   (tokens/sec/user) │          │          │           │          │          │          │          │
│     Output Sequence │   861.02 │   369.00 │  2,615.00 │ 2,255.83 │ 1,306.40 │   766.00 │   404.28 │
│     Length (tokens) │          │          │           │          │          │          │          │
│      Input Sequence │     5.00 │     4.00 │      7.00 │     7.00 │     6.10 │     5.00 │     0.96 │
│     Length (tokens) │          │          │           │          │          │          │          │
│        Output Token │ 1,007.36 │      N/A │       N/A │      N/A │      N/A │      N/A │      N/A │
│          Throughput │          │          │           │          │          │          │          │
│        (tokens/sec) │          │          │           │          │          │          │          │
│  Request Throughput │     1.17 │      N/A │       N/A │      N/A │      N/A │      N/A │      N/A │
│      (requests/sec) │          │          │           │          │          │          │          │
│       Request Count │    50.00 │      N/A │       N/A │      N/A │      N/A │      N/A │      N/A │
│          (requests) │          │          │           │          │          │          │          │
└─────────────────────┴──────────┴──────────┴───────────┴──────────┴──────────┴──────────┴──────────┘

CLI Command: aiperf profile --model 'Qwen/Qwen3-0.6B' --endpoint-type 'chat' --input-file
'pool.jsonl' --custom-dataset-type 'random_pool' --num-conversations 50 --streaming --concurrency 4
--random-seed 42 --url 'localhost:8000'
Benchmark Duration: 42.74 sec
CSV Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency4/profile_export_aiperf.csv
JSON Export:
artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency4/profile_export_aiperf.json
Log File: artifacts/Qwen_Qwen3-0.6B-openai-chat-concurrency4/logs/aiperf.log
```

**Behavior:**
- Randomly samples 50 requests from 8-entry pool
- Sampling with replacement (entries can repeat)
- Use `--random-seed` for reproducibility

### Multimodal batch sizes

For multimodal workloads, `random_pool` supports per-modality batch-size flags that control how many items are packed into each request:

| Flag | Field | Default | Notes |
|---|---|---|---|
| `--prompt-batch-size N` | `prompt_batch_size` | 1 | Text items per request. Set to `0` to disable text inputs entirely. |
| `--image-batch-size N` | `image_batch_size` | 1 | Images per request. Set to `0` to disable image inputs. |
| `--audio-batch-size N` | `audio_batch_size` | 1 | Audio items per request. Set to `0` to disable audio inputs. |
| `--video-batch-size N` | `video_batch_size` | 1 | Video items per request. Set to `0` to disable video inputs. |

Setting a batch size to `0` for a modality that is absent from the pool is a no-op: it neither suppresses anything nor counts as batching, so `--image-batch-size 0` against a single-file text-only pool leaves that pool sampled normally. A configuration where *every* modality is either absent from the pool or set to `0` produces empty requests and is rejected, since there is nothing left to send. Directory input rejects any batch size other than `1` regardless of which modalities are present, because pool contents are not known at config time -- see below.

These flags are only valid with `format: random_pool` (set via `--custom-dataset-type random_pool` on the CLI, or `format: random_pool` directly in a YAML dataset config -- either selects the same format). Using them with other file dataset formats (e.g. `mooncake_trace`) is an error.

Batch sizes other than 1 are also rejected outright whenever batching would discard pool identity: (1) multiple separately named pools -- directory input (multiple files, e.g. `queries.jsonl` / `passages.jsonl`) or inline YAML `records:` with multiple top-level keys (e.g. `records: {queries: [...], passages: [...]}`) both flatten into one anonymous pool per modality, discarding the names that name-sensitive endpoints (e.g. rankings) depend on; (2) a single pool whose entries embed named `Text`/`Image`/`Audio`/`Video` objects, or `Image` objects carrying `uuids` (vLLM cache-reuse IDs) -- reachable from a single file or a single-key inline `records:` list, not just directory input. Batch sizes only apply to a single unnamed pool with unnamed entries.

The directory case is caught up front, before the benchmark starts. The remaining shapes are only visible once the pool has been parsed, so they surface when the dataset is built.

Batching does not preserve per-entry associations across modalities. If a pool entry pairs a specific text with a specific image, a batch size > 1 flattens each modality into an independent pool and samples from them separately, so the original text-image pairing is not preserved in the resulting request. Use `single_turn` instead of `random_pool` if exact pairing must be preserved.

The `pool.jsonl` file above is text-only, so `--image-batch-size` would have no images to sample. A multimodal `random_pool` needs an `image` field in the pool entries:

```bash
cat > multimodal_pool.jsonl << 'EOF'
{"text": "Describe what you see in this image.", "image": "https://example.com/img1.png"}
{"text": "What objects are visible here?", "image": "https://example.com/img2.png"}
{"text": "Summarize the scene.", "image": "https://example.com/img3.png"}
EOF

aiperf profile \
    --model Qwen/Qwen3-VL-7B \
    --endpoint-type chat \
    --input-file multimodal_pool.jsonl \
    --custom-dataset-type random_pool \
    --image-batch-size 2 \
    --num-conversations 50 \
    --streaming \
    --concurrency 4 \
    --url localhost:8000
```

### Inline alternative (multi-pool)

```yaml
benchmark:
  model: Qwen/Qwen3-0.6B
  endpoint:
    url: http://localhost:8000
    type: chat
  dataset:
    type: file
    format: random_pool
    sampling: random
    records:
      queries:
        - {text: "What is your refund policy?", type: random_pool}
        - {text: "How do I reset my password?", type: random_pool}
      passages:
        - {text: "Refunds are processed within 5 business days.", type: random_pool}
        - {text: "Click 'Forgot password' on the login page.", type: random_pool}
  phases:
    type: concurrency
    concurrency: 2
    requests: 50
```

---

## Adding a System Prompt

`--system-prompt` and `--system-prompt-file` attach a fixed system message to every
conversation. Unlike `--shared-system-prompt-length`, which generates synthetic filler of a
target token length, these take the **exact text** — so prefix-cache hit rates and TTFT
reflect the system prompt your deployment actually sends.

They work with synthetic, public, and structured file-based datasets. The one exclusion is
datasets that author their own request payloads — see the note at the end of this section.

```bash
# Inline, for short prompts
aiperf profile -m Qwen/Qwen3-0.6B --url http://localhost:8000 \
    --input-file ./data.jsonl \
    --system-prompt "You are a terse assistant."

# From a file, for real production prompts
aiperf profile -m Qwen/Qwen3-0.6B --url http://localhost:8000 \
    --input-file ./data.jsonl \
    --system-prompt-file ./prod_system.txt
```

Or in YAML:

```yaml
dataset:
  type: file
  path: ./data.jsonl
  system_prompt_file: ./prod_system.txt
```

Behavior worth knowing:

- **Tokens are additive.** With `--isl 1000` and a 350-token system prompt, the request
  carries roughly 1350 tokens: `--isl` continues to size the generated user prompt only.
- **A dataset's own system message is kept.** If the dataset already authors one, your text
  is prepended to it, separated by a blank line, and both are sent as a single system
  message. Repeated system roles are mishandled by many OpenAI-compatible servers.
- **The file is read once at startup**, so a missing or unreadable path fails immediately
  rather than mid-benchmark. Paths containing a symlinked component are rejected — note that
  on macOS this includes anything under `/tmp` or `$TMPDIR`, since `/var` is itself a symlink.
- **Supported on `chat`, `responses`, `messages`, and `chat_embeddings`.** Endpoints with no
  system role (`completions`, `embeddings`, the rankings endpoints) reject the option at
  startup rather than silently dropping it.
- **Not supported on datasets that author their own request payloads** — `raw_payload`,
  `inputs_json`, and `mooncake_trace` in payload mode. Those payloads are sent to the server
  byte-for-byte, bypassing the formatting step that puts the system message on the wire, so
  the prompt would be silently dropped. AIPerf rejects the combination at startup. Either
  author the system message directly into the trace payloads, or use a dataset type that
  produces structured turns (`single_turn`, `multi_turn`, `dag_jsonl`).
- **Mutually exclusive** with `--shared-system-prompt-length` and with
  `--num-prefix-prompts`/`--prefix-prompt-length`, all of which fill the same slot. Setting
  two of them is rejected at startup rather than one taking precedence, so a misconfigured
  run fails before sending any requests. It does combine with
  `--user-context-prompt-length` for a two-tier shared/per-session structure.

> **Note:** `--num-prefix-prompts` and `--prefix-prompt-length` apply only to synthetic
> datasets, and AIPerf rejects them at startup when combined with `--input-file` or
> `--public-dataset` rather than ignoring them. `--system-prompt` has no such restriction.
>
> The same rule now covers every synthetic-generation flag: the media *shape* options
> (`--image-width-mean`/`--image-height-mean`/`--image-format`, `--audio-length-mean`,
> `--audio-format`, `--audio-sample-rates`, the `--video-*` family) and the
> `--rankings-*` options. A file or public dataset supplies its own media and passages,
> so these previously did nothing at all; they are now an error. The per-modality
> batch-size flags remain supported with `--custom-dataset-type random_pool`, where they
> control how many items are packed per request -- but only when `--input-file` points
> at a single random-pool file, not a directory: a directory forms a separately named
> pool per file, and batching across pools has no defined meaning.

---

## Related

- [Multi-Turn Conversations](multi-turn.md) - Multi-turn conversation benchmarking
- [Conversation Context Mode](../reference/conversation-context-mode.md) - How conversation history accumulates in multi-turn
