---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Multi-URL Load Balancing
---
# Multi-URL Load Balancing

AIPerf distributes benchmark sessions across multiple inference server instances.
Use this to benchmark horizontally scaled servers or multiple inference containers
on a single node.

## Usage

Repeat `--url` to supply endpoints in selection order. For example, with two
OpenAI-compatible servers already listening on **distinct local ports**:

```bash
aiperf profile --model mock-model \
    --url http://127.0.0.1:8000 \
    --url http://127.0.0.1:8001 \
    --url-strategy round_robin \
    --endpoint-type chat --streaming --tokenizer builtin \
    --request-rate 20 --request-count 10 --concurrency 1 --workers-max 1 \
    --isl 8 --isl-stddev 0 --osl 4 --osl-stddev 0 --random-seed 42 \
    --export-level raw --artifact-dir artifacts/multi-url \
    --no-gpu-telemetry --no-server-metrics --no-auto-plot --ui none
```

The `builtin` tokenizer makes this local smoke test independent of Hugging Face
access; use the model's actual tokenizer for representative inference benchmarks.
The server must serve the supplied model name.

### Local mock setup

If the `aiperf-mock-server` binary is available, start these in two separate terminals before
running the command above:

```bash
# Terminal 1
aiperf-mock-server --host 127.0.0.1 --port 8000 --fast --no-tokenizer
```

```bash
# Terminal 2
aiperf-mock-server --host 127.0.0.1 --port 8001 --fast --no-tokenizer
```

Stop both mock processes with Ctrl-C afterward. With ten successful single-turn
requests and one worker, each listener receives five requests, alternating between
ports 8000 and 8001. Repeating the *same* URL only checks list acceptance; it does
not demonstrate distribution across servers. Raw request records are written to
`artifacts/multi-url/profile_export_raw.jsonl`; check that all ten records have
`error: null`.

Other equivalent list forms are accepted:

```bash
# Substitute either form for the two --url flags above:
--url http://127.0.0.1:8000 http://127.0.0.1:8001
--url http://127.0.0.1:8000,http://127.0.0.1:8001
```

## URL Selection Strategy

| Strategy | Description |
|----------|-------------|
| `round_robin` (default) | Each worker cycles through URLs for new sessions in list order, wrapping at the end |

URL selection is made when a session starts, not fixed once per worker. With one
worker, single-turn sessions alternate across URLs; all continuation turns of a
multi-turn session stay on its selected endpoint. Each native worker advances its
own URL cursor independently, so multiple workers do not guarantee a globally
alternating selection order. Consequently, equal session counts do not imply
equal request counts when sessions have different numbers of turns. Concurrent
requests may arrive or finish out of selection order.

## CLI Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--url`, `-u`, `--endpoint-url` | list | `http://127.0.0.1:8000` | Repeatable, multi-token, or comma-separated base URLs |
| `--url-strategy` | enum | `round_robin` | Strategy for selecting URLs for new sessions |

The endpoint path is appended based on `--endpoint-type`; the example sends to
`/v1/chat/completions` on both listeners. Single-URL use is unchanged.

## Behavior Notes

- **Server metrics**: When collection is enabled, the scrape list includes all
  configured endpoint URLs and any explicit server-metrics URLs, de-duplicated
  after normalization. The local smoke example disables collection with
  `--no-server-metrics`.
