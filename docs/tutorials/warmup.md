---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Warmup Phase Configuration
---

# Warmup Phase Configuration

The warmup phase runs before your actual benchmark to prepare the system for steady-state measurement. This guide explains when and how to configure warmup for accurate benchmarking results.

## Why Use Warmup?

When benchmarking starts, several "cold-start" effects can pollute your measurements:

```
Without warmup:                          With warmup:

Latency                                  Latency
   ▲                                        ▲
   │ ▓▓                                     │              Profiling starts
   │ ▓▓▓    ← Cold-start spikes             │              after system is warm
   │ ▓▓▓▓▓    pollute results               │                    │
   │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓                  │  Warmup    ▼  ▓▓▓▓▓▓▓▓▓▓▓▓▓
   │ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓               │  ▓▓▓▓▓▓▓▓▓▓▓  ▓▓▓▓▓▓▓▓▓▓▓▓▓
   └─────────────────────────────▶          └──────────────────────────────▶
                              Time                                       Time
```

**Cold-start effects include:**

| Effect | Cause | Impact |
|--------|-------|--------|
| **JIT compilation** | Python/PyTorch compiling code paths | Higher initial latency |
| **KV cache allocation** | Server allocating GPU memory | Memory pressure, timeouts |
| **Connection establishment** | New TCP/TLS handshakes for HTTP connections | Network latency spikes |
| **CUDA kernel compilation** | First-run kernel JIT | GPU stalls |
| **Model loading** | Lazy weight loading on first inference | Extreme latency outliers |

## Quick Start

Add warmup with a simple request count:

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --request-rate 10 \
    --warmup-request-count 50 \
    --request-count 500
```

**Sample Output (Successful Run):**
```
INFO     Starting AIPerf System
INFO     Using Request_Rate strategy
INFO     AIPerf System is WARMING UP

Warming Up: 50/50 |████████████████████████| 100% [00:05<00:00]

INFO     Warmup completed, starting profiling phase
INFO     AIPerf System is PROFILING

Profiling: 500/500 |████████████████████████| 100% [00:50<00:00]

INFO     Benchmark completed successfully
INFO     Results saved to: artifacts/your-model-chat-rate10/

JSON Export: artifacts/your-model-chat-rate10/profile_export_aiperf.json
```

This sends 50 warmup requests before the 500 profiling requests begin. Warmup metrics are discarded.

## Separate Warmup and Profiling Conversation Pools

By default, warmup and profiling share the same dataset sampler. A conversation
used during warmup can be selected again during profiling, including when the
sampler wraps. This can be desirable when measuring a warmed prefix cache.

For synthetic datasets, `--warmup-dataset-entries N` reserves the first N generated
conversations for warmup and leaves the rest for profiling. Each pool uses the
configured sampling strategy independently, so even random sampling or repeated
passes cannot select a warmup conversation during profiling. Warmup draws do not
advance the profiling sampler's random state.

```bash
aiperf profile --model meta-llama/Llama-3.1-8B-Instruct \
    --url http://localhost:8000 --endpoint-type chat \
    --concurrency 160 --warmup-request-count 160 --request-count 320 \
    --num-dataset-entries 480 --warmup-dataset-entries 160 \
    --dataset-sampling-strategy shuffle --random-seed 42 \
    --export-outputs-json
```

The total pool has 480 conversations: 160 reserved for warmup and 320 for profiling.
`--num-dataset-entries` still specifies the total generated count; AIPerf does not
silently increase it. Each pool may repeat internally when its phase sends more
sessions than the pool contains. Request counts count turns, whereas pool sizes
count whole conversations, including all turns in a multi-turn conversation.
With `sessions: all`, a phase visits only its own pool.

The equivalent YAML dataset block is:

```yaml
dataset:
  type: synthetic
  entries: 480
  warmup_entries: 160
  sampling: shuffle
```

A warmup phase is required, and N must be smaller than the loaded conversation
count so profiling has at least one conversation. Zero restores shared sampling,
including as a CLI override of `warmup_entries` in a YAML config. File/public
datasets, scenarios, fixed schedules, agentic replay, and accuracy benchmarking
(`--accuracy-benchmark`) are not supported by this option. Accuracy mode loads
benchmark problems rather than synthetic conversations; its answer ordering cannot
be partitioned by this option. Set `--warmup-dataset-entries 0` to use shared
sampling with accuracy mode. Multiple warmup phases share the warmup pool; multiple
profiling phases share the profiling pool. Seamless phase transitions keep separate
samplers.

Multi-run trials keep the reservation even when the default
`disable_warmup_after_first` policy skips warmup on trials 2..N. Every trial
continues excluding its reserved entries; skipping warmup does not put them back
in the profiling pool. Normal per-trial seed settings still control regenerated
content. Convergence-based trials use the same policy. The authored workload and initial plan must still declare warmup;
subsequent per-trial `run_config.json` files can omit the warmup phase while
retaining `warmup_entries`.

Kubernetes sweep children retain the same boundary. The operator recognizes a
later trial through its existing sweep owner reference and trial labels, and
carries that provenance through child validation and deployment conversion.
There is no workload flag to bypass warmup validation: standalone jobs, the first
trial, and authored configurations still require warmup. Pool-size and supported-
mode checks remain in force for every child.

This isolates **conversation identities**, not arbitrary shared prefixes. Common
system messages, configured prefix prompts, or identical generated content can
still hit the server's cache. No cache is flushed and no request text is changed.
Use [cache busting](../reference/cache-bust.md) when payload-level isolation is required.
The existing `warmup_isolation_*` cache-bust targets change payloads instead of
partitioning the dataset.

For a reproducible audit, retain the resolved configuration, `inputs.json`, and
`outputs.json`. The output artifact's `warmup` and `data` arrays contain actual
`conversation_id` selections; their ID sets must be disjoint when this option is
enabled. Within-phase repetitions remain visible rather than being deduplicated
from the results.

### Measuring prefix-cache hit rate with disjoint pools

Disjoint pools prevent profiling from selecting the same conversation identities
as warmup. They do not make profiling prompts physically cold: a common system
message, `prefix_prompts.shared_system_length`, or another shared prefix can
still reuse KV populated during warmup. AIPerf does not flush the server cache
or track which phase originally populated a cached prefix.

AIPerf excludes warmup records from profiling summaries, so the run-aggregate
`Overall Usage Prompt Cache Read %` — token-volume-weighted total cache-read
tokens over total prompt tokens — is the cache-read rate observed by profiling
requests. It can include reuse from warmup as well as from earlier profiling
requests or other traffic using the same cache. Filtering out warmup records
does not remove that cache state. The
per-request `Usage Prompt Cache Read Tokens` metric shows the distribution,
and servers that make hits first-class (DeepSeek's hit/miss split) also report
`Usage Prompt Cache Miss Tokens`.

| Metric | Answers |
| --- | --- |
| `Overall Usage Prompt Cache Read %` | What share of profiling input tokens came from cache |
| `Usage Prompt Cache Read Tokens` | Which requests were served from cache, and by how much |
| `Usage Prompt Cache Write Tokens` | How many tokens the profiling pool inserted (server-reported writes) |

Reads and writes require a server that reports them: vLLM chat needs
`--enable-prompt-tokens-details`, SGLang needs `--enable-cache-report`, and
several vendors expose them by default — see the
[Vendor Usage Field Reference](../reference/vendor-usage-fields.md) for the
per-vendor fields and opt-in flags.

For the opposite measurement — how much a warmed cache is reused — keep the
pools shared by omitting `--warmup-dataset-entries`, so profiling can replay
warmup conversations.

## Warmup Trigger Options

You can trigger warmup with **count-based** or **duration-based** stopping:

### Count-Based Warmup

```bash
# Stop after 100 warmup requests
--warmup-request-count 100

# OR stop after 20 sessions complete (for multi-turn)
--num-warmup-sessions 20
```

### Duration-Based Warmup

```bash
# Run warmup for 30 seconds
--warmup-duration 30
```

### Combined (First One Wins)

```bash
# Warmup stops when EITHER condition is met
--warmup-duration 60 \
--warmup-request-count 200
```

## Warmup-Specific Load Settings

By default, warmup inherits your profiling settings. Override them for different warmup behavior:

### Different Concurrency

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --concurrency 100 \
    --warmup-concurrency 20 \
    --warmup-request-count 50 \
    --request-count 500
```

**Sample Output (Successful Run):**
```
INFO     Starting AIPerf System
INFO     AIPerf System is WARMING UP
INFO     Warmup concurrency: 20 (profiling will use: 100)

Warming Up: 50/50 |████████████████████████| 100% [00:12<00:00]

INFO     Warmup completed, starting profiling phase
INFO     AIPerf System is PROFILING

Profiling: 500/500 |████████████████████████| 100% [01:15<00:00]

INFO     Benchmark completed successfully
INFO     Results saved to: artifacts/your-model-chat-concurrency100/

JSON Export: artifacts/your-model-chat-concurrency100/profile_export_aiperf.json
```

Warmup runs at 20 concurrent requests, then profiling runs at 100.

### Different Request Rate

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --request-rate 50 \
    --warmup-request-rate 10 \
    --warmup-duration 30 \
    --benchmark-duration 120
```

**Sample Output (Successful Run):**
```
INFO     Starting AIPerf System
INFO     AIPerf System is WARMING UP
INFO     Warmup rate: 10.0 req/s (profiling will use: 50.0 req/s)

Warming Up: [00:30] - Running for 30 seconds...

INFO     Warmup completed, starting profiling phase
INFO     AIPerf System is PROFILING

Profiling: [02:00] - Running for 120 seconds...

INFO     Benchmark completed successfully
INFO     Results saved to: artifacts/your-model-chat-rate50/

JSON Export: artifacts/your-model-chat-rate50/profile_export_aiperf.json
```

Warmup sends at 10 QPS, then profiling runs at 50 QPS.

### Different Arrival Pattern

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --request-rate 20 \
    --arrival-pattern gamma \
    --arrival-smoothness 2.0 \
    --warmup-arrival-pattern constant \
    --warmup-duration 30 \
    --benchmark-duration 120
```

**Sample Output (Successful Run):**
```
INFO     Starting AIPerf System
INFO     AIPerf System is WARMING UP
INFO     Warmup pattern: constant (profiling will use: gamma with smoothness 2.0)

Warming Up: [00:30] - Running for 30 seconds...

INFO     Warmup completed, starting profiling phase
INFO     AIPerf System is PROFILING

Profiling: [02:00] - Running for 120 seconds...

INFO     Benchmark completed successfully
INFO     Results saved to: artifacts/your-model-chat-rate20/

JSON Export: artifacts/your-model-chat-rate20/profile_export_aiperf.json
```

Warmup uses predictable constant arrivals; profiling uses gamma arrivals with reduced variance (smoothness > 1 = smoother than Poisson).

## Warmup with Ramping

Warmup can include its own gradual ramp-up:

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --concurrency 100 \
    --concurrency-ramp-duration 30 \
    --warmup-concurrency 50 \
    --warmup-concurrency-ramp-duration 10 \
    --warmup-request-count 200 \
    --benchmark-duration 120
```

**Sample Output (Successful Run):**
```
INFO     Starting AIPerf System
INFO     AIPerf System is WARMING UP
INFO     Warmup ramping from 1 to 50 over 10 seconds

Warming Up: 200/200 |████████████████████████| 100% [00:15<00:00]

INFO     Warmup completed, starting profiling phase
INFO     AIPerf System is PROFILING
INFO     Profiling ramping from 1 to 100 over 30 seconds

Profiling: [02:00] - Running for 120 seconds...

INFO     Benchmark completed successfully
INFO     Results saved to: artifacts/your-model-chat-concurrency100/

JSON Export: artifacts/your-model-chat-concurrency100/profile_export_aiperf.json
```

**Timeline:**

```
    Warmup Phase (ramps 1→50 over 10s)     Profiling Phase (ramps 1→100 over 30s)
    ─────────────────────────────────────  ──────────────────────────────────────────
                   ●━━━━━━ 50                                              ●━━━━━━ 100
              ●────┘                                                  ●────┘
         ●────┘                                                  ●────┘
    ●────┘                                                  ●────┘
    └──────────┬────────────────────────┬──────────────────────────────────────────▶
              10s                    Warmup ends              30s                Time
                                   (wait for responses)
```

## Grace Period

By default, AIPerf waits indefinitely for all warmup responses before starting profiling. When using duration-based warmup (`--warmup-duration`), you can limit this wait:

```bash
# Wait max 10 seconds for stragglers after warmup requests sent
--warmup-grace-period 10
```

This prevents slow warmup responses from delaying the profiling phase indefinitely.

## Multi-Turn Warmup

For multi-turn benchmarks, warmup by session count ensures complete conversations:

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --session-turns-mean 5 \
    --num-warmup-sessions 10 \
    --request-count 500
```

This completes 10 full conversations (each ~5 turns) before profiling begins.

## Prefill Concurrency Warmup

When using [prefill concurrency](./prefill-concurrency.md) to limit simultaneous prefill operations, you can configure warmup separately:

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --concurrency 50 \
    --prefill-concurrency 5 \
    --warmup-concurrency 20 \
    --warmup-prefill-concurrency 2 \
    --warmup-request-count 50 \
    --benchmark-duration 120
```

Warmup runs with lower limits (20 concurrent, 2 prefill), then profiling uses full limits.

With a config file that declares a warmup phase with its own `requestConcurrency`, a mirrored `--prefill-concurrency` is not applied to that warmup, so the file's prefill setting is kept. Pass `--warmup-prefill-concurrency` to set warmup prefill explicitly; it is validated against the warmup's request cap.

## Request Concurrency Warmup

`--warmup-request-concurrency` caps total in-flight requests during the warmup phase, counting sub-agent forks, independently of `--request-concurrency` on profiling:

```bash
aiperf profile \
    --model your-model \
    --url localhost:8000 \
    --endpoint-type chat \
    --request-concurrency 32 \
    --warmup-request-concurrency 8 \
    --warmup-request-count 50
```

Under `--scenario` with `agentic_replay` timing, the auto-synthesized cache warmup takes its cap from `--warmup-request-concurrency` (falling back to `--request-concurrency`). It still primes one trajectory per profiling concurrency lane; only the number in flight at once changes. If the warmup prefill cap is mirrored from `--prefill-concurrency`, it is clamped to the warmup request cap.

`--warmup-request-concurrency` is an error on a run with neither a warmup trigger nor agentic replay, since there would be no warmup to apply it to.

## Examples

### Minimal Warmup

Just warm up connections and caches:

```bash
aiperf profile \
    --model Qwen/Qwen2.5-7B-Instruct \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --concurrency 50 \
    --warmup-request-count 20 \
    --request-count 500
```

### Production-Like Warmup

Simulate gradual traffic increase:

```bash
aiperf profile \
    --model Qwen/Qwen2.5-7B-Instruct \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --request-rate 100 \
    --concurrency 200 \
    --concurrency-ramp-duration 60 \
    --warmup-request-rate 20 \
    --warmup-concurrency 50 \
    --warmup-concurrency-ramp-duration 15 \
    --warmup-duration 30 \
    --benchmark-duration 300
```

### Long-Context Warmup

For long prompts, use lower warmup concurrency to avoid OOM:

```bash
aiperf profile \
    --model Qwen/Qwen2.5-7B-Instruct \
    --url localhost:8000 \
    --endpoint-type chat \
    --streaming \
    --synthetic-input-tokens-mean 32000 \
    --output-tokens-mean 500 \
    --concurrency 20 \
    --prefill-concurrency 3 \
    --warmup-concurrency 5 \
    --warmup-prefill-concurrency 1 \
    --warmup-request-count 10 \
    --benchmark-duration 120
```

## CLI Reference

### Stop Conditions (at least one required for warmup)

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--warmup-request-count` | int | None | Stop warmup after this many requests |
| `--num-warmup-sessions` | int | None | Stop warmup after this many sessions complete |
| `--warmup-duration` | float | None | Stop warmup after this many seconds |

### Load Settings (inherit from profiling if not set)

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--warmup-concurrency` | int | `--concurrency` | Session concurrency during warmup |
| `--warmup-prefill-concurrency` | int | `--prefill-concurrency` | Prefill concurrency during warmup |
| `--warmup-request-rate` | float | `--request-rate` | Request rate during warmup |
| `--warmup-arrival-pattern` | str | `--arrival-pattern` | Arrival pattern during warmup |
| `--warmup-request-concurrency` | int | `--request-concurrency` (only when given on the CLI) | Total in-flight request cap during warmup, roots and sub-agent forks. A warmup phase declared in a config file keeps its own `request_concurrency` |

### Ramping (inherit from profiling if not set)

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--warmup-concurrency-ramp-duration` | float | `--concurrency-ramp-duration` | Ramp duration for warmup concurrency |
| `--warmup-prefill-concurrency-ramp-duration` | float | `--prefill-concurrency-ramp-duration` | Ramp duration for warmup prefill |
| `--warmup-request-rate-ramp-duration` | float | `--request-rate-ramp-duration` | Ramp duration for warmup rate |

### Other

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--warmup-grace-period` | float | ∞ | Max seconds to wait for warmup responses after stop condition. Requires `--warmup-duration`. |

## Troubleshooting

| Issue | Cause | Solution |
|-------|-------|----------|
| Warmup takes too long | Grace period waiting for slow responses | Set `--warmup-grace-period` |
| Cold-start still visible | Insufficient warmup | Increase `--warmup-request-count` or `--warmup-duration` |
| OOM during warmup | Warmup concurrency too high | Lower `--warmup-concurrency` and `--warmup-prefill-concurrency` |
| Warmup not running | No warmup trigger set | Add `--warmup-request-count`, `--num-warmup-sessions`, or `--warmup-duration` |

## Related Documentation

- [Gradual Ramping](./ramping.md) — Smooth ramp-up for concurrency and rate
- [Prefill Concurrency](./prefill-concurrency.md) — Memory-safe long-context benchmarking
- [Timing Modes Reference](../benchmark-modes/timing-modes-reference.md) — Complete CLI compatibility matrix
