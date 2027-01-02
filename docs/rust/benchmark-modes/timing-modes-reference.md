---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Load Generator Options Reference
---
# Load Generator Options Reference

This guide provides a comprehensive reference for all load generator CLI options in AIPerf, including a compatibility matrix showing which options work together.

## Request Scheduling Options

AIPerf determines how to schedule requests based on which CLI options you specify:

| CLI Option | Use Case | Description |
|------------|----------|-------------|
| `--request-rate` | Rate-based load testing | Schedule requests at a target QPS with configurable arrival patterns |
| `--concurrency` (alone) | Saturation/throughput testing | Send requests as fast as possible within concurrency limits |
| `--fixed-schedule` | Trace replay | Replay requests at exact timestamps from dataset |
| `--user-centric-rate` | KV cache benchmarking | Per-user rate limiting with consistent turn gaps |

### Option Priority

When multiple options are specified, AIPerf uses this priority:

1. `--fixed-schedule` or mooncake_trace dataset → Timestamp-based scheduling
2. `--user-centric-rate` → Per-user turn gap scheduling
3. `--request-rate` → Rate-based scheduling with arrival patterns
4. `--concurrency` only → Burst mode (as fast as possible within limits)

---

## High-Resolution Rate Pacing

On Linux, request-rate deadlines use a `timerfd_create(CLOCK_MONOTONIC)` kernel
timer; if the timer cannot be used, AIPerf falls back to an ordinary async sleep
for the remaining duration. Other platforms use the async runtime's timers.

Local and `independent` (`--dispatch independent`) request-rate scheduling preserves an absolute target while
wake-up lag remains within a bounded catch-up window. Only a larger lag
re-anchors to the current clock time, so ordinary sub-millisecond jitter does
not permanently forfeit offered load and a genuine stall cannot create an
unbounded burst. The default `centralized` single issuer applies the same
bounded re-anchor to its one schedule.

### Pacing env vars

| Variable | Default | Description |
|----------|---------|-------------|
| `AIPERF_TIMING_MAX_CATCHUP_SECONDS` | `0.01` | Maximum local/independent schedule backlog in seconds retained for catch-up before re-anchoring. Must be finite in `0..=10`; `0` restores strict no-burst behavior. Captured once when the workload is constructed. |

### Diagnosing under-delivery at high QPS

If measured QPS is consistently lower than `--request-rate`:

1. **Check endpoint capacity.** An endpoint or authored concurrency limit can be the bottleneck even when the issuer preserves its schedule.
2. **Inspect issue lateness.** Sustained lateness beyond the catch-up window indicates the local worker cannot service the requested rate.
3. **Widen the local window cautiously.** At very high rates, increasing `AIPERF_TIMING_MAX_CATCHUP_SECONDS` (for example, to `0.05`) absorbs longer stalls but permits a larger bounded catch-up burst.

---

## Compatibility Matrix

### Legend
- ✅ **Compatible** - Option works with this configuration
- ⚠️ **Conditional** - Works with restrictions (see notes)
- ❌ **Incompatible** - Option conflicts or is ignored
- 🔧 **Required** - Option is required for this configuration

### Scheduling Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--request-rate` | ✅ | ❌ | ❌ | Conflicts with `--user-centric-rate` |
| `--user-centric-rate` | ❌ | ❌ | 🔧 | Requires `--num-users` |
| `--fixed-schedule` | ❌ | 🔧 | ❌ | Requires trace dataset with timestamps |
| `--num-users` | ❌ | ❌ | 🔧 | Required with `--user-centric-rate`; **raises error** otherwise |
| `--request-rate-ramp-duration` | ✅ | ❌ | ❌ | **Raises error** with `--fixed-schedule` or `--user-centric-rate` |

### Stop Conditions

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--request-count` | ✅ | ✅ | ✅ | Mutually exclusive with `--num-sessions` |
| `--num-sessions` | ✅ | ✅ | ✅ | Mutually exclusive with `--request-count` |
| `--benchmark-duration` | ✅ | ✅ | ✅ | Enables `--benchmark-grace-period` |

When none is authored, the CLI supplies one implicit profiling stop. Public and
custom benchmark-suite loaders marked `full_pass_by_default` run one full pass
over every loaded conversation, including request-rate runs. Config-v2 can
request the same behavior explicitly with `sessions: "all"`; sequential and
shuffle sampling cover every sampleable root once and finish each multi-turn
conversation. Random/custom sampling, user-centric full passes, lazily planned
graph streams, and shadow replay are rejected when finite one-pass coverage
cannot be established.

Other non-suite request-rate and user-centric runs default to ten requests. A
scenario whose spec declares a default duration takes that duration instead and
receives no implicit request budget; a scenario without one keeps the flat ten
(`recorded-agent-default` is that case). Non-suite concurrency runs default to
`max(10, 2 * concurrency)`, using
the largest swept concurrency or the ceiling of a searched upper bound for every
variation. Fixed-schedule and source-paced phases retain their dataset-owned
bounds. Author an explicit stop whenever a full suite pass is too large.

### Arrival Pattern Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--arrival-pattern` | ✅ | ❌ | ❌ | Conflicts with `--user-centric-rate`; values listed below |
| `--arrival-smoothness` | ⚠️ | ❌ | ❌ | Only with `--arrival-pattern gamma` |
| `--arrival-cluster-size` | ⚠️ | ❌ | ❌ | Neyman–Scott mean offspring count (>0), Bartlett–Lewis mean cluster size (≥1); default 10 |
| `--arrival-cluster-span` | ⚠️ | ❌ | ❌ | Neyman–Scott uniform offset support / Bartlett–Lewis mean active lifetime, seconds; default 1 |
| `--arrival-intensity-shape` | ⚠️ | ❌ | ❌ | Cox Gamma intensity shape (>0); default 1 |
| `--arrival-intensity-interval` | ⚠️ | ❌ | ❌ | Cox intensity-block duration in seconds (>0); default 1 |

**Arrival Pattern Values:**
- `constant` - Fixed inter-arrival times (1/rate)
- `poisson` - Exponential inter-arrivals (default with `--request-rate`)
- `gamma` - Tunable IID interval smoothness via `--arrival-smoothness`
- `neyman_scott` - Poisson parent clusters with Poisson offspring counts and IID uniform parent-relative offsets
- `bartlett_lewis` - Poisson parent clusters with an initial request and renewal offspring until exponential termination
- `cox` - Conditional Poisson arrivals with a Gamma-random intensity retained within each time block
- `concurrency_burst` - As fast as possible within concurrency limits (auto-set when no rate specified)

The correlated families model bursts at the same **mean** request rate rather
than guaranteeing a fixed count in every second. Unlike Gamma renewal arrivals,
they retain temporal dependence. A Cox shape of 1 does not select Poisson.
All times below are seconds; `cluster_span` is a fixed support for Neyman–Scott
but a mean lifetime for Bartlett–Lewis. Choose these parameters from the traffic
you want to model, not from the example defaults.

```bash
# Mean 100 requests/second, mean 10 offspring in each 0.2-second cluster.
aiperf profile --model my-model --request-rate 100 --request-count 10000 \
  --arrival-pattern neyman-scott --arrival-cluster-size 10 --arrival-cluster-span 0.2

# Mean 100 requests/second, intensity changes in 2-second Gamma-random blocks.
aiperf profile --model my-model --request-rate 100 --request-count 10000 \
  --arrival-pattern cox --arrival-intensity-shape 0.5 --arrival-intensity-interval 2
```

In Config v2, author the equivalent phase fields:

```yaml
profiling:
  type: bartlett_lewis
  rate: 100
  requests: 10000
  cluster_size: 10
  cluster_span: 0.2
```

These specializations initialize stationary latent state and use the run seed.
Rate changes restart the latent process; frequent ramps can truncate correlation.
Concurrency caps and scheduling lag can change the realized request pattern.
Use centralized dispatch when one global correlated arrival stream matters;
independent workers do not reproduce the same aggregate process.

### Concurrency Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--concurrency` | ✅ | ✅ | ✅ | Limits concurrent sessions with any scheduling option |
| `--prefill-concurrency` | ⚠️ | ⚠️ | ⚠️ | Requires `--streaming`; must be ≤ `--concurrency` |
| `--concurrency-ramp-duration` | ✅ | ✅ | ✅ | Works with any scheduling option |
| `--prefill-concurrency-ramp-duration` | ⚠️ | ⚠️ | ⚠️ | Requires `--streaming`; works with any scheduling option |

**Concurrency behavior by configuration:**
- **With `--request-rate`**: Concurrency acts as a ceiling; requests scheduled by rate are blocked if at limit
- **With `--concurrency` only** (no rate options): Concurrency is the primary driver; sends as fast as possible within limit
- **With `--fixed-schedule`**: Concurrency acts as a ceiling; requests fire at scheduled times but blocked if at limit
- **With `--user-centric-rate`**: Concurrency acts as a ceiling; user turns fire based on turn_gap but blocked if at limit

> **Important**: If `--concurrency` is not set, session concurrency limiting is **disabled** (unlimited). For `--user-centric-rate` mode, consider setting `--concurrency` to at least `--num-users` to ensure all users can have in-flight requests. This ceiling does not increase the implicit ten-request budget: for more than ten users, author `--request-count >= --num-users`, a benchmark duration, or a sufficient conversation count.

> **See also**: [Prefill Concurrency Tutorial](../../tutorials/prefill-concurrency.md) for detailed guidance on memory-safe long-context benchmarking.

### Grace Period Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--benchmark-grace-period` | ⚠️ | ⚠️ | ⚠️ | Requires `--benchmark-duration`; default: 30s (`--user-centric-rate` defaults to ∞ when duration-based) |

### Fixed Schedule Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--fixed-schedule-auto-offset` | ❌ | ✅ | ❌ | **Requires an explicitly authored fixed schedule still selected after CLI overrides** (flag or configuration); conflicts with `--fixed-schedule-start-offset` |
| `--fixed-schedule-start-offset` | ❌ | ✅ | ❌ | **Requires an explicitly authored fixed schedule still selected after CLI overrides** (flag or configuration); conflicts with `--fixed-schedule-auto-offset` |
| `--fixed-schedule-end-offset` | ❌ | ✅ | ❌ | **Requires an explicitly authored fixed schedule still selected after CLI overrides** (flag or configuration); must be ≥ start offset |

### Request Cancellation Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--request-cancellation-rate` | ✅ | ✅ | ✅ | Percentage (0-100) |
| `--request-cancellation-delay` | ⚠️ | ⚠️ | ⚠️ | Requires `--request-cancellation-rate`; **raises error** otherwise |

### Dataset Options

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--dataset-sampling-strategy` | ✅ | ❌ | ✅ | Not compatible with `--fixed-schedule` |

### Session Configuration

| Option | `--request-rate` | `--fixed-schedule` | `--user-centric-rate` | Notes |
|--------|:----------------:|:------------------:|:---------------------:|-------|
| `--session-turns-mean` | ✅ | ✅ | ⚠️ | `--user-centric-rate` requires ≥ 2 |
| `--session-turns-stddev` | ✅ | ✅ | ✅ | |

---

## Warmup Options

Warmup options work **independently of the main benchmark configuration**. The warmup phase always uses rate-based scheduling internally.

| Option | All Configurations | Notes |
|--------|:------------------:|-------|
| `--warmup-request-count` | ✅ | Stop condition for warmup; mutually exclusive with `--num-warmup-sessions` |
| `--warmup-duration` | ✅ | Stop condition for warmup |
| `--num-warmup-sessions` | ✅ | Stop condition for warmup; mutually exclusive with `--warmup-request-count` |
| `--warmup-concurrency` | ✅ | Falls back to `--concurrency` |
| `--warmup-prefill-concurrency` | ⚠️ | Requires `--streaming` |
| `--warmup-request-rate` | ✅ | Falls back to `--request-rate` |
| `--warmup-arrival-pattern` | ✅ | Falls back to `--arrival-pattern`; accepts the same families |
| `--warmup-arrival-cluster-size` | ⚠️ | Mean cluster size for a Neyman–Scott/Bartlett–Lewis warmup |
| `--warmup-arrival-cluster-span` | ⚠️ | Uniform offset support / mean active lifetime in seconds for a clustered warmup |
| `--warmup-arrival-intensity-shape` | ⚠️ | Gamma intensity shape for a Cox warmup |
| `--warmup-arrival-intensity-interval` | ⚠️ | Intensity-block duration in seconds for a Cox warmup |
| `--warmup-grace-period` | ⚠️ | Requires warmup to be enabled; default: ∞ |
| `--warmup-concurrency-ramp-duration` | ✅ | Falls back to `--concurrency-ramp-duration` |
| `--warmup-prefill-concurrency-ramp-duration` | ⚠️ | Requires `--streaming` |
| `--warmup-request-rate-ramp-duration` | ✅ | Falls back to `--request-rate-ramp-duration` |

---

## Configuration Examples

### Using `--request-rate` (Rate-Based Scheduling)

Sends requests at a target average rate with configurable arrival patterns.

```bash
# Poisson arrivals at 10 QPS
aiperf profile --url localhost:8000 --model llama \
    --request-rate 10 \
    --arrival-pattern poisson \
    --request-count 100

# Constant arrivals with concurrency limit
aiperf profile --url localhost:8000 --model llama \
    --request-rate 20 \
    --arrival-pattern constant \
    --concurrency 5 \
    --benchmark-duration 60
```

### Using `--concurrency` Only (Burst Mode)

Sends requests as fast as possible within concurrency limits. Triggered when no rate option is specified.

```bash
# Maximum throughput within concurrency=10
aiperf profile --url localhost:8000 --model llama \
    --concurrency 10 \
    --request-count 100

# Prefill-limited throughput
aiperf profile --url localhost:8000 --model llama \
    --concurrency 20 \
    --prefill-concurrency 5 \
    --streaming \
    --benchmark-duration 60
```

### Using `--fixed-schedule` (Trace Replay)

`--request-count` caps wire requests after trace window filtering. Without a cap,
the complete filtered trace is replayed unless `--benchmark-duration` ends the
phase first. A cap can end a multi-turn conversation before its final turn.
Offset options require an explicitly authored fixed schedule that remains
selected after CLI overrides: either `--fixed-schedule` or a profiling phase in
configuration with `type: fixed_schedule`. An overriding `--request-rate`, rate
series, or `--user-centric-rate` can replace a configured fixed phase; remove
that override or the offset options. Automatic trace promotion alone does not
authorize offsets.

Replays requests at exact timestamps from dataset metadata. Used for trace replay benchmarking.

```bash
# Replay mooncake trace
aiperf profile --url localhost:8000 --model llama \
    --input-file trace.jsonl \
    --custom-dataset-type mooncake_trace \
    --fixed-schedule

# With time window filtering
aiperf profile --url localhost:8000 --model llama \
    --input-file trace.jsonl \
    --custom-dataset-type mooncake_trace \
    --fixed-schedule \
    --fixed-schedule-start-offset 60000 \
    --fixed-schedule-end-offset 120000
```

### Using `--user-centric-rate` (KV Cache Benchmarking)

Per-user rate limiting for KV cache benchmarking. Each user has a consistent gap between their turns.

```bash
# 15 users at 1 QPS total (basic example)
aiperf profile --url localhost:8000 --model llama \
    --user-centric-rate 1.0 \
    --num-users 15 \
    --session-turns-mean 20 \
    --streaming \
    --benchmark-duration 300
```

**Key formula:** `turn_gap = num_users / user_centric_rate`

With `--num-users 15` and `--user-centric-rate 1.0`, each user has 15 seconds between their turns.

> **For complete KV cache benchmarking**, also configure shared system prompts and user context prompts. See the [User-Centric Timing Tutorial](../../tutorials/user-centric-timing.md) for full configuration including `--shared-system-prompt-length`, `--user-context-prompt-length`, and other prompt options.

---

## Common Validation Errors

| Error | Cause | Solution |
|-------|-------|----------|
| `--user-centric-rate cannot be used together with --request-rate or --arrival-pattern` | Conflicting options | Use only one scheduling option |
| `--user-centric-rate requires --num-users to be set` | Missing required option | Add `--num-users` |
| `--user-centric-rate requires multi-turn conversations (--session-turns-mean >= 2)` | Single-turn with `--user-centric-rate` | Use `--request-rate` for single-turn or increase `--session-turns-mean` |
| `--benchmark-grace-period can only be used with duration-based benchmarking` | Grace period without duration | Add `--benchmark-duration` |
| `--warmup-grace-period can only be used when warmup is enabled` | Warmup grace without warmup | Add `--warmup-request-count`, `--warmup-duration`, or `--num-warmup-sessions` |
| `--prefill-concurrency requires --streaming to be enabled` | Prefill without streaming | Add `--streaming` |
| `--arrival-smoothness can only be used with --arrival-pattern gamma` | Wrong arrival pattern | Change to `--arrival-pattern gamma` |
| `Dataset sampling strategy is not compatible with fixed schedule mode` | Sampling with `--fixed-schedule` | Remove `--dataset-sampling-strategy` |
| `Both a request-count and number of conversations are set` | Conflicting stop conditions | Use only one of `--request-count` or `--num-sessions` |
| `Both --warmup-request-count and --num-warmup-sessions are set` | Conflicting warmup stop conditions | Use only one of `--warmup-request-count` or `--num-warmup-sessions` |
| `--num-users can only be used with --user-centric-rate` | `--num-users` without `--user-centric-rate` | Add `--user-centric-rate` or remove `--num-users` |
| `--request-cancellation-delay can only be used with --request-cancellation-rate` | Delay without cancellation rate | Add `--request-cancellation-rate` or remove `--request-cancellation-delay` |
| `fixed-schedule offset options require --fixed-schedule` | Offset options without an explicitly authored fixed schedule still selected after CLI overrides | Select `--fixed-schedule` or profiling `type: fixed_schedule` without an overriding rate setting, or remove the offset options |
| `--request-rate-ramp-duration cannot be used with --user-centric-rate` | Rate ramping with `--user-centric-rate` | Remove `--request-rate-ramp-duration` |
| `--request-rate-ramp-duration cannot be used with --fixed-schedule` | Rate ramping with `--fixed-schedule` | Remove `--request-rate-ramp-duration` |

---

## Quick Reference: Which Options to Use

```
┌─────────────────────────────────────────────────────────────────┐
│                    Which options should I use?                   │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Replaying a trace with timestamps?                             │
│  └─► --fixed-schedule (with mooncake_trace dataset)             │
│                                                                  │
│  Multi-turn KV cache benchmarking?                              │
│  └─► --user-centric-rate + --num-users                          │
│                                                                  │
│  Controlled request rate testing?                               │
│  └─► --request-rate (+ optional --arrival-pattern)              │
│                                                                  │
│  Maximum throughput / saturation testing?                       │
│  └─► --concurrency only (no rate options)                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Full Options Reference

### Scheduling Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--request-rate` | float | None | Target QPS; enables rate-based scheduling |
| `--user-centric-rate` | float | None | Per-user QPS; enables turn-gap scheduling (requires `--num-users`) |
| `--fixed-schedule` | bool | false | Enable timestamp-based scheduling from dataset |
| `--num-users` | int | None | Concurrent users (required with `--user-centric-rate`) |
| `--arrival-pattern` | enum | poisson | Rate-controlled arrivals: `constant`, `poisson`, `gamma`, `neyman_scott`, `bartlett_lewis`, `cox`; `concurrency_burst` with a rate normalizes to Poisson |
| `--arrival-smoothness` | float | 1.0 | Gamma renewal shape (only with `--arrival-pattern gamma`) |
| `--arrival-cluster-size` | float | 10 | Mean cluster size (Neyman–Scott >0, Bartlett–Lewis ≥1) |
| `--arrival-cluster-span` | float | 1 | Uniform offspring-offset support / mean exponential active lifetime, seconds |
| `--arrival-intensity-shape` | float | 1 | Cox unit-mean Gamma intensity shape |
| `--arrival-intensity-interval` | float | 1 | Cox intensity-block duration, seconds |
| `--request-rate-ramp-duration` | float | None | Seconds to ramp request rate from proportional minimum to target (only with `--request-rate`) |

### Concurrency Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--concurrency` | int | None | Max concurrent sessions; drives throughput when no rate option specified |
| `--prefill-concurrency` | int | None | Max requests in prefill stage (requires `--streaming`) |
| `--concurrency-ramp-duration` | float | None | Seconds to ramp concurrency from 1 to target |
| `--prefill-concurrency-ramp-duration` | float | None | Seconds to ramp prefill concurrency |

### Stop Conditions

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--benchmark-duration` | float | None | Max duration in seconds for benchmarking |
| `--benchmark-grace-period` | float | 30.0 | Grace period after duration ends (requires `--benchmark-duration`) |
| `--request-count` | int | Auto | Max requests to send |
| `--num-sessions` | int | None | Number of conversations to run |

### Request Cancellation

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--request-cancellation-rate` | float | None | Percentage of requests to cancel (0-100) |
| `--request-cancellation-delay` | float | 0.0 | Seconds to wait before cancelling (requires `--request-cancellation-rate`) |

### Warmup Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--warmup-request-count` | int | None | Max warmup requests; mutually exclusive with `--num-warmup-sessions` |
| `--warmup-duration` | float | None | Max warmup duration in seconds |
| `--num-warmup-sessions` | int | None | Number of warmup sessions; mutually exclusive with `--warmup-request-count` |
| `--warmup-concurrency` | int | `--concurrency` | Warmup max concurrent requests |
| `--warmup-prefill-concurrency` | int | `--prefill-concurrency` | Warmup prefill concurrency |
| `--warmup-request-rate` | float | `--request-rate` | Warmup request rate |
| `--warmup-arrival-pattern` | enum | `--arrival-pattern` | Warmup arrival pattern |
| `--warmup-grace-period` | float | ∞ | Seconds to wait for warmup responses |
| `--warmup-concurrency-ramp-duration` | float | `--concurrency-ramp-duration` | Warmup concurrency ramp |
| `--warmup-prefill-concurrency-ramp-duration` | float | `--prefill-concurrency-ramp-duration` | Warmup prefill ramp |
| `--warmup-request-rate-ramp-duration` | float | `--request-rate-ramp-duration` | Warmup rate ramp |

### Fixed Schedule Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--fixed-schedule-auto-offset` | bool | false | Auto-offset timestamps to start at 0 (requires `--fixed-schedule` or profiling `type: fixed_schedule` to remain effective after CLI overrides) |
| `--fixed-schedule-start-offset` | int | None | Start offset in milliseconds (requires `--fixed-schedule` or profiling `type: fixed_schedule` to remain effective after CLI overrides) |
| `--fixed-schedule-end-offset` | int | None | End offset in milliseconds (requires `--fixed-schedule` or profiling `type: fixed_schedule` to remain effective after CLI overrides) |

### Session Configuration

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--session-turns-mean` | float | 1.0 | Mean turns per session (`--user-centric-rate` requires ≥ 2) |
| `--session-turns-stddev` | float | 0.0 | Standard deviation of turns |
| `--dataset-sampling-strategy` | enum | dataset-dependent | Dataset sampling: `sequential`, `shuffle`, `random` (not with `--fixed-schedule`) |

### Multi-URL Load Balancing

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--url` | list | `http://127.0.0.1:8000` | One or more endpoint URLs; multiple URLs enable session-level load balancing |
| `--url-strategy` | enum | round_robin | Strategy for selecting URLs for new sessions; continuation turns stay on the selected endpoint |

> **See also**: [Multi-URL Load Balancing Tutorial](../tutorials/multi-url-load-balancing.md) for selection semantics, session stickiness, and a two-local-endpoint example.
