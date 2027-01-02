---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Cache-Bust Targets
---

# Cache-Bust Targets

The `--cache-bust` flag (CLI) or `cache_bust.target` (YAML) controls how AIPerf mutates outgoing
request payloads to defeat the server's KV-cache prefix matching. This is essential when you need
per-trajectory isolation or want precise control over how much warmup KV-cache work carries over
into the profiling phase.

## Configuration

**CLI:**
```bash
aiperf profile --cache-bust warmup_isolation_first_turn ...
```

**YAML (`cache_bust.target` inside a dataset's `prompts` block):**
```yaml
datasets:
  - name: main
    type: synthetic
    prompts:
      isl: 512
      osl: 128
      cache_bust:
        target: warmup_isolation_first_turn
    prefix_prompts:
      shared_system_length: 512
```

## Behavior Table

| Target | Marker | Per-session unique | Injection point | Warmup→Profiling KV cache | Cross-trajectory isolation |
|---|---|---|---|---|---|
| `none` | — | — | — | Full warmup priming | None |
| `system_prefix` | `[rid:xxx]\n\n` | Yes (SHA-256 digest) | System message (token 0) | Only where the marker carries across phases (`agentic_replay`, or `fixed_schedule` in both phases on the ordinary scheduled path); none in sampled modes | Yes |
| `system_suffix` | `\n\n[rid:xxx]` | Yes (SHA-256 digest) | System message (end) | System prompt text before the marker can stay warm; the rest only where the marker carries across phases (`agentic_replay`, or `fixed_schedule` in both phases on the ordinary scheduled path) | Yes |
| `first_turn_prefix` | `[rid:xxx]\n\n` | Yes (SHA-256 digest) | First user turn (start, after the system message) | System prompt can reuse warmup's cache; user turns warm only where the marker carries across phases (see [RID-Based Targets](#rid-based-targets)) | Yes |
| `first_turn_suffix` | `\n\n[rid:xxx]` | Yes (SHA-256 digest) | First user turn (end) | System prompt can reuse warmup's cache; first user turn text before the marker can stay warm when the same conversation is replayed; the rest only where the marker carries across phases (`agentic_replay`, or `fixed_schedule` in both phases on the ordinary scheduled path) | Yes |
| `warmup_isolation_system` | `[warmup]\n\n` | No (constant) | System message (token 0) | None — fully cold start | N/A |
| `warmup_isolation_first_turn` | `[warmup]\n\n` | No (constant) | First user turn (start, after the system message) | System prompt can reuse warmup's cache; user turns cold | N/A |

## `none` (default)

Cache-bust is disabled. No marker is injected. The server's KV-cache prefix matching operates
without interference: warmup turns prime the cache, and profiling requests for the same trajectory
benefit from that warm state.

**Wire payload (chat, warmup and profiling identical):**

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

## RID-Based Targets

`system_prefix`, `system_suffix`, `first_turn_prefix`, and `first_turn_suffix` each inject a
per-session unique marker derived from a SHA-256 digest of the benchmark ID, recycle pass,
trajectory index, and base trace ID. Every turn of one session (and its subagents) carries the same
marker. Each new session receives a new marker: `agentic_replay` advances the trace's recycle pass
for every fresh play of a trajectory, while sampled and `fixed_schedule` phases advance a run-wide
session counter that a later phase continues. Sessions therefore do not share cached prefixes past
the marker; text before a suffix marker is still a shared prefix.

Whether warmup primes profiling therefore depends on whether a marker **carries across** the
WARMUP→PROFILING boundary:

- **`agentic_replay`:** a trajectory's session continues from warmup into profiling and keeps its
  marker, so warmup KV-cache work transfers to profiling for that trajectory.
- **`fixed_schedule` in both phases (ordinary scheduled path):** a fixed-schedule phase replays
  each conversation under a session identity derived from its conversation ID, and the run keeps
  that identity's marker. The same conversation therefore carries the same marker in warmup and
  profiling, and warmup primes it. A sampled warmup ahead of `fixed_schedule` profiling does not:
  its sessions have other identities, so profiling mints new markers.
- **Sampled modes** (`concurrency`, request-rate phases with any arrival pattern, and
  `user_centric`): no session spans the boundary. Profiling samples each conversation again as a
  new session with a new marker, so warmup does **not** prime profiling under an RID target.
  Warming the whole dataset first does not change this; profiling's sessions are new sessions.

These three rules describe datasets on the ordinary scheduled path (for example `mooncake_trace`,
`bailian_trace`, and single- and multi-turn files) and `agentic_replay`. The graph replay engine,
which runs graph datasets such as `dag_jsonl` and `tracelab`, and runs `weka_trace` when profiling
is `fixed_schedule` or `replay_engine: graph` is set, works differently: each phase starts new trace
instances with new markers, including `fixed_schedule` in both phases. A marker carries into
profiling only for lanes that a lane-priming warmup hands off: a warmup with
`agentic_cache_warmup_duration` or `warmup_requests_per_lane`, or one with no `requests`,
`sessions` or `duration` bound and a trajectory-start window (`trajectory_start_min_ratio` and
`trajectory_start_max_ratio` not both 0).

A carried-over marker keeps the profiling request's marker equal to warmup's; it does not make the
prompts equal. Cache reuse also needs the rest of the prompt prefix to match (a continued session's
later turns can differ from the warmup request), and the marker does not keep warmup's KV cache on
the server. Warmup primes profiling only while the server still holds that prefix: eviction, or
routing profiling to a different replica, loses it.

The marker format is `[rid:<12-hex-chars>]`. Prefix variants append `\n\n` after the marker;
suffix variants prepend `\n\n` before it.

### `system_prefix`

Injects `[rid:xxx]\n\n` at the very beginning of the system message content (token 0).

```json
{
  "messages": [
    {"role": "system", "content": "[rid:a3f9b2c1d4e5]\n\nYou are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

Every turn of one session carries the same digest; see above for when warmup and profiling share a session.

### `system_suffix`

Injects `\n\n[rid:xxx]` at the end of the system message content.

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant.\n\n[rid:a3f9b2c1d4e5]"},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

Every turn of one session carries the same digest; see above for when warmup and profiling share a session.

### `first_turn_prefix`

Injects `[rid:xxx]\n\n` at the very beginning of the first user turn content, after the system
message (not token 0 of the prompt). The system message is untouched, so system-prompt tokens
stay eligible for prefix-cache reuse across trajectories (a hit still depends on the server
holding a matching cache entry), while per-trajectory isolation starts at the first user turn.

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "[rid:a3f9b2c1d4e5]\n\nWhat is the capital of France?"}
  ]
}
```

Every turn of one session carries the same digest; see above for when warmup and profiling share a session.

### `first_turn_suffix`

Injects `\n\n[rid:xxx]` at the end of the first user turn content. The system message is untouched.

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?\n\n[rid:a3f9b2c1d4e5]"}
  ]
}
```

Every turn of one session carries the same digest; see above for when warmup and profiling share a session.

### `mediaUuids` / `media_uuids`

With a RID target, `mediaUuids: true` (CLI: `--cache-bust-media-uuids`) also appends the digest to
the `uuid` of every media content part. The snake_case spelling `media_uuids` is accepted as an
alias. vLLM keys its multimodal processor and encoder caches on that uuid, so without it a replay
reuses the media entries of an earlier play. Requires the `chat` endpoint.

```yaml
cache_bust:
  target: system_suffix
  mediaUuids: true
```

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}, "uuid": "7146300953534850500-a3f9b2c1d4e5"}
```

All turns of a session share the digest. Media without a `uuid` is unchanged. A uuid-only
reference (no media data) also gets the suffix, so it misses unless the same play sent the media
earlier, for example when `agentic_replay` starts a play mid-trajectory. Verbatim `raw_payload`
bodies are not rewritten.

## Warmup-Isolation Targets

`warmup_isolation_system` and `warmup_isolation_first_turn` use a constant marker
(`[warmup]\n\n`) during the WARMUP phase. During PROFILING, no marker is injected (the field is
`None`). Because the warmup and profiling payloads differ, the server cannot reuse warmup KV-cache
entries for profiling requests — warmup work is deliberately discarded.

These targets are **phase-aware**: the marker is present only during warmup and absent during
profiling. RID targets instead key the marker on the session: where the marker carries across the
boundary (`agentic_replay`, or `fixed_schedule` in both phases on the ordinary scheduled path),
warmup primes profiling.

> **Incompatibility with `agentic_replay`:** These targets cannot be used with the
> `agentic_replay` timing mode. In agentic replay, the same session object spans the
> WARMUP→PROFILING boundary and Turn objects mutated during warmup would carry the
> `[warmup]` marker into profiling credits. Use `cache_bust=none` for `agentic_replay`
> workloads, or one of the RID-based targets for per-trajectory isolation.

### `warmup_isolation_system`

Injects `[warmup]\n\n` at the very beginning of the system message during WARMUP. During
PROFILING the payload is clean — no marker anywhere.

> **Synthetic datasets only — requires a shared system prompt.**
> For synthetic datasets, `warmup_isolation_system` is rejected at config validation time
> if no system message is statically present. This means `--shared-system-prompt-length`
> must be set. If you are using `--user-context-prompt-length` or `--num-prefix-prompts`
> without a shared system prompt, switch to `warmup_isolation_first_turn` instead.
>
> File and public datasets are not checked statically — system-message presence depends
> on the dataset content and cannot be determined at config time. If the dataset does not
> produce a system message, the marker will silently fall through to the first user turn.

**WARMUP phase:**

```json
{
  "messages": [
    {"role": "system", "content": "[warmup]\n\nYou are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

**PROFILING phase:**

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

The warmup marker poisons every prefix cache token from position 0, so profiling sees a fully
cold start — no benefit from warmup at any level.

### `warmup_isolation_first_turn`

Injects `[warmup]\n\n` at the very beginning of the first user turn during WARMUP. The system
message is untouched in both phases.

**WARMUP phase:**

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "[warmup]\n\nWhat is the capital of France?"}
  ]
}
```

**PROFILING phase:**

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is the capital of France?"}
  ]
}
```

Because the system message is identical in both phases, the server can reuse cached system-prompt
tokens from warmup when it still holds them. However, the diverging first user turn means user-turn
tokens onward are cold in profiling.

## Scenario Summary

The table below maps each combination of prefix prompt mode and cache-bust target to the resulting
warmup→profiling cache behavior. Use it to pick the right pair of flags for your scenario.

| Prefix prompt mode | Flags | `--cache-bust` | Profiling system cache | Profiling user cache | Valid? |
|---|---|---|---|---|---|
| None | _(no prefix flags)_ | `none` | Pre-warmed | Pre-warmed | ✅ |
| None | _(no prefix flags)_ | `warmup_isolation_first_turn` | Pre-warmed | Cold | ✅ |
| None | _(no prefix flags)_ | `warmup_isolation_system` | — | — | ❌ no system message |
| Shared system | `--shared-system-prompt-length N` | `none` | Pre-warmed | Pre-warmed | ✅ |
| Shared system | `--shared-system-prompt-length N` | `warmup_isolation_system` | Cold | Cold | ✅ fully cold start |
| Shared system | `--shared-system-prompt-length N` | `warmup_isolation_first_turn` | Pre-warmed | Cold | ✅ system pre-warmed |
| User context | `--user-context-prompt-length N` | `none` | N/A (no system) | Pre-warmed | ✅ |
| User context | `--user-context-prompt-length N` | `warmup_isolation_first_turn` | N/A (no system) | Context pre-warmed; query cold | ✅ |
| User context | `--user-context-prompt-length N` | `warmup_isolation_system` | — | — | ❌ no system message |
| Prefix pool | `--num-prefix-prompts N --prefix-prompt-length M` | `none` | N/A (no system) | Pre-warmed | ✅ |
| Prefix pool | `--num-prefix-prompts N --prefix-prompt-length M` | `warmup_isolation_first_turn` | N/A (no system) | Cold (prefix + query) | ✅ |
| Prefix pool | `--num-prefix-prompts N --prefix-prompt-length M` | `warmup_isolation_system` | — | — | ❌ no system message |

**Key:** "Pre-warmed" = profiling requests can reuse KV-cache entries from warmup for those tokens.
"Cold" = warmup marker differs from profiling payload; server cannot reuse warmup cache entries.
"N/A (no system)" = configuration produces no system message; system cache column does not apply.

## Prefix Prompt Compatibility

The warmup-isolation targets interact with the three prefix prompt modes differently.

### Shared system prompt (`--shared-system-prompt-length`)

A synthetic system message is created and shared identically across all sessions.

| Target | Warmup system msg | Profiling system msg | Warmup user msg | Profiling user msg |
|---|---|---|---|---|
| `warmup_isolation_system` | `[warmup]\n\n<system>` | `<system>` (clean) | `<user>` | `<user>` |
| `warmup_isolation_first_turn` | `<system>` | `<system>` | `[warmup]\n\n<user>` | `<user>` (clean) |

`warmup_isolation_system` makes profiling fully cold (system poisoned during warmup).
`warmup_isolation_first_turn` keeps the system prompt pre-warmed; only user-turn tokens are cold.

### User context prefix (`--user-context-prompt-length`)

Each session gets a unique per-session context message prepended as a **user-role** message
before the main user prompt. No system message is created.

| Target | Warmup msg 1 (context) | Warmup msg 2 (prompt) | Profiling msg 1 | Profiling msg 2 |
|---|---|---|---|---|
| `warmup_isolation_system` | — | — | — | — |
| `warmup_isolation_first_turn` | `<context>` (clean) | `[warmup]\n\n<prompt>` | `<context>` | `<prompt>` (clean) |

`warmup_isolation_system` is **rejected** at config validation time because there is no system
message slot to target. Use `warmup_isolation_first_turn` instead.

`warmup_isolation_first_turn` injects into the main user prompt (the second user message), not
the per-session context prefix. This means the context prefix tokens are pre-warmed during
profiling; only the main query tokens are cold.

### Prefix prompt pool (`--num-prefix-prompts` / `--prefix-prompt-length`)

The prefix pool content is concatenated directly into the user message — there is no system
message.

| Target | Warmup user msg | Profiling user msg |
|---|---|---|
| `warmup_isolation_system` | — | — |
| `warmup_isolation_first_turn` | `[warmup]\n\n<prefix><prompt>` | `<prefix><prompt>` (clean) |

`warmup_isolation_system` is **rejected** at config validation time (no system message slot).

`warmup_isolation_first_turn` injects at the start of the combined prefix+prompt user message,
making the entire content cold in profiling — including prefix pool tokens.

## Choosing a Target

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
---
flowchart TD
    accTitle: Decision flowchart for choosing a cache-bust target
    accDescr: Per-session isolation leads to the RID targets, chosen by where sessions should start to differ; without it, choose none or a warmup-isolation target by whether warmup should transfer to profiling.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153

    A{"Per-session<br/>isolation needed?"}:::stage
    A -->|Yes| E{"Where should<br/>sessions diverge?"}:::stage
    A -->|No| T{"Warmup-to-profiling<br/>transfer desired?"}:::stage

    T -->|Yes| D["Target: none"]:::out
    T -->|"No: not available<br/>in agentic_replay"| C{"System prompt<br/>pre-warmed?"}:::stage

    E -->|"At token 0: nothing<br/>shared across sessions"| F["Target: system_prefix"]:::out
    E -->|"After the system prompt:<br/>system text shared"| S["Target: system_suffix"]:::out
    E -->|"At the first user turn:<br/>system prompt shared"| G["Target: first_turn_prefix<br/>or first_turn_suffix"]:::out

    C -->|"No: fully cold start"| H["Target: warmup_isolation_system"]:::out
    C -->|"Yes: system prompt<br/>already resident"| I["Target: warmup_isolation_first_turn"]:::out
```

RID targets prime profiling only where the marker carries across the boundary (see
[RID-Based Targets](#rid-based-targets)); elsewhere they give profiling new markers. Where the
marker carries across, no target alone gives both per-session isolation and a cold profiling
start, and `agentic_replay` has no cold-start target at all.

### `none`

Warmup primes the full KV cache for the profiling phase. Best for latency benchmarks where KV
cache hit rate is itself a variable under test, or when you want to measure a fully warmed
steady-state server.

### RID targets (`system_prefix`, `system_suffix`, `first_turn_prefix`, `first_turn_suffix`)

Each session receives a unique digest marker, so sessions do not share cached prefixes past the
marker. Warmup primes profiling only where the marker carries across the boundary: in
`agentic_replay` a continued session keeps its marker, and with `fixed_schedule` in both phases
on the ordinary scheduled path each conversation keeps its marker. In sampled modes, and in each
phase of the graph replay engine except lanes a lane-priming warmup hands off, profiling starts
new sessions with new markers, so warmup does not prime profiling. Use these when running
multi-trajectory agentic workloads where cross-session cache contamination would skew latency
numbers.

Choose the `system_*` variants when the system prompt itself must be unique per trajectory.
Choose the `first_turn_*` variants when you want the system prompt pre-cached across all
trajectories (cheaper amortized cost) but each trajectory's user path isolated from others.

> **Note:** In `agentic_replay`, RID targets do not isolate warmup from profiling, and no target
> gives a cold profiling start there: the warmup-isolation targets are rejected with
> `agentic_replay`. With `fixed_schedule` in both phases on the ordinary scheduled path, RID
> targets also carry each conversation's marker into profiling; for a cold profiling start there,
> author the warmup as a sampled phase, which keeps per-session isolation, or use a
> warmup-isolation target, which gives it up. In sampled timing modes, and on the graph replay
> engine without a lane-priming warmup, RID targets already give profiling new markers; use a
> warmup-isolation target there only when you want no per-session isolation.

### `warmup_isolation_system`

Profiling sees a fully cold start — no KV cache benefit from warmup. Use this to measure
cold-cache throughput or to simulate the first ever request to a freshly started server.

### `warmup_isolation_first_turn`

Warmup primes the system prompt (as if it were already resident from prior real traffic), so the
server can serve it from cache when it still holds the entry, while each user turn arrives cold.
This models a common production deployment where a shared system prompt stays in cache while
individual user queries are novel. Use this to benchmark the latency of new user queries against a
warm system prompt.

## Mutual Exclusivity

Pass only one `--cache-bust` value per run. The `warmup_isolation_*` targets and the RID targets
are mutually exclusive by design: warmup-isolation targets are phase-aware (marker present only
during WARMUP) while RID targets are keyed on the session (marker constant within a session,
new for every new session). Combining them in a single run is not supported.
