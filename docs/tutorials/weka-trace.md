<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replaying Agentic Coding Sessions with Weka Traces

Benchmark your LLM inference server with real-world agentic coding sessions captured via the [Weka KV-Cache-Tester](https://github.com/callanjfox/kv-cache-tester) research project. These traces preserve per-request timing, cache-block hash IDs (for KV-cache-aware replay), and nested subagent topology.

> **Looking for the SemiAnalysis InferenceX AgentX-MVP submission flow?** That benchmark is built on this corpus with extra rules locked in. See [InferenceX AgentX MVP](agentx-mvp.md) — the scenario preset (`--scenario inferencex-agentx-mvp`) bundles the AgentX rules into a single flag on top of the loader documented here.

---

## What Is a Weka Trace?

Each trace file is a single JSON object describing one coding conversation:

- `requests` is an ordered list of normal API calls (`type: "n"`), streaming API calls (`type: "s"`), and subagent markers (`type: "subagent"`).
- Each normal/streaming request carries `hash_ids` (KV-cache block identifiers) used to simulate cache reuse during replay.
- Subagent markers point at nested sub-conversations — AIPerf replays them as separate concurrent child sessions that the parent waits on before resuming.
- Weka producers use two nested timestamp conventions. Raw
  `kv-cache-tester` traces store subagent request `t` values relative to the
  subagent marker, while SemiAnalysis-published AgentX traces store them as
  absolute root-trace timestamps. AIPerf resolves one convention for the whole
  input corpus and canonicalizes every nested request to root-absolute time
  before reconstruction.

The default `--weka-nested-timestamp-basis auto` scans every trace before any
conversation is emitted. If any nested request has `t` more than one
microsecond before its marker, AIPerf interprets every nested timestamp in the
corpus as `relative`; otherwise it interprets the corpus as `absolute`. This is
a compatibility heuristic, not proof of the producer format: a sufficiently
delayed relative request can look absolute, mixed producer conventions are not
always detectable from timestamp values alone, and one malformed absolute
request before its marker makes the heuristic select relative for the whole
corpus. Use
`--weka-nested-timestamp-basis absolute` or `relative` when the producer is
known. AIPerf logs one INFO summary naming the resolved basis, the heuristic or
configured decision, and the number of traces, subagents, and inner requests
validated. When auto selects `relative` while also observing best-effort
absolute-looking anchor evidence, AIPerf warns and names the first conflicting
witness without changing the corpus-wide decision. In explicit `absolute`
mode, an inner request more than one
microsecond before its marker is rejected; smaller floating-point jitter is
clamped to the marker so replay never starts a child before spawn.

All top-level and nested request timestamps must be finite, non-negative, and
representable in milliseconds. This validation covers the complete input before
context filtering or entry caps because those selectors must not change how a
source corpus is interpreted.

Canonicalization metadata is attached to each trace object and survives
`model_dump`/validation round trips, so copied, reordered, serialized, or
reparsed canonical traces are not shifted a second time. Raw producer traces
omit this internal metadata and always run the configured or automatic
interpretation. If a caller explicitly selects `absolute` or `relative` for a
reloaded canonical corpus whose metadata records the other basis, AIPerf rejects
the conflict instead of silently ignoring the explicit setting or applying a
second timestamp transform.

AIPerf maps the format directly onto its DAG datastructure:

- One root `Conversation` per trace file.
- One or more child `Conversation`s per `type: "subagent"` entry. The same hash-id LCP chain detection used for flat top-level fan-outs (see below) runs nested on each subagent's inner requests: the subagent's own thread keeps session id `<trace_id>::sa:<agent_id>`, and every detected inner chain (a one-shot disjoint call, a parallel fork of the subagent's context, or a flattened worker thread) becomes a sibling child with `<trace_id>::sa:<agent_id>:fa:000`, `:fa:001`, ... (or `:wg:`/`:aux:` per the classification below) — each dispatched at its recorded offset from the spawn. Inner requests without `hash_ids` stay on the subagent's main chain in time order.
- A `SPAWN` branch on the parent's preceding turn; a `SPAWN_JOIN` prerequisite on the parent's following turn. Three nuances: (a) subagents with no preceding parent turn are dropped (logged at load time); (b) subagents with no following parent turn become `is_background=True` branches with no `SPAWN_JOIN` prerequisite (the parent doesn't wait); (c) adjacent subagents sharing the same `(preceding, following)` anchors collapse into one multi-child branch.

---

## Quick Start

```bash
aiperf profile \
    --url localhost:8000 \
    --model claude-opus-4-5-20251101 \
    --model claude-haiku-4-5-20251001 \
    --endpoint-type chat \
    --streaming \
    --input-file artifacts/kv-cache-tester/traces/ \
    --weka-nested-timestamp-basis auto \
    --fixed-schedule
```

Whatever you pass to `--model` becomes the model the server actually sees. Trace requests are rewritten to use your configured model(s) — the trace's recorded model names don't have to match what you're serving. See [Per-Trace Model Rewriting](#per-trace-model-rewriting) below for how multi-model traces map onto multiple `--model` values.

The `--fixed-schedule` flag replays requests at their recorded timestamps; subagents run in parallel and the parent's next turn waits until they complete.

### Finite agentic replay

Use finite replay to admit each root trace once and keep its lane occupied until
its background descendants finish. This selects `agentic_replay` timing without
an AgentX scenario or `--fixed-schedule`:

```bash
aiperf profile \
    --url localhost:8000 \
    --model claude-opus-4-5-20251101 \
    --endpoint-type chat \
    --streaming \
    --input-file artifacts/kv-cache-tester/traces/ \
    --agentic-replay-lifecycle finite \
    --concurrency 2 \
    --export-level raw
```

`--dataset-sampling-strategy sequential` admits roots in dataset order;
`shuffle` admits them in the sampler's shuffled order. `random` uses a seeded
random order without replacement so every eligible root still runs once.

#### Choosing a replay mode

| Mode | When to use it | When it stops |
|---|---|---|
| Fixed schedule (`--fixed-schedule`) | Replay the trace's recorded request schedule. | When the scheduled workload finishes, or a configured stop condition is reached. |
| Steady-state agentic replay (AgentX scenarios) | Maintain a continuing load of session trees, with trajectory warmup and root recycling. | At the configured benchmark limit. |
| Finite agentic replay (`--agentic-replay-lifecycle finite`) | Replay each eligible root from turn 0 once, preserving timestamp floors and transport dependencies. | After the root pool and all admitted trees finish. |

Finite mode runs the dataset that remains after your loading and filtering
settings. It does not restore requests removed by those settings. Use a pinned
corpus, the same filters, and the same random seed when comparing runs.

#### Root admission and completion

`--concurrency` limits the number of live **session trees**, not the total
number of HTTP requests. A tree includes its root and every descendant it
spawns, so parent and child requests can overlap within one lane.

For three eligible roots, A, B, and C, with `--concurrency 2` and sequential
sampling:

1. A and B start at turn 0, each in its own lane.
2. A sends its last request, but its background child is still running. A keeps
   its lane; C does not start in that lane yet.
3. Once A and all its descendants finish, C starts in the freed lane.
4. B and C finish without recycling A or B. As the root pool empties, fewer than
   two trees can remain live.
5. The phase completes after every admitted tree and its pending replay work
   have drained.

If concurrency exceeds the eligible root count, only the available roots start.
An empty eligible root pool is an error.

#### Request timing

Finite mode uses the first HTTP request in each root as its timeline origin.
Subsequent requests wait for their root-relative timestamp floor and any
recorded predecessor transport events. The earliest dispatch time is the latest
of:

- The root's actual first HTTP start plus the request's recorded offset.
- Each predecessor's actual HTTP start or successful response-body EOF, plus
  that dependency's recorded delay.

A dependency on **HTTP start** can let a child overlap its parent's response.
A dependency on **completion** waits for successful body EOF; receiving an SSE
`[DONE]` event alone does not release it.

For example, suppose a parent turn has a recorded floor of 500 ms and must wait
for a child to complete. All times below are relative to the root's first HTTP
start, and the completion dependency has no extra delay:

| Event | Time |
|---|---|
| Root's first HTTP start | 0 ms |
| Child reaches its recorded spawn offset and starts | 200 ms |
| Parent turn reaches its recorded timestamp floor | 500 ms |
| Child response body reaches EOF successfully | 750 ms |
| Parent turn can start | 750 ms or later |

If the child instead reaches EOF at 400 ms, the parent still waits until 500 ms.
The floor prevents early dispatch; a slow dependency can move dispatch later.
These are earliest dispatch times, not a guarantee that scheduling or HTTP
processing adds no overhead.

The Weka loader currently infers
zero-delay cross-stream completion edges and SPAWN timing from trace timestamps;
it does not accept the typed dependency format in issue #1458. Use the producer's
known [nested timestamp basis](#what-is-a-weka-trace); relative producer timestamps
are supported and canonicalized before replay.

Local workers use the same performance clock as the controller for dependency
timing. Kubernetes workers calibrate their clock offset before dispatch.
See [finite replay on Kubernetes](../kubernetes/workflow.md#finite-agentic-replay)
for deployment and troubleshooting.

#### YAML configuration

The same run can be expressed in a [YAML configuration file](yaml-config.md):

```yaml
# finite-replay.yaml
schemaVersion: "2.0"
random_seed: 42

benchmark:
  model: claude-opus-4-5-20251101
  endpoint:
    url: http://localhost:8000
    type: chat
    streaming: true
  dataset:
    type: file
    path: artifacts/kv-cache-tester/traces/
    format: weka_trace
    sampling: sequential
  phases:
    - name: profiling
      type: concurrency
      concurrency: 2
      agenticReplayLifecycle: finite
  artifacts:
    raw: true
```

```bash
aiperf profile --config finite-replay.yaml
```

Use your served model name, and set `benchmark.tokenizer.name` if that name does not
resolve a tokenizer. There is no `requests`, `duration`, or `sessions` stop
condition: the finite root pool defines completion. If the config contains
multiple profiling phases, each must use the finite lifecycle.

#### Supported settings

Finite replay rejects settings that truncate the workload or change its timing:

| Setting | Finite replay behavior |
|---|---|
| Phase type | Requires a profiling concurrency phase. Request-rate and fixed-schedule phases are rejected. |
| Stop conditions | Omit request counts, benchmark duration, and session limits, including YAML `sessions: all`. |
| Warmup | Explicit warmup phases, cache-warmup duration, and agentic warmup grace settings are rejected. Finite mode does not synthesize trajectory warmup. |
| Ramps and phase transitions | Concurrency/prefill ramps, burst phase starts, and seamless phases are rejected. |
| Cancellation | Request-cancellation testing with a nonzero rate is rejected. |
| Dataset wrapping | `allow_dataset_wrap` must remain disabled. Each eligible root is admitted once. |
| Delay changes | Omit trace, inter-turn, and global idle-gap caps, replay speedup, `--ignore-trace-delays`, and `--use-think-time-only`. |
| Endpoint and transport | Requires HTTP without a polling workflow. Custom HTTP plugins must implement the [transport boundary callbacks](../plugins/plugin-system.md#endpoint-and-transport-categories). |

The `agentx` and `inferencex-agentx-mvp` presets configure steady-state replay.
Their warmup, duration, and idle-gap settings conflict with finite replay. Use
the plain Weka command or YAML above rather than adding the finite flag to a
scenario command. A finite replay run does not follow the AgentX submission
recipe.

#### Failures and troubleshooting

Configuration and graph validation reject unsupported controls, invalid
timestamps, missing or cross-root dependencies, and dependency cycles before
replay traffic starts. Fix the named setting or trace entry rather than
removing its dependency to make the run proceed.

During replay, a failed request in any admitted tree, including a background
child, fails the finite run. Missing HTTP-start/EOF events or invalid transport
timestamps also fail the run. Dependent turns are not released as if the request
had succeeded, and the failed lane is not recycled into a new root.

Long recorded gaps can leave the run idle while future requests are scheduled.
Finite mode preserves those gaps. Check the trace timestamps and pending work
before treating a quiet interval as a stall. On Kubernetes, also check
[worker clock calibration](../kubernetes/debug-command.md#finite-replay-workers-do-not-become-ready).

Keep the logs and per-request records when investigating a failed run. Final
exports can be unavailable if every request fails; see
[records from failed runs](working-with-profile-exports.md#records-from-failed-runs).

#### Response-body EOF in exports

HTTP requests record the client-side response-body EOF separately as
`metadata.response_body_eof_ns` in `profile_export.jsonl`, including fully read
error responses and ordinary profiling. Finite replay still requires success
before accepting EOF as a completion dependency. With
`--export-level raw`, `profile_export_raw.jsonl` also contains
`response_body_eof_perf_ns`, in the same worker monotonic clock domain as
`start_perf_ns`. The existing `request_end_ns` and last raw SSE event retain
their existing meanings. Client HTTP start is a request invocation boundary;
EOF is receipt of the response body, not the engine's final token.
See [response-body timing examples](working-with-profile-exports.md#response-body-timing)
for successful requests, HTTP errors, and missing EOF.

### Directory vs Single File

Both work:

```bash
# Directory of trace JSON files
aiperf profile ... --input-file artifacts/kv-cache-tester/traces/

# Single trace
aiperf profile ... --input-file artifacts/kv-cache-tester/traces/trace_0001.json
```

### Filtering

Standard trace filters apply:

- `--synthesis-max-isl <N>`: drop any request whose input length exceeds N tokens. Subagents whose preceding parent turn is filtered out are dropped; subagents whose only-following parent turn is filtered out fall back to background branches (no anchor turn to wait on).
- `--synthesis-max-osl <N>`: cap any request's `max_tokens` to N.
- `--fixed-schedule-start-offset` / `--fixed-schedule-end-offset`: time window on the outer `t` field.

---

## Loading From HuggingFace (No Download Required)

If you don't already have the trace corpus on disk, SemiAnalysis-published HuggingFace mirrors are available and can be pulled directly by AIPerf with a single flag:

- [`semianalysisai/cc-traces-weka-no-subagents-051826`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-no-subagents-051826) — pinned no-subagents current corpus: 98 traces, **main-agent only** (all `WekaSubagentEntry` blocks stripped at publication time). This is also the legacy/default target for the plain `semianalysis_cc_traces_weka` alias.
- [`semianalysisai/cc-traces-weka-061526`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-061526) — pinned historical full-context corpus (alias `semianalysis_cc_traces_weka_061526`): 233 v7 traces with full subagent fan-out.
- [`semianalysisai/cc-traces-weka-061526-256k`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-061526-256k) — 232-trace historical 256k-capped sibling (alias `semianalysis_cc_traces_weka_061526_256k`).
- [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) — pinned current full-context corpus (alias `semianalysis_cc_traces_weka_062126`): 393 v7 traces with full subagent fan-out (parent + child SPAWN/JOIN topology). This is the canonical AgentX MVP corpus.
- [`semianalysisai/cc-traces-weka-062126-256k`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k) — 393-trace 256k-capped sibling (alias `semianalysis_cc_traces_weka_062126_256k`). Requests over the cap are filtered while surviving recorded timing and subagent overlap are preserved.

```bash
aiperf profile \
    --url localhost:8000 \
    --model claude-opus-4-5-20251101 \
    --model claude-haiku-4-5-20251001 \
    --endpoint-type chat \
    --streaming \
    --public-dataset semianalysis_cc_traces_weka_with_subagents \
    --fixed-schedule
```

Use `semianalysis_cc_traces_weka_no_subagents` if you want the main-agent-only corpus instead. The plain `semianalysis_cc_traces_weka` tag is a legacy/default pinned alias for the current no-subagents corpus.

On first run, the full corpus downloads upfront and is cached locally by the HuggingFace `datasets` library; subsequent runs reuse the cache. Both datasets are public — no HuggingFace authentication or token is required.

> **`--num-dataset-entries` is optional for Weka loaders.** When omitted, the HF Weka loader has no entry-count cap; `--max-context-length` can still filter traces. Pass an explicit entry count to select a subset after context-length filtering. Conversation-count and request-count fallbacks do not cap the HF Weka corpus. When selection constraints are applied, the INFO summary reports scanned, rejected, eligible, and loaded trace counts.
>
> The file-based `--input-file <dir-or-file>` path applies context-length filtering, then selects only the first eligible traces up to the effective entry limit before reconstruction. The limit comes from an explicit `--num-dataset-entries`, otherwise `--num-conversations`, otherwise `--request-count`. If none is explicitly set, there is no entry-count cap. Unselected traces cannot participate in replay.

The HuggingFace path and the file-based `--input-file` path produce **byte-identical conversations** for the same source rows because the public-dataset loader is a thin wrapper that delegates 100% of trace reconstruction (hash_id replay, per-trace model mapping, branch + spawn-join topology, delay capping, parallel reconstruction) to the same `WekaTraceLoader.convert_to_conversations()` used by `--input-file`. There is one source of truth for trace reconstruction.

### File-Based vs HuggingFace: Which to Use

| Path | When to use |
|---|---|
| `--input-file <dir-or-file>` (file-based) | You already have a local trace directory, you need offline runs (no outbound network), or you're developing/debugging the loader against a specific subset of traces. |
| `--public-dataset semianalysis_cc_traces_weka_no_subagents` (HuggingFace, no subagents) | Pinned no-subagents current corpus for benchmarks where you want a single linear agent stream per trace and don't care about parent/child fan-out. 98 traces. |
| `--public-dataset semianalysis_cc_traces_weka` (HuggingFace, legacy/default no-subagents alias) | Legacy/default pinned alias for the same current no-subagents corpus as `semianalysis_cc_traces_weka_no_subagents`. |
| `--public-dataset semianalysis_cc_traces_weka_with_subagents` (HuggingFace, with subagents) | Rolling with-subagents alias tracking the current default corpus (062126) for zero-setup runs with full subagent SPAWN/JOIN topology. 393 traces. |

Existing Weka tunables work identically in both paths: `--synthesis-max-isl`, `--synthesis-max-osl`, `--inter-turn-delay-cap-seconds`, `--trace-idle-gap-cap-seconds`, `--ignore-trace-delays`, `--use-think-time-only`, `--cache-bust`, the per-trace model rewriting rules below — same flags, same behavior, same output bytes on the wire. `--trace-idle-gap-cap-seconds` is a runtime AgentX watchdog and does not rewrite either loader's dataset timestamps. For `--scenario inferencex-agentx-mvp`, the validator accepts a with-subagents `--public-dataset` alias or `weka_hf` constrained to `semianalysisai/cc-traces-weka-062126` for `submission_valid: true`; a local `weka_trace` directory requires `--unsafe-override` (stamps `submission_valid: false`) because corpus identity is not fingerprintable; it does not accept the no-subagents aliases. That scenario permits an explicit `--trace-idle-gap-cap-seconds`, forbids the per-turn `--inter-turn-delay-cap-seconds`, and retains the global `--system-idle-gap-cap-seconds` guard.

For newly published compatible HuggingFace Weka trace corpora, pass `--hf-weka-dataset <repo>` — it auto-selects the neutral `weka_hf` loader (passing `--public-dataset weka_hf` explicitly is equivalent):

```bash
aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --hf-weka-dataset semianalysisai/cc-traces-weka-062126 \
    --streaming \
    --url localhost:8000
```

Use the pinned `semianalysis_cc_traces_weka...` aliases, including the plain `semianalysis_cc_traces_weka` alias, when you want the exact corpus named by that alias. Use `weka_hf` when testing a new compatible `semianalysisai/cc-traces-weka-*` release before deciding whether it deserves a pinned alias. For AgentX MVP runs, generic `weka_hf` is valid only with `--hf-weka-dataset semianalysisai/cc-traces-weka-062126`; other `weka_hf` repos are rejected by the scenario validator.

A tokenizer is required in both paths (the prompt is reconstructed from `hash_ids`); pass `--tokenizer <name-or-path>` if your `--model` doesn't resolve a default tokenizer.

---

## Replay Timing Controls

By default, AIPerf auto-enables `--fixed-schedule` for trace datasets — turns are sent at their recorded timestamps, subagents run in parallel, and the parent waits on `SPAWN_JOIN`. The Quick Start above is what you want for most cases. Selecting [finite agentic replay](#finite-agentic-replay) instead uses its concurrency phase and transport dependencies; do not add `--fixed-schedule` to that command.

If you need different replay pacing, several flags are available (recent additions, all weka-trace-aware):

| Flag | What it does |
|---|---|
| `--no-fixed-schedule` | Opt out of the auto-enabled fixed-schedule. Turns dispatch at whatever pace your other timing flags imply (concurrency, request rate, `agentic_replay`, etc.) instead of the recorded `t` timestamps. |
| `--ignore-trace-delays` | Strip per-turn timestamps and inter-turn delays at load time — every turn becomes back-to-back. Mutually exclusive with `--use-think-time-only`. |
| `--use-think-time-only` | Inter-turn delay uses only the trace's recorded `think_time` (client-side wait before each request), not `t_curr - t_prev` (which would include the original server's response time). Useful when your server is faster or slower than the recording — you don't want it punished or rewarded for the *previous* server's latency. Mutually exclusive with `--ignore-trace-delays`. Has no effect under fixed schedule (recorded timestamps drive dispatch), so passing it suppresses auto-promotion; an explicit `--fixed-schedule` still wins. |
| `--inter-turn-delay-cap-seconds <S>` | Clamp any single inter-turn delay to at most `S` seconds. Defaults to `None` (no clamp); pass `60` to cap "coffee-break" gaps in real coding traces. |

`--no-fixed-schedule` is the opt-out from the auto-promotion described above:
pass it to replay the trace under `--concurrency` or `--request-rate` instead
of the recorded timestamps. It only opts out of auto-promotion for
trace datasets. If you also pass explicit `--fixed-schedule`, fixed schedule
still wins (both flags can be set; there is no startup mutex error).

### `agentic_replay` Timing Mode

For multi-turn steady-state benchmarking with sampler-driven recycle (honors
`sampling_strategy`) and trajectory-based warmup (the agent-load-generation
pattern AgentX MVP requires), AIPerf has a dedicated timing mode: `agentic_replay`.
The `agentx` and `inferencex-agentx-mvp` scenarios select it for steady-state
replay. [Finite replay](#finite-agentic-replay) selects it directly with
`--agentic-replay-lifecycle finite`, without a scenario. For a steady-state
AgentX run:

```bash
aiperf profile \
    --scenario inferencex-agentx-mvp \
    --input-file artifacts/kv-cache-tester/traces/ \
    --custom-dataset-type weka_trace \
    --unsafe-override \
    --concurrency 50 \
    --benchmark-duration 900 \
    ...
```

Local `weka_trace` under the scenario always needs `--unsafe-override`
(stamps `submission_valid: false`). For a valid submission, use a pinned
`--public-dataset` with-subagents alias instead — see [InferenceX AgentX MVP](agentx-mvp.md).

For the full mechanics (trajectory selection, recycle queue, warmup barrier) and the locked submission rules on top, see [InferenceX AgentX MVP](agentx-mvp.md).

### Cache-Bust Markers

AIPerf can inject a unique per-play marker according to the `--cache-bust`
target (`system_*` / `first_turn_*`), so recycled plays of the same trace
produce different prompt bytes and don't progressively warm the server's
KV-cache prefix as the run goes on. Pass `--cache-bust system_prefix` (or
`system_suffix` / `first_turn_prefix` / `first_turn_suffix`) to enable it.
The default is `none` (no marker injected).

The marker looks like `[rid:8a3f2c1b9e7d]` and is derived deterministically within a run from the auto-generated benchmark ID, the trace's recycle count, the trajectory index, and the trace ID — same trace, same recycle pass, same marker for every turn in that play. Markers differ across runs (the benchmark ID is a fresh UUID each time).

This is locked on for the AgentX MVP scenario — auto-injected as `first_turn_prefix` when you don't pass `--cache-bust` yourself, and any explicit conflicting value is rejected at startup. Outside that scenario it's optional and defaults to `none`.

A few details worth knowing if you're using `--cache-bust` outside the scenario:

- **Compatibility is checked at startup.** `--cache-bust` works with every timing mode when endpoint plugin metadata sets `supports_cache_bust=true` (currently `--endpoint-type chat`, `responses`, or Anthropic `messages`). Other endpoint types error before the run starts with a message naming the offending flag, rather than silently dropping the marker.
- **Multimodal turns are supported.** When a turn carries images or audio alongside text, the marker is added as a new `{type: "text", text: "<marker>"}` content part at the start (prefix) or end (suffix) of the parts list; existing text/image/audio parts pass through untouched.
- **`system_*` falls back to the first user turn when there's no system message.** If a trace has no system role anywhere (neither a conversation-level system message nor a `raw_messages[0].role=='system'`), `--cache-bust system_prefix` and `system_suffix` route the marker to the first user turn with the same orientation (prefix stays prefix, suffix stays suffix). Like `first_turn_*`, that injection runs on every credit and is idempotent (it will not stack the marker). A one-shot WARN is logged when the session has an empty `turn_list` and the marker cannot be placed at all.
- **Incompatible with `payload_bytes` workloads.** AIPerf's pre-encoded mmap fast path bypasses the per-request rendering that injection needs. If your dataset would otherwise pick the `PAYLOAD_BYTES` format, AIPerf refuses the run with a clear error rather than silently dropping markers. Either drop `--cache-bust` or use a workload that goes through the normal compose path.

If you're tracking how the marker contributes to the **wire-token total** the model actually sees, see [Input Sequence Length (ISL) Tokenization](../reference/isl-tokenization.md). With `--apply-chat-template`, AIPerf compensates the synthetic prompt budget for the marker's token cost so `--isl N` lands on `N` tokens at the wire after the chat template wraps it.

---

## Per-Trace Model Rewriting

The WEKA corpus was captured against specific models (typically Claude Opus for the agent and Claude Haiku for subagents). You don't have to serve those exact models to replay it. AIPerf rewrites every request's `model` field at load time to whatever you pass via `--model`.

The mapping is built **per trace**, in this order:

1. The trace's **main model** — the `model` of the first parent (non-subagent) request, falling back to the first request of the first subagent for parent-less traces — maps to your **first** `--model`.
2. Other distinct models in the trace map to your **second**, **third**, … `--model` in **first-appearance order**.
3. If a trace has more distinct models than you passed `--model` values, the mapping wraps with modulo (so every request still resolves to one of your configured models).

Practical implications:

- **One `--model`**: every request — parent, subagents, all of it — gets routed to that one model.
- **Two `--model` values**: a typical Opus-parent + Haiku-subagent trace replays with parent → first model, subagent → second model. Same shape as the recording, just relabeled.
- **Multi-model traces against fewer configured models**: extras reuse the configured list from the start. This is intentionally lossy (you asked for fewer routes) but the run still completes.
- **Trace's own `models` list is ignored** — the mapping is built from per-request `model` fields, not the trace-level metadata field.

The mapping is rebuilt for every trace independently, so a corpus with mixed-model and single-model traces all work side-by-side under one `--model` set.

---

## What Gets Replayed

Per turn:

- **Prompt** is synthesized deterministically from the recorded `hash_ids` via the shared `hash_ids -> token sequence -> decoded prompt` pipeline, so cache structure is preserved across runs.
- **Model** is rewritten via a per-trace mapping (see [Per-Trace Model Rewriting](#per-trace-model-rewriting)) — the trace's per-request `model` field is used to *pick which* configured model gets sent for that request, not as the routing model itself.
- **Max tokens** comes from the `out` field (after `--synthesis-max-osl` capping).
- **Timing** preserves the recorded `t` field for `--fixed-schedule`. By default, inter-turn `delay` is computed as `t_n - t_{n-1}`. With `--use-think-time-only`, `delay` instead uses the recorded per-request `think_time`. With `--ignore-trace-delays`, both `timestamp` and `delay` are stripped at load time; note this flag (and `--use-think-time-only`) opts the run out of fixed-schedule auto-promotion, since both say the recorded timeline should not be replayed — under fixed schedule the recorded timestamps drive dispatch and neither flag could take effect. See [Replay Timing Controls](#replay-timing-controls) above.
- **Input kind** classifies what produced each turn's new input, surfaced as `Turn.input_kind` (`tool_result` or `user_input`). The own-turn `input_types` field decides when recorded (a `tool_result` membership marks a machine-paced agentic-loop continuation; `text`/multimodal marks genuine user/agent input); otherwise the previous request's `stop` reason is the fallback (`tool_use` is always answered by a tool result). Traces recorded before these fields existed classify as `None` and replay exactly as before.
- **Tool-shaped messages** (opt-in, `AIPERF_DATASET_WEKA_TOOL_SHAPED_MESSAGES=true`): turns classified `tool_result` are sent in the OpenAI tool-call wire shape -- the same-delta assistant message carries a synthetic `tool_calls` entry and the turn's new input becomes a `role: "tool"` message (content text unchanged). Exercises the server's tool-message chat-template path at the cost of exact ISL fidelity, since tool messages tokenize differently than plain user text. A conversation's own turn 0 falls back to the plain user shape automatically (a forked child's turn 0 keeps the parent's message layout in the shape it was sent); legacy traces without the tool signal are unaffected. Shaping is decided once, at the turn's first emission: a `reset_context` full re-emission reproduces exactly the shape (and synthetic call id) each turn was first sent with, never reshaping already-sent context.

The trace's recorded `type: "s"` (streaming) vs `type: "n"` (non-streaming) is independent of how AIPerf sends the request — the transport is controlled by `--streaming`. Both types are replayed identically.

---

## Flattened-Agent Detection

Many captures record parallel agent fan-outs (e.g. Workflow-tool agents, which carry no agent-id header) as **flat top-level requests** interleaved with the real main agent's turns, instead of nested `type: "subagent"` entries. Replaying that stream as one conversation collapses the recorded concurrency and forces context resets at every interleave boundary.

The loader detects these hidden agents from `hash_ids` longest-common-prefix (LCP) evidence and splits them into per-agent child conversations:

- **Chain**: a request whose hash list fully extends a chain's tail, starts after that tail's interval ends, and runs on the same model is that agent's next turn.
- **Join seam**: a request that keeps only a prefix of a tail (compaction / context edit) is the same agent's continuation **iff** the longer state is never touched again — otherwise:
- **Spawn**: the request is a separate agent forked from the shared prefix and becomes a child conversation linked with SPAWN/SPAWN_JOIN like a proper subagent. Each spawned chain is then **classified** to choose its session-id marker:
  - `<trace_id>::fa:NNN` — a solo agent (the default).
  - `<trace_id>::wg:{group}_{member}` — a **parallel worker-group** member: a coordinated parallel fan-out requires BOTH a shared spawned context AND actual concurrency. Workers that forked from shared context (`fork.depth > 0`) are scoped by their fork point (`fork.parent_chain` + `fork.fork_outer_idx`), then within each scope split into connected components of **overlapping active `[t0, t1)` intervals**; a component with at least `AIPERF_DATASET_WEKA_WORKER_GROUP_MIN` (default 3) members is one group. `group` = the concurrent fan-out, `member` = index within it by start time. Both gates matter: the fork-point scope keeps unrelated fan-outs apart (pure interval overlap would bridge a busy trace into one blob), and the overlap split drops members that share the fork point but never actually run concurrently. Keying instead on the first context block would be wrong — block-0 is the shallow common root (~system prompt) shared by nearly every worker in a session.
  - `<trace_id>::aux:NNN` — an **auxiliary sidecar**: a short one-shot (at most `AIPERF_DATASET_WEKA_AUX_MAX_REQUESTS` requests) from a small fresh context, or on a different model than the main agent (e.g. a Haiku WebFetch summary under an Opus agent). A tool-issued call, not an agent.
  - Reduction sidecars — same-model single large-input / short-output one-shots (context compaction, subagent-result summary, or tool-output digest) are emitted as ordinary `<trace_id>::aux:NNN` conversations; governed by `AIPERF_DATASET_WEKA_AUX_REDUCTION_OSL_MAX` / `AIPERF_DATASET_WEKA_AUX_REDUCTION_RATIO`.

  Precedence is auxiliary > reduction > worker-group > solo agent. Set `AIPERF_DATASET_WEKA_AUX_MAX_REQUESTS=0`, `AIPERF_DATASET_WEKA_AUX_REDUCTION_OSL_MAX=0`, or `AIPERF_DATASET_WEKA_WORKER_GROUP_MIN=0` to disable each arm (matching chains fall back to `::fa:`).

### Nested Detection Inside Subagents

The same detection runs **nested** on every `type: "subagent"` entry's inner requests, because real captures flatten fan-outs inside subagents too (on the 060826 corpus, 615 subagent entries hide ~3.1k distinct context chains — mostly one-shot disjoint utility calls, plus genuine parallel forks and compaction seams). Per entry:

- The chain containing the subagent's first retained request keeps the `<trace_id>::sa:<agent_id>` session id and the entry's declared `tool_tokens`/`system_tokens`.
- Every spawned inner chain becomes a sibling child `<trace_id>::sa:<agent_id>:fa:000`, `:fa:001`, ... under the subagent's existing SPAWN branch, sharing its SPAWN_JOIN anchor. The same classification as the top level applies, so a spawned inner chain may instead carry `:wg:NNN` (worker-group) or `:aux:NNN` (sidecar, including reductions). A spawned chain inherits the declared tool/system prefix only when its first request provably starts with the same declared-prefix blocks as the main chain (the system role is never fabricated).
- Each chain child **dispatches at its recorded offset from the spawn** (chain start offsets reach minutes on real corpora; the branch orchestrator sleeps them out — see [DAG Benchmarking](../benchmark-modes/dag.md)). Recorded parallelism is preserved structurally: a chain can never contain two temporally overlapping requests, so concurrent recorded requests always land in separate sibling sessions.
- Inner requests without `hash_ids` carry no LCP evidence and ride the main chain in time order — a fully evidence-less subagent is exactly one sequential child.

```mermaid
flowchart LR
    subgraph recorded [Recorded flat stream]
        M1["main t=0<br/>[1,2,3]"] --> W1["worker A t=2<br/>[1,2,50,51]"] --> W2["worker B t=2.5<br/>[1,2,60,61]"] --> M2["main t=9<br/>[1,2,3,4,5]"]
    end
    subgraph replayed [Replayed structure]
        R1["main turn 0"] -->|SPAWN| A0["fa:000 (worker A)"]
        R1 -->|SPAWN| B0["fa:001 (worker B)"]
        R1 --> R2["main turn 1<br/>SPAWN_JOIN fa:001"]
        R2 --> R3["main turn 2<br/>SPAWN_JOIN fa:000"]
    end
    recorded -.->|LCP chain detection| replayed
```

Details worth knowing:

- **One hash namespace per trace file.** `hash_id_scope: "local"` is enforced for everything in a file — root, subagent children, and detected chains share one decode scope, so the same `hash_id` yields identical tokens everywhere and the server observes the genuine shared prefixes. The theoretical prefix-cache metric uses one shared per-trace seen-set in global time order for the same reason.
- **Shared hash ID objects.** Within each trace, repeated `hash_ids` values are stored as one `int` object, which cuts dataset preparation memory on large corpora. Values, order and serialization are unchanged.
- **Setup prefix ("keep the longer one").** The latest captures declare `tool_tokens: 0` / `system_tokens: 0`, so the system-segment boundary is derived empirically per namespace group (the LCP over member chains' first requests) and the longer of declared vs observed wins. Every turn 0 in a group places the system|user boundary at the same block offset, which keeps rendered prompts byte-shared across conversations.
- **Child turn 0 keeps the parent's message layout.** A child's first request splits the hash prefix it shares with the parent turn it forked from (a detected chain from its fork point, a subagent from the root turn that spawns it) into the same roles and message boundaries, then adds the rest as one user message. Each message holds the child's own decoded blocks, so the tokens and their count are the same as in the flat form; only the message boundaries change. A message can end inside a block, and a partial block holds the first tokens of its own hash. So the rendered prompt keeps the parent's shared prefix, except where tool shaping moves an assistant call without its result into the child's user message. Turn 0 keeps the flat form when the shared prefix ends inside the parent's first message, or when inheriting could end a request with an assistant message. `AIPERF_DATASET_WEKA_FORK_PARENT_MESSAGES=false` restores the old flattened form.
- **Same-model rule.** A chain is only ever continued by requests of the same model; cross-model attachment is always a spawn (a Haiku worker reading Opus context is a different agent).
- **Escape hatch.** `AIPERF_DATASET_WEKA_SPLIT_FLATTENED_AGENTS=false` disables detection at **both** layers: all top-level requests serialize into one root conversation, and each subagent entry emits exactly one child with its inner requests in time order.

Log lines to look for: per trace `detected N agents (...)`, the corpus summary `flattened-agent detection split N trace(s) into M extra agent chain(s) (...)`, and per-chain fork detail (true fork parent and depth) at DEBUG.

---

## Related Tutorials

- [InferenceX AgentX MVP](agentx-mvp.md) — the SemiAnalysis multi-turn agentic-coding benchmark scenario built on this corpus.
- [DAG Benchmarking (Sub-Agents)](../benchmark-modes/dag.md) — the gating mechanism subagent support relies on.
- [Fixed Schedule](fixed-schedule.md) — precise timestamp-based execution.
- [Trace Benchmarking](../benchmark-modes/trace-replay.md) — general deterministic workload replay.
- [Input Sequence Length (ISL) Tokenization](../reference/isl-tokenization.md) — how `--isl` is reconciled across bare-text, chat-template wrapping, and cache-bust marker overhead.
- [ISL Budget Compensation Derivation](../reference/isl-budget-compensation.md) — the math behind chat-template overhead compensation in the synthetic composer.
