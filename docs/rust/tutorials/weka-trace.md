<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Replaying Agentic Coding Sessions with Weka Traces

Benchmark your LLM inference server with real-world agentic coding sessions captured via the [Weka KV-Cache-Tester](https://github.com/callanjfox/kv-cache-tester) research project. These traces preserve per-request timing, cache-block hash IDs (for KV-cache-aware replay), and nested subagent topology.

> **Looking for the SemiAnalysis InferenceX AgentX-MVP submission flow?** That benchmark is built on this corpus with extra rules locked in. See [InferenceX AgentX MVP](../../tutorials/agentx-mvp.md) — the scenario preset (`--scenario inferencex-agentx-mvp`) bundles the AgentX rules into a single flag on top of the loader documented here.

---

## What Is a Weka Trace?

Each trace file is a single JSON object describing one coding conversation:

- `requests` is an ordered list of normal API calls (`type: "n"`), streaming API calls (`type: "s"`), and subagent markers (`type: "subagent"`).
- Each normal/streaming request carries `hash_ids` (KV-cache block identifiers) used to simulate cache reuse during replay.
- Subagent markers point at nested sub-conversations — AIPerf replays them as separate concurrent child sessions that the parent waits on before resuming.

AIPerf maps the format directly onto its DAG datastructure:

- One root `Conversation` per trace file.
- One or more child `Conversation`s per `type: "subagent"` entry. The same hash-id LCP chain detection used for flat top-level fan-outs (see below) runs nested on each subagent's inner requests: the subagent's own thread keeps session id `<trace_id>::sa:<agent_id>`, and every detected inner chain (a one-shot disjoint call, a parallel fork of the subagent's context, or a flattened worker thread) becomes a sibling child with `<trace_id>::sa:<agent_id>:fa:000`, `:fa:001`, ... (or `:wg:`/`:aux:` per the classification below) — each dispatched at its recorded offset from the spawn. Inner requests without `hash_ids` stay on the subagent's main chain in time order.
- A `SPAWN` branch on the parent's preceding turn; a `SPAWN_JOIN` prerequisite on the parent's following turn. Three nuances: (a) subagents with no preceding parent turn are dropped (logged at load time); (b) subagents with no following parent turn become background branches with no `SPAWN_JOIN` prerequisite (the parent doesn't wait); (c) adjacent subagents sharing the same `(preceding, following)` anchors collapse into one multi-child branch.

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
    --fixed-schedule
```

Whatever you pass to `--model` becomes the model the server actually sees. Trace requests are rewritten to use your configured model(s) — the trace's recorded model names don't have to match what you're serving. See [Per-Trace Model Rewriting](#per-trace-model-rewriting) below for how multi-model traces map onto multiple `--model` values.

The `--fixed-schedule` flag replays requests at their recorded timestamps; subagents run in parallel and the parent's next turn waits until they complete.

With `--replay-engine trajectory` (the default), traces whose reconstruction resets context
(including unchanged retry windows) are **Chat-only**: use `--endpoint-type chat`.
A reset replaces prior messages and live replies while preserving the tree's
cache-bust marker on the replacement window. The Responses endpoint is refused
at preparation for these traces, because server-side response-ID chaining could
otherwise retain the discarded history. Trajectory-engine prepared archives are not
restorable; replay these traces from their original input instead.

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

- `--synthesis-max-isl` is not supported by native WEKA replay on either semantics arm and is rejected before loading. Use `--max-context-length <N>` to filter whole traces by peak input-plus-output length instead; this is not per-request input filtering.
- `--synthesis-max-osl <N>`: cap top-level and recovered flat-chain requests' `max_tokens` to N. Nested subagent requests retain their recorded output length.
- `--fixed-schedule-start-offset` / `--fixed-schedule-end-offset`: time window on the outer `t` field.

---

## Loading From HuggingFace (No Download Required)

If you don't already have the trace corpus on disk, SemiAnalysis-published HuggingFace mirrors are available and can be pulled directly by AIPerf with a single flag:

- [`semianalysisai/cc-traces-weka-no-subagents-051826`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-no-subagents-051826) — no-subagents corpus, **main-agent only** (subagent entries stripped at publication time). The plain `semianalysis_cc_traces_weka` and `semianalysis_cc_traces_weka_no_subagents` aliases resolve to it; both are unpinned and track the repository's default branch, so the corpus they resolve can move.
- [`semianalysisai/cc-traces-weka-061526`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-061526) — pinned full-context corpus (alias `semianalysis_cc_traces_weka_061526`) with full subagent fan-out.
- [`semianalysisai/cc-traces-weka-061526-256k`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-061526-256k) — 256k-capped sibling (alias `semianalysis_cc_traces_weka_061526_256k`).
- [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) — pinned full-context corpus (alias `semianalysis_cc_traces_weka_062126`) with full subagent fan-out (parent + child SPAWN/JOIN topology). This is the canonical AgentX MVP corpus, and the rolling `semianalysis_cc_traces_weka_with_subagents` alias resolves to this repository.
- [`semianalysisai/cc-traces-weka-062126-256k`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k) — 256k-capped sibling (alias `semianalysis_cc_traces_weka_062126_256k`; rolling alias `semianalysis_cc_traces_weka_with_subagents_256k`). Requests over the cap are filtered while surviving relative timestamps and subagent overlap are preserved.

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

Use `semianalysis_cc_traces_weka_no_subagents` if you want the main-agent-only corpus instead. The plain `semianalysis_cc_traces_weka` tag is the default alias for that same corpus; like `semianalysis_cc_traces_weka_no_subagents` it is **unpinned** and follows the repository's default branch, so use a date-locked key when you need a fixed corpus.

On first run, the full corpus downloads upfront and is cached locally by the HuggingFace `datasets` library; subsequent runs reuse the cache. Both datasets are public — no HuggingFace authentication or token is required.

> **`--num-dataset-entries` is optional for Weka loaders.** When omitted, the HF Weka loader loads the full corpus. Pass an explicit value only when you want a subset. (The file-based `--input-file <dir>` path always loads every JSON file it finds.)

> **A pinned key downloads the whole `traces.jsonl` before trimming.** Every pinned key — the date-locked `semianalysis_cc_traces_weka_061326` / `..._061526` / `..._062126` keys, `weka_cc_traces_062126`, their `_256k` siblings, and the six `..._with_subagents_060226` / `060526` / `060826` keys — pins a HuggingFace revision, and a pinned source reads the repository artifact: the loader transfers the whole file (0.30–1.55 GB for these corpora) and only then applies `--num-dataset-entries`. On a **cold** cache a small-`--num-dataset-entries` smoke run therefore still pays the full download; once the local cache holds the commit-addressed file, a repeat run reads only the leading rows it needs from the local copy, so the transfer is a first-run cost rather than a per-run one. `AIPERF_DATASET_HF_ROUTE` does not avoid the transfer — `viewer`, `artifact` and `auto` all read the pinned artifact. To keep a small run on the paged Dataset Viewer, use one of the four unpinned rolling aliases (`semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents`, `semianalysis_cc_traces_weka_with_subagents`, `semianalysis_cc_traces_weka_with_subagents_256k`) or name a corpus yourself with `--hf-weka-dataset <repo>`. The pin is also the one condition that can fail outright: if that commit becomes unavailable, the run errors naming `<repo>@<sha>` with no Viewer fallback, and `--hf-revision <sha>` overrides the catalog pin on the key you already use.

Within the selected native semantics arm, HuggingFace and file-based sources use the same trace reconstruction and timing policy: the graph arm uses the WEKA graph compiler, while the trajectory arm uses the AgentX reconstruction. Equivalent source rows and replay settings therefore follow the same per-turn controls regardless of source location. The two semantics arms are not byte-equivalent to each other; see the timing-policy differences below.

### File-Based vs HuggingFace: Which to Use

| Path | When to use |
|---|---|
| `--input-file <dir-or-file>` (file-based) | You already have a local trace directory, you need offline runs (no outbound network), or you're developing/debugging the loader against a specific subset of traces. |
| `--public-dataset semianalysis_cc_traces_weka_no_subagents` (HuggingFace, no subagents) | Rolling no-subagents alias for benchmarks where you want a single linear agent stream per trace and don't care about parent/child fan-out. Unpinned: it follows the repository's default branch. |
| `--public-dataset semianalysis_cc_traces_weka` (HuggingFace, default no-subagents alias) | Default rolling alias for the same corpus as `semianalysis_cc_traces_weka_no_subagents`, and unpinned for the same reason. |
| `--public-dataset semianalysis_cc_traces_weka_with_subagents` (HuggingFace, with subagents) | Rolling with-subagents alias (resolves to `semianalysisai/cc-traces-weka-062126`) for zero-setup runs with full subagent SPAWN/JOIN topology. |

The file and HuggingFace paths accept `--inter-turn-delay-cap-seconds` and `--use-think-time-only` on both `--replay-engine graph` and `trajectory`. `--ignore-trace-delays` is supported on both engines. Graph mode suppresses edge delays; ordinary trajectory mode nulls timestamp, delay, and api_time on main, subagent, and detected flat-chain turns, uses the turn-count warmup/profile split, and admits only the depth-0 root. Pre-cursor child streams and their unspawned joins are not replayed or held, while declarations at or after the cursor still fire causally. Fixed-schedule mode keeps recorded absolute offsets, so the flag is inert there. The `inferencex-agentx-mvp` scenario still rejects the flag under its recorded-timing lock. The per-turn cap clamps the recorded end-to-start idle gap (start-to-start gap minus the previous request's `api_time`), or the recorded `think_time` when selected. Zero sends continuation turns back-to-back; source timestamps, spawn anchors, and child join gates remain unchanged. `--trace-idle-gap-cap-seconds` is a per-tree PROFILING runtime watchdog, not a load-time rewrite of the recorded timeline. It does not disable a separately authored per-turn cap. `--synthesis-max-isl` is rejected early; see [Filtering](#filtering). For `--scenario inferencex-agentx-mvp`, the validator accepts a with-subagents `--public-dataset` alias or `weka_hf` constrained to `semianalysisai/cc-traces-weka-062126` for `submission_valid: true`; a local `weka_trace` directory requires `--unsafe-override` (stamps `submission_valid: false`) because corpus identity is not fingerprintable; it does not accept the no-subagents aliases. That scenario forbids per-turn delay caps and preserves the original Weka timeline at loading. It uses the global `--system-idle-gap-cap-seconds` guard and permits an optional per-tree PROFILING runtime watchdog via `--trace-idle-gap-cap-seconds`.

**Vocabulary.** `graph` names the compiled request model and the artifacts
built from it. *Graph mode* is the engine that `--replay-engine graph` selects:
the graph engine, the dataset compiled to one graph plan; *the graph engine*
and *the graph arm* mean the same engine. *Trajectory* and *the trajectory
arm* are the engine that `--replay-engine trajectory` selects: trajectory
replay, where each lane enters a recorded session tree at a point in time,
primes its history, replays and recycles (the agentic replay engine, built on
the AgentX reconstruction).

For newly published compatible HuggingFace Weka trace corpora, pass `--hf-weka-dataset <repo>` — it auto-selects the neutral `weka_hf` loader (passing `--public-dataset weka_hf` explicitly is equivalent):

```bash
aiperf profile \
    --model Qwen/Qwen3-0.6B \
    --endpoint-type chat \
    --hf-weka-dataset semianalysisai/cc-traces-weka-062126 \
    --streaming \
    --url localhost:8000
```

Use the `semianalysis_cc_traces_weka...` catalog aliases when you want the corpus that alias names: the date-locked keys are pinned to a fixed commit, while `semianalysis_cc_traces_weka`, `semianalysis_cc_traces_weka_no_subagents` and the two `semianalysis_cc_traces_weka_with_subagents` aliases are rolling and follow each repository's default branch. Use `weka_hf` when testing a new compatible `semianalysisai/cc-traces-weka-*` release before deciding whether it deserves a pinned alias. For AgentX MVP runs, generic `weka_hf` is valid only with `--hf-weka-dataset semianalysisai/cc-traces-weka-062126`; other `weka_hf` repos are rejected by the scenario validator.

A tokenizer is required in both paths (the prompt is reconstructed from `hash_ids`); pass `--tokenizer <name-or-path>` if your `--model` doesn't resolve a default tokenizer.

---

## Replay Timing Controls

Under fixed schedule, turns are sent at their recorded timestamps, subagents run in parallel, and the parent waits on `SPAWN_JOIN`. The Quick Start above is what you want for most cases. When AIPerf auto-enables fixed schedule for a `weka_trace` input (see [Which Engine Runs a `weka_trace` Dataset](#which-engine-runs-a-weka_trace-dataset)), the input is promoted **by type** rather than by probing the first record: its timing lives at `requests[].t` and it is normally given as a directory, so neither is visible to a first-record probe.

If you need different replay pacing, several weka-trace-aware flags are available:

| Flag | What it does |
|---|---|
| `--no-fixed-schedule` | Opt out of the auto-enabled fixed-schedule. Turns dispatch at whatever pace your other timing flags imply (concurrency, request rate, `agentic_replay`, etc.) instead of the recorded `t` timestamps. |
| `--ignore-trace-delays` | Supported on both engines: graph suppresses edge delays, while trajectory nulls timestamp, delay, and api_time and uses the turn-count warmup/profile split. Timestamp-less trajectory replay admits only the depth-0 root; pre-cursor child streams and unspawned joins are not replayed or held, while later declarations fire causally. Mutually exclusive with `--use-think-time-only`. Under fixed schedule the recorded timestamps drive dispatch, so this flag has no effect there; for `weka_trace` it therefore suppresses auto-promotion, and an explicit `--fixed-schedule` wins and the flag is ignored. |
| `--use-think-time-only` | Use recorded `think_time` (client-side wait before each request) instead of the default `max(0, t_curr - t_prev - api_time_prev)` end-to-start gap. When `think_time` is absent, retain that default gap. Apply any per-turn cap afterward. Mutually exclusive with `--ignore-trace-delays`. Has no effect under fixed schedule (recorded timestamps drive dispatch), so passing it suppresses auto-promotion; an explicit `--fixed-schedule` still wins. |
| `--inter-turn-delay-cap-seconds <S>` | Clamp any single inter-turn delay to at most `S` seconds. Unset by default (no clamp); pass `60` to cap "coffee-break" gaps in real coding traces. |

`--no-fixed-schedule` is the opt-out from the auto-promotion described above:
pass it to replay the trace under `--concurrency` or `--request-rate` instead
of the recorded timestamps. It only opts out of auto-promotion for
trace datasets. If you also pass explicit `--fixed-schedule`, fixed schedule
still wins (both flags can be set; there is no startup mutex error).

A fixed-schedule WEKA run executes on the graph arm. An explicit
`--replay-engine trajectory` cannot honor the recorded schedule and is rejected
before loading; omit the selector (the default) or pass `--replay-engine graph`.

### Which Engine Runs a `weka_trace` Dataset

`weka_trace` is the only dataset format with two engines behind one format
name, and the **default is the trajectory replay engine**
(`agentic_replay`), not the graph engine. Resolve the engine before you
measure anything:

| Authored condition | Engine |
| --- | --- |
| No `replay_engine` selector, no profiling `fixed_schedule` phase | **Trajectory** (`agentic_replay`) |
| No `replay_engine` selector, a profiling `fixed_schedule` phase exists | Graph |
| `--replay-engine graph` / `replay_engine: graph` | Graph |
| `--replay-engine trajectory` / `replay_engine: trajectory` | Trajectory, even when a fixed schedule exists (the run is then refused before loading) |

A profiling `fixed_schedule` phase is what flips the default, and the CLI
creates one automatically only for `aiperf profile` with `--input-file` naming
a local path or remote reference together with
`--custom-dataset-type weka_trace`. It never runs for `--config`,
`--scenario`, `--public-dataset`, `--hf-weka-dataset`,
`--no-fixed-schedule`, `--finite-replay`, `--ignore-trace-delays`,
`--use-think-time-only`, `--worker-groups N` with `N > 1`, or the Kubernetes
leaves `aiperf kube profile` and `aiperf kube generate`. So the
`--hf-weka-dataset` example above runs on the **trajectory** engine; only an `aiperf profile --input-file` corpus, whether
local or remote, is promoted. **The same trace therefore runs on the graph
engine from a local or remote `--input-file` CLI invocation and on the
trajectory engine from the HF/public dataset or from an equivalent Config-v2
file.** When a measurement has to be reproducible across those front ends,
author `replay_engine` explicitly, and author a `fixed_schedule` profiling
phase if you want the graph engine.

An unset `format` is a second silent selector: a `.json` file, or a
directory of `.json` files, whose content matches the WEKA shape is
detected as `weka_trace` and inherits the trajectory default. Pass
`--custom-dataset-type` (or `format` in Config-v2) rather than relying on
detection.

The two engines are not interchangeable measurements:

- The trajectory arm lowers to agentic lanes and drives the controller's
  agentic scheduler; the graph arm compiles the recorded trace into a graph
  input bundle and replays it whole.
- `--ignore-trace-delays` is supported on both engines, with graph edge-delay
  suppression on one arm and root-only timestamp-less replay on the other.
  `--finite-replay` remains trajectory-only and is refused on the graph arm.

### `agentic_replay` Timing Mode

For multi-turn steady-state benchmarking with sampler-driven recycle (honors
`sampling_strategy`) and trajectory-based warmup (the agent-load-generation
pattern AgentX MVP requires), AIPerf has a dedicated timing mode: `agentic_replay`,
which is the trajectory engine. For a `weka_trace` dataset it is selected as
described in [Which Engine Runs a `weka_trace` Dataset](#which-engine-runs-a-weka_trace-dataset)
(the default, or `--replay-engine trajectory`). `--scenario inferencex-agentx-mvp`
(the only built-in scenario that pins this mode) also locks it on:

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
`--public-dataset` with-subagents alias instead — see [InferenceX AgentX MVP](../../tutorials/agentx-mvp.md).

For the full mechanics (trajectory selection, recycle queue, warmup barrier) and the locked submission rules on top, see [InferenceX AgentX MVP](../../tutorials/agentx-mvp.md).

### Cache-Bust Markers

AIPerf can inject a unique per-play marker according to the `--cache-bust`
target (`system_*` / `first_turn_*`), so recycled plays of the same trace
produce different prompt bytes and don't progressively warm the server's
KV-cache prefix as the run goes on. Pass `--cache-bust system_prefix` (or
`system_suffix` / `first_turn_prefix` / `first_turn_suffix`) to enable it.
The default is `none` (no marker injected).

The marker looks like `[rid:8a3f2c1b9e7d]` and is derived deterministically within a run from the auto-generated benchmark ID, the trace's recycle count, the trajectory index, and the trace ID — same trace, same recycle pass, same marker for every turn in that play. Markers differ across runs because each run gets a fresh benchmark ID.

This is locked on for the AgentX MVP scenario — auto-injected as `first_turn_prefix` when you don't pass `--cache-bust` yourself, and any explicit conflicting value is rejected at startup. Outside that scenario it's optional and defaults to `none`.

A few details worth knowing if you're using `--cache-bust` outside the scenario:

- **Compatibility is checked at startup.** `--cache-bust` works with every timing mode on endpoints that provide cache-bust capability (`--endpoint-type chat`, `kserve_chat`, `responses`, or Anthropic `messages`). Other endpoint types error before the run starts with a message naming the offending flag, rather than silently dropping the marker.
- **Multimodal turns are supported.** When a turn carries images or audio alongside text, the marker is added as a new `{type: "text", text: "<marker>"}` content part at the start (prefix) or end (suffix) of the parts list; existing text/image/audio parts pass through untouched.
- **`system_*` falls back to the first user turn when there's no system message.** If a trace has no system message, `--cache-bust system_prefix` and `system_suffix` route the marker to the first user turn with the same orientation (prefix stays prefix, suffix stays suffix). Like `first_turn_*`, that injection is idempotent (it will not stack the marker).

If you're tracking how the marker contributes to client-side token accounting,
see [Input Sequence Length (ISL) Tokenization](../../reference/isl-tokenization.md).
The native counter reads the final wire body, so an injected marker contributes
to the measured ISL.

---

### Running Agentic Replay Across Worker Groups

Trajectory-engine `agentic_replay` (the default for a `weka_trace` dataset) runs
across several worker groups (`--worker-groups N`, or a Kubernetes job with
more than one worker pod) under `--dispatch centralized` only; `independent`
is refused with "agentic_replay requires centralized dispatch". It supports the plain HTTP transport with the `chat` endpoint only;
other transports and endpoints are refused at startup. The controller runs the agentic scheduler — lane selection,
recycling, warmup handoff, join gates — and sends each turn to a worker group,
which rebuilds the request from its own copy of the dataset and records it.

What to know before you rely on it:

- **Experimental.** Treat distributed agentic replay, especially on
  Kubernetes, as experimental, and prefer a single worker group for results
  you rely on.
- **Controller sizing.** The controller loads the tokenizer and the whole
  compiled WEKA corpus and keeps them for the run, and it builds every
  request body once (serially, on one thread) before sending the turn. Give
  the controller the memory and CPU a worker needs on top of its own. On
  Kubernetes the operator does this automatically: the controller container
  takes the worker pod sizing plus the small
  routing default.
- **Comparability with a single process.** Only `--finite-replay` runs are
  record-for-record comparable with a single-process run (same turns, same
  request bodies, same tree structure; timestamps and generated IDs differ).
  With a request, session or duration bound and recycling, which turns fit in
  the bound depends on when replies return, and every turn pays an extra
  controller round trip, so offered load, throughput and effective
  concurrency can be lower than a single-process run at the same authored
  concurrency. `distributed-run.json` in the artifact directory records the
  run kind, its `outcome` and this comparability class (`parity.class`:
  `record_equivalent` or `not_comparable`); a run that did not complete (failed, cancelled, or lost
  a worker group) is always recorded `not_comparable`.
- **Integrity.** A worker group refuses a turn whose rebuilt request body
  differs from the controller's (different tokenizer, corpus or seed). The
  run fails rather than finishing with fewer requests, and its error names
  the worker group and the refusal cause ("worker group N refused agentic
  replay node credit ..."). Only the request body is compared: differing
  headers, query parameters or endpoint path are not detected.
- **Not supported here:** live response streaming to the controller.
- **Tested on:** Linux only.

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
- **Timing** preserves the recorded `t` field for `--fixed-schedule`. By default, inter-turn `delay` is computed as `t_n - t_{n-1}`. With `--use-think-time-only`, `delay` instead uses the recorded per-request `think_time`. With `--ignore-trace-delays`, `timestamp`, `delay`, and `api_time` are stripped at load time; note this flag (and `--use-think-time-only`) opts the run out of fixed-schedule auto-promotion, since both say the recorded timeline should not be replayed — under fixed schedule the recorded timestamps drive dispatch and neither flag could take effect. See [Replay Timing Controls](#replay-timing-controls) above.
- **Input kind** classifies what produced each turn's new input (`tool_result` or `user_input`). The own-turn `input_types` field decides when recorded (a `tool_result` membership marks a machine-paced agentic-loop continuation; `text`/multimodal marks genuine user/agent input); otherwise the previous request's `stop` reason is the fallback (`tool_use` is always answered by a tool result). Traces without either field leave the input kind unset; replay is otherwise unaffected.

The trace's recorded `type: "s"` (streaming) vs `type: "n"` (non-streaming) is independent of how AIPerf sends the request — the transport is controlled by `--streaming`. Both types are replayed identically.

---

## Flattened-Agent Detection

Many captures record parallel agent fan-outs (e.g. Workflow-tool agents, which carry no agent-id header) as **flat top-level requests** interleaved with the real main agent's turns, instead of nested `type: "subagent"` entries. Replaying that stream as one conversation collapses the recorded concurrency and forces context resets at every interleave boundary.

The loader detects these hidden agents from `hash_ids` longest-common-prefix (LCP) evidence and splits them into per-agent child conversations:

- **Chain**: a request whose hash list fully extends a chain's tail, starts after that tail's interval ends, and runs on the same model is that agent's next turn.
- **Join seam**: a request that keeps only a prefix of a tail (compaction / context edit) is the same agent's continuation **iff** the longer state is never touched again — otherwise:
- **Spawn**: the request is a separate agent forked from the shared prefix and becomes a child conversation linked with SPAWN/SPAWN_JOIN like a proper subagent. Each spawned chain is then **classified** to choose its session-id marker:
  - `<trace_id>::fa:NNN` — a solo agent (the default).
  - `<trace_id>::wg:{group}_{member}` — a **parallel worker-group** member: a coordinated parallel fan-out requires BOTH a shared spawned context AND actual concurrency. Workers that forked from shared context (`fork.depth > 0`) are scoped by their fork point (`fork.parent_chain` + `fork.fork_outer_idx`), then within each scope split into connected components of **overlapping active `[t0, t1)` intervals**; a component with at least three members is one group. `group` = the concurrent fan-out, `member` = index within it by start time. Both gates matter: the fork-point scope keeps unrelated fan-outs apart (pure interval overlap would bridge a busy trace into one blob), and the overlap split drops members that share the fork point but never actually run concurrently. Keying instead on the first context block would be wrong — block-0 is the shallow common root (~system prompt) shared by nearly every worker in a session.
  - `<trace_id>::aux:NNN` — an **auxiliary sidecar**: a single-request call from a small fresh context, or on a different model than the main agent (e.g. a Haiku WebFetch summary under an Opus agent). A tool-issued call, not an agent.
  - Reduction sidecars — same-model single large-input / short-output one-shots (context compaction, subagent-result summary, or tool-output digest) are emitted as ordinary `<trace_id>::aux:NNN` conversations.

  Classification precedence is auxiliary > reduction > worker-group > solo agent.

### Nested Detection Inside Subagents

The same detection runs **nested** on every `type: "subagent"` entry's inner requests, because real captures flatten fan-outs inside subagents too (mostly one-shot disjoint utility calls, plus genuine parallel forks and compaction seams). Per entry:

- The chain containing the subagent's first retained request keeps the `<trace_id>::sa:<agent_id>` session id and the entry's declared `tool_tokens`/`system_tokens`.
- Every spawned inner chain becomes a sibling child `<trace_id>::sa:<agent_id>:fa:000`, `:fa:001`, ... under the subagent's existing SPAWN branch, sharing its SPAWN_JOIN anchor. The same classification as the top level applies, so a spawned inner chain may instead carry `:wg:{group}_{member}` (worker-group) or `:aux:NNN` (sidecar, including reductions). A spawned chain inherits the declared tool/system prefix only when its first request provably starts with the same declared-prefix blocks as the main chain (the system role is never fabricated).
- Each chain child **dispatches at its recorded offset from the spawn** (chain start offsets reach minutes on real corpora; the branch orchestrator sleeps them out — see [DAG Benchmarking](../../benchmark-modes/dag.md)). Recorded parallelism is preserved structurally: a chain can never contain two temporally overlapping requests, so concurrent recorded requests always land in separate sibling sessions.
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
- **Setup prefix ("keep the longer one").** Some captures declare `tool_tokens: 0` / `system_tokens: 0`, so the system-segment boundary is derived empirically per namespace group (the LCP over member chains' first requests) and the longer of declared vs observed wins. Every turn 0 in a group places the system|user boundary at the same block offset, which keeps rendered prompts byte-shared across conversations.
- **Same-model rule.** A chain is only ever continued by requests of the same model; cross-model attachment is always a spawn (a Haiku worker reading Opus context is a different agent).

---

## Related Tutorials

- [InferenceX AgentX MVP](../../tutorials/agentx-mvp.md) — the SemiAnalysis multi-turn agentic-coding benchmark scenario built on this corpus.
- [DAG Benchmarking (Sub-Agents)](../../benchmark-modes/dag.md) — the gating mechanism subagent support relies on.
- [Fixed Schedule](../../tutorials/fixed-schedule.md) — precise timestamp-based execution.
- [Trace Benchmarking](../../benchmark-modes/trace-replay.md) — general deterministic workload replay.
- [Input Sequence Length (ISL) Tokenization](../../reference/isl-tokenization.md) — how `--isl` is reconciled across bare-text, chat-template wrapping, and cache-bust marker overhead.
