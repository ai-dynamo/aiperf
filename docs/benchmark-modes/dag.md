<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DAG Benchmarks: Branching Conversations

Most benchmark conversations are a straight line: turn 1, then turn 2, then turn 3. DAG mode lets a single turn branch into **multiple follow-up conversations that run in parallel**. Picture a planner turn whose answer is then picked up by two different specialist turns at the same time, each continuing on its own from there.

This guide walks through the feature from zero: what it is, when to reach for it, and how to author a file. No prior AIPerf knowledge is assumed beyond the basics in the README.

## When to use DAG mode

Reach for DAG when your workload looks like one of these:

- **Prefix-cache or KV-aware routing tests.** You want several follow-up requests to share the same long preamble so the server's cache is exercised. DAG's **FORK** mode makes the children look like continuations of the parent and routes them all to the same worker.
- **Agentic sub-agent trees.** A parent turn completes, then independent sub-agents kick off. Each sub-agent should start fresh, not inherit the parent's history. DAG's **SPAWN** mode handles this.

If your workload is a plain sequence of turns with no branching, you do **not** need DAG — stick with `multi_turn` or `raw_payload`.

## The two branch modes

DAG mode exposes one primitive with two flavors, selected by a shorthand key on the parent turn:

| Mode | Shorthand on parent turn | What the child sees | Routing | Parent fate |
|---|---|---|---|---|
| **FORK** | `"forks": [...]` | Inherits the parent's full conversation history, including the captured model response. | Pinned to the same worker as the parent (locality). | Bare-string entries terminate; `{"child": ..., "background": true}` keeps the parent running. |
| **SPAWN** | `"spawns": [...]` | Starts from an empty history. Only the child's own messages go on the wire. | First turn co-locates on the parent's client worker if that sticky entry is live (otherwise least-loaded); the child then pins to that worker under its own id until its final turn (no parent refcount bump). | Continues; suspends only at an explicit `join_at` (or the next-turn auto-join). |

Both keys can appear on the same turn — the scheduler treats them independently, so one turn can both fork continuations and spawn fresh sub-agents.

## A minimal example, walked through

Below is a minimal FORK example (same shape as `tests/fixtures/dag/small.dag.jsonl`).
Each line is one conversation; the three conversations together describe one tree.

```jsonl
{"session_id":"root","turns":[{"model":"Qwen3-0.6B","messages":[{"role":"system","content":"You are a careful assistant."},{"role":"user","content":"Please summarize the attached document."}],"max_tokens":128,"forks":["branch-a","branch-b"]}]}
{"session_id":"branch-a","turns":[{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Expand on the first section in more detail."},{"role":"user","content":"Add a brief counter-argument."}],"max_tokens":96},{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Now tighten the expansion."},{"role":"user","content":"Keep the counter-argument intact."}],"max_tokens":64}]}
{"session_id":"branch-b","turns":[{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Point out weaknesses in the summary."}],"max_tokens":128},{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Fold the critique into a revised summary."}],"max_tokens":96}]}
```

Shape of the tree:

```mermaid
flowchart TD
    R[root<br/>turn 0] -->|forks| A1[branch-a<br/>turn 0]
    R -->|forks| B1[branch-b<br/>turn 0]
    A1 --> A2[branch-a<br/>turn 1]
    B1 --> B2[branch-b<br/>turn 1]
```

**Line 1 — `root`.** A single turn with a `system` and `user` message. Its `forks` list names two other conversations: when `root`'s first turn completes, AIPerf dispatches `branch-a` and `branch-b` concurrently.

**Line 2 — `branch-a`.** Two turns. Because it was reached via `forks`, it starts with `root`'s full accumulated history plus the real model response already in place. Its own messages get appended onto that, then dispatched.

**Line 3 — `branch-b`.** Also two turns, also forked from `root`. Runs in parallel with `branch-a` — both are sticky-routed to the same worker as `root`, so the server sees matching prefixes across the two siblings.

Run it against any OpenAI-compatible chat endpoint:

```bash
aiperf profile \
    --model Qwen3-0.6B \
    --endpoint-type chat \
    --streaming \
    --url localhost:8000 \
    --input-file tests/fixtures/dag/small.dag.jsonl \
    --custom-dataset-type dag_jsonl \
    --concurrency 1
```

The example file has exactly one root (`root`); `branch-a` and `branch-b` are FORK targets, not roots. The autodefault sets `--num-conversations` to the root count, so `--concurrency` may not exceed `1` here. To exercise concurrency, supply your own multi-root DAG file or pass `--num-conversations N` explicitly. (FORK fanout still produces multiple in-flight requests per session — see the "concurrency" reference section below.)

That is enough to get started. The rest of this document is reference material you can skim on demand.

---

## Reference: file format

Use `--custom-dataset-type dag_jsonl`. Each line of the input file is one conversation as a JSON object.

### Per-conversation shape

```jsonc
{
  "session_id": "root",          // required, unique across the file
  "turns": [ ... ],              // required, ordered, non-empty
  "pre_session_spawns": [ ... ]  // optional; child session ids (strings)
}
```

**`pre_session_spawns`** is a list of child session ids dispatched as background SPAWN branches **before** this conversation's turn 0 is issued. It exists for trace-timing fidelity: if a captured trace shows a sub-agent's first request overlapping with the parent's turn 0 in-flight window, the literal "spawn after parent turn completes" rule would shift the child later than the trace records. Listing the child here issues it ahead of turn 0 instead. These children are fire-and-forget; each gets a fresh correlation id with `parent_correlation_id=None`, so no SPAWN_JOIN gate can reference them. Pre-session children must be SPAWN-mode (no parent context to inherit) — referencing a session as a `pre_session_spawns` target while it is also a FORK target is rejected at load time.

### Orchestrator conversation

An **orchestrator conversation** is a request-less driver whose only job is to fan out to a fixed set of children on every sampled iteration. Declare it with `orchestrator: true` plus conversation-level `spawns` (and **no** authored `turns`):

```jsonc
// orchestrator.dag.jsonl (see tests/fixtures/dag/orchestrator.dag.jsonl)
{"session_id": "start", "orchestrator": true, "spawns": ["fan-out-a", "fan-out-b"]}
{"session_id": "fan-out-a", "turns": [{"messages": [{"role": "user", "content": "..."}], "max_tokens": 16, "extra": {"min_tokens": 16}}]}
{"session_id": "fan-out-b", "turns": [{"messages": [{"role": "user", "content": "..."}], "max_tokens": 16, "extra": {"min_tokens": 16}}]}
```

Semantics:

- **Sends no request.** The loader synthesizes a single no-op turn (`no_request=True`); `StickyCreditRouter.send_credit()` short-circuits the credit in-process (no worker is selected) and synthesizes its return immediately. `BranchOrchestrator.intercept()` then fires the conversation-level `spawns` as real child wire requests.
- **Re-fires every sampled iteration.** The orchestrator stays a sampleable root, so under `--concurrency`, `--request-count`, or duration limits it is re-sampled repeatedly and re-fans-out its children each time (fire-and-forget; children are SPAWN-mode with `parent_correlation_id=None`, so no SPAWN_JOIN gate can reference them).
- **Counts as a conversation, not a request.** Each virtual firing takes a session slot and counts toward `--num-conversations`, but the request-less credit does **not** advance the `--request-count` cap — only the child wire requests do. So `--request-count N` caps the children; the orchestrator's own virtual credits are excluded.
- **Empty `turns` required.** An `orchestrator: true` conversation must omit `turns`, must provide a non-empty `spawns`, and must not also set `pre_session_spawns`; violations are rejected at load time.

#### Gated rounds (spine)

Add `rounds` to an orchestrator to build a **gated spine**: instead of one fire-and-forget firing, the coordinator runs N sequential rounds — each round fans out its branches, waits (`join=all`) for **all** of them to complete, waits a per-round **think-time**, then fires the next round. The spine issues no HTTP itself; only the branch turns are real requests. Two forms:

**Integer — repeated template.** `rounds: N` re-fires the shared conversation-level `spawns` N times (every round is identical):

```jsonc
{"session_id": "start", "orchestrator": true, "rounds": 3,
 "think_time_ms": 100, "think_time_sigma": 0.6, "think_time_min_ms": 10,
 "spawns": ["branch-a", "branch-b"]}
```

**List — per-round authored branches.** `rounds: [ ... ]` lets each round declare its **own** branch session ids (and optional per-round think-time), so the rounds are distinct authored stages — different prompts, growing pre-baked history, different multimodal payloads per round — rather than one repeated template. Omit conversation-level `spawns` in this form:

```jsonc
// see tests/fixtures/dag/orchestrator_spine_per_round.dag.jsonl
{"session_id": "start", "orchestrator": true, "rounds": [
  {"spawns": ["t0-a", "t0-b"], "think_time_ms": 12000},
  {"spawns": ["t1-a", "t1-b"], "think_time_ms": 31000},
  {"spawns": ["t2-a", "t2-b"], "think_time_ms": 18000}
]}
// ... plus one conversation line per branch session (t0-a, t0-b, t1-a, ...)
```

- **Think-time.** `think_time_ms` is the per-round wait before releasing the next round (turn 0 via the normal delay, later rounds via the gated join). Set `think_time_sigma` to draw it from a lognormal (median = `think_time_ms`) sampled independently per (instance, round), reproducible under `--random-seed`; `think_time_min_ms`/`think_time_max_ms` clamp the draw. In list form, a round's `think_time_ms` overrides the conversation-level value.
- **Counts.** A spine of N rounds with an A branch (`a` turns) and a B branch (`b` turns) produces `N x (a + b)` real requests; the N+1 request-free spine turns produce none.

#### Payload isolation (`context_mode`)

By default DAG conversations accumulate multi-turn history and thread live inference responses into later turns (`deltas_without_responses`). For a workload where **every turn authors its own complete payload** — its own system prompt, pre-baked history, and multimodal blocks, with no accumulation — set `context_mode: message_array_with_responses` on the branch conversation. Each turn is then sent as exactly its authored `messages` array; prior turns and live responses are **not** spliced in:

```jsonc
{"session_id": "t0-a", "context_mode": "message_array_with_responses", "turns": [ /* each turn = its own full array */ ]}
```

Under this mode each turn may also carry its **own** system prompt (the non-root system-placement rule is waived, since each turn is its own array), and typed multimodal blocks (`image_url`, `projection_embedding`) pass through verbatim. Note that a non-standard block like `projection_embedding` requires a server that understands it; a vanilla OpenAI-compatible server will reject it.

#### Measurement & attribution

The request-free spine (roots, joins) issues no HTTP and contributes **0** to `request_count`, token throughput, TTFT/ITL, and QPS — only the branch turns are real requests. To attribute a raw record (`--export-level raw`) to its place in the graph, key on:

- **`root_correlation_id`** — the graph *instance* (distinct per `--num-conversations` firing),
- **`conversation_id`** — the round's branch session (e.g. `t0-a`, `t1-a`), and
- **`turn_index`** — the node within that branch (`a1`…`a4`).

That triple is unique per request even when the same branch session ids repeat across instances, so per-round latency is fully reconstructable. **Think-time** is applied as a delay *before* a round's requests dispatch, so it is **excluded** from per-request latency/TTFT/ITL and **included** only in end-to-end graph-completion time.

### Per-turn shape

Each turn is a flat object validated against a strict schema (`DagTurn` in `src/aiperf/dataset/loader/dag_jsonl_models.py`). Top-level fields are limited to AIPerf-native Turn concepts plus DAG scheduling; every other OpenAI or vendor-specific parameter goes in `extra`, mirroring the CLI's `--extra-inputs` split. Unknown top-level keys are rejected at load time so typos surface immediately:

```jsonc
{
  // --- AIPerf-native Turn fields (top-level) ---
  "messages": [                              // required, non-empty; appended to the accumulator
    { "role": "system", "content": "..." },  // ONLY on root/seed turn (see below)
    { "role": "user",   "content": "..." }
  ],
  "model": "Qwen3-0.6B",      // optional; per-turn model override
  "max_tokens": 128,          // optional
  "tools": [ ... ],           // optional

  // --- everything else goes here ---
  "extra": {
    "temperature": 0.7,
    "top_p": 0.9,
    "seed": 42,
    "stop": ["\n\n"],
    "response_format": { "type": "json_schema", "json_schema": { ... } },
    "logprobs": true,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "ignore_eos": true,       // vendor-specific (vLLM, TRT-LLM, SGLang)
    "min_tokens": 50          // vendor-specific
  },

  // --- structural DAG fields (not sent on the wire) ---
  "forks":  ["child-id-1", "child-id-2"],  // FORK-mode children (inherit parent context)
  "spawns": [                               // SPAWN-mode children (fresh context)
    "agent-c",                              //   bare string: auto-join on next turn
    { "children": ["agent-d"], "join_at": 4 }  // object form: parent runs intermediate
                                            //   turns concurrently, gates at join_at
  ],
  "delay":  0.0                             // milliseconds to wait before dispatching this turn
}
```

`spawns` entries may be plain strings or `DagSpawn` objects (`{"children": [...], "join_at": <turn_index>}`). A bare string `"x"` is shorthand for `{"children": ["x"], "join_at": <spawn_turn> + 1}` — the parent suspends immediately on the next turn. The object form lets the parent run turns `[spawn_turn+1 .. join_at-1]` concurrently with the spawned children, then gates on `join_at`. `join_at` must be strictly greater than the spawning turn index and less than the conversation's total turn count.

**Native vs. extra.** The top-level whitelist matches AIPerf's native `Turn` concepts (`messages`, `model`, `max_tokens`, `tools`) — the same fields AIPerf already tracks per-turn for any dataset. Anything else — sampling knobs (`temperature`, `top_p`, `seed`, `stop`, `logprobs`), response shaping (`response_format`), vendor tunables (`ignore_eos`, `min_tokens`, `top_k`) — lives in `extra`. At dispatch time the `extra` keys are merged into the top level of the wire body, so name them exactly as the server expects.

**What gets sent on the wire.** Structural keys (`forks`, `spawns`, `delay`) are consumed by the scheduler; every native field and everything under `extra` is forwarded to the chat-completions request body.

**Message shape.** Each entry in `messages` is a free-form dict — the only structural requirement is a `role` key, matching `MooncakeTrace`. `content` may be a string, a list of OpenAI multimodal parts (e.g. `[{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "..."}}]`), or omitted for assistant messages that are purely `tool_calls`. Paste whatever the server expects; AIPerf forwards it verbatim onto the wire.

### Deterministic synthetic multimodal turns (`media_segments` & `prompt_spans`)

To benchmark multimodal DAG workflows (image + video) without embedding raw base64 media or real prompt text in the trace, a turn can declare `media_segments` and either `prompt_spans` (omitting `messages`) or `{"type": "media_ref"}` placeholders inside authored `messages`:

```jsonc
{
  "media_segments": [
    { "media_hash": "img_ref_01", "kind": "image", "width": 1024, "height": 576 },
    { "media_hash": "vid_cand_a", "kind": "video", "width": 640, "height": 384, "fps": 24.0, "num_frames": 16 }
  ],
  "prompt_spans": [
    { "kind": "text",  "span_id": "sys_rubric_v1", "tokens": 128, "role": "system" },
    { "kind": "text",  "span_id": "turn0_intro",   "tokens": 64 },
    { "kind": "media", "span_id": "img_ref_01",    "media_index": 0, "tokens": 578 },
    { "kind": "media", "span_id": "vid_cand_a",    "media_index": 1 }
  ],
  "max_tokens": 128,
  "extra": { "mm_processor_kwargs": { "do_sample_frames": false } },
  "spawns": ["evaluator-a", "evaluator-b"]
}
```

Key properties:

- **Load-time synthesis.** `DagJsonlLoader` renders these turns while the dataset is configured, before warmup or profiling starts. Images become deterministic PNGs; videos become deterministic H.264 `yuv420p` MP4s (falling back to `mpeg4`, then to VP9 for the minimal ffmpeg in the AIPerf container image), encoded by streaming frames into `ffmpeg`, which must be installed. Each unique `(kind, media_hash, width, height, fps, num_frames)` is encoded once and decode-verified for geometry, frame rate and frame count. The first codec that works is remembered per `ffmpeg` binary and tried first for later clips, and AIPerf logs which codec it chose: info for H.264, a warning for a fallback, since VP9 or MPEG-4 payloads differ in size and server decode cost from H.264 runs of the same dataset.
- **Exact text lengths.** A `text` span synthesizes neutral filler words seeded by `span_id`, calibrated with the run's tokenizer to exactly `tokens` tokens. Spans with the same `role` merge into one message. `in_text_tokens` (without `prompt_spans`) is shorthand for one user text span followed by every segment in order.
- **Media `tokens` is informational.** On a `media` span, `tokens` is optional and ignored by synthesis (useful for recording the trace's visual-token count); only the segment's geometry decides what is sent. Use the segment's `vis_tokens` (below) to size media from a visual-token count. Media spans and `media_ref` parts must be in `user` messages.
- **Sizing from visual tokens.** A segment may give `vis_tokens` instead of `width`/`height`. The loader then picks the even `width`×`height` nearest 16:9 (multiples of 32 for `qwen3_vl`, 28 for `qwen2_5_vl`) that the model's HuggingFace processor encodes to exactly `vis_tokens` merged tokens. `vision_model` selects `qwen3_vl` (default) or `qwen2_5_vl`. For video, `vis_tokens` must be divisible by `ceil(num_frames / 2)`; the count assumes every frame reaches the vision encoder, so disable processor frame sampling (`do_sample_frames: false`, as above). Counts that no in-budget geometry reaches fail at load time. If you also give `width` and `height`, they must encode to exactly `vis_tokens`. For example, `{"media_hash": "img_ref_01", "kind": "image", "vis_tokens": 576}` resolves to 1024×576, and `{"media_hash": "vid_cand_a", "kind": "video", "vis_tokens": 1920, "num_frames": 16}` to 640×384. The resolved geometry takes part in deduplication like explicit geometry.
- **Cross-turn and cross-branch cache locality.** The same segment identity in different turns, `FORK` children or `SPAWN` sub-agents sends byte-identical media; changing any geometry or frame-rate field produces a different payload. Shared `span_id` text spans likewise render identical text.
- **Media uuids and `--cache-bust-media-uuids`.** A segment's explicit `uuid` is always sent on its content part. With `--cache-bust-media-uuids`, segments without one get a uuid derived from their identity, so the worker can suffix it per trajectory like any other media uuid.
- **Hybrid `media_ref` authoring.** Authored `messages` can reference a declared segment with `{"type": "media_ref", "media_hash": "img_ref_01"}` (or `"media_index": 0`). A hash that matches distinct segments must use `media_index`.

**Inline payload size.** Media is sent as inline `data:` URIs, repeated in every turn that references it (and again in later turns' accumulated history). Video URIs grow quickly: a 1280×720, 64-frame clip renders to a roughly 5–8.5 MB `data:` URI, depending on the ffmpeg build. AIPerf logs a warning at load time when one segment's URI exceeds 4 MiB or all referenced URIs together exceed 32 MiB; reduce `width`, `height` or `num_frames` if requests get too large.

### FORK mode (prefix-cache testing)

`forks: [session_id, ...]` desugars into FORK-mode branches. When the parent turn completes, each listed child session:

- Inherits the parent's accumulated message history (including the captured real assistant response), merged under the system-prompt rule below.
- Sticky-routes to the parent's worker so the server sees sibling requests with a common prefix and can exercise its prefix cache.

Each listed `session_id` must be declared as its own top-level conversation in the same file. A conversation can be the FORK target of **at most one** parent (ambiguous seed messages otherwise). See [Join Semantics](#join-semantics) below for how a parent can gate a later turn on its FORK/SPAWN children completing.

By default a bare-string `forks: ["c"]` entry is **terminal**: the parent has no further turns after the fork dispatches, and the loader rejects bare-string `forks:` on any non-final turn. Use the object form `{"child": "c", "background": true}` when the parent should keep running its remaining turns while the forked child fans out — see "FORK mode with `background: true`" below.

#### What the child sees in the inherited context

The seed history a FORK child inherits is the parent's `messages` plus the captured assistant reply, with two intentional simplifications:

- **`reasoning` may be dropped from the captured assistant turn on chat/completions.** The base chat endpoint's `build_assistant_turn` keeps `content` (and tool/function calls when present) but discards `reasoning_content`/`reasoning` because most chat templates do not round-trip reasoning back to the model on a follow-up. Only the `content` field of a `ReasoningResponseData` survives into the child's seed; if the parent's whole reply carried reasoning *only* (no `content` in any chunk, e.g. a turn truncated mid-thinking), the reasoning text is used as a fallback so the child still sees something. The rule is applied to the whole reply, so `--streaming` and non-streaming runs replay the same assistant turn. **Anthropic Messages** is different: it reassembles `thinking` (+ signature) → `text` → `tool_use` for FORK replay — see [Anthropic Messages endpoint](../tutorials/anthropic-messages-endpoint.md). For workloads where chain-of-thought continuity across turns matters on chat endpoints, prefer SPAWN mode — its children start fresh with the same `system` prompt rather than inheriting a stripped CoT.
- **Responses-API output items that are server-built tool outputs are filtered.** When the parent runs against `endpoint=responses` and the model emitted `web_search_call`, `file_search_call`, `image_generation_call`, `code_interpreter_call`, `computer_call`, or `reasoning` items, those are stripped from the seed before splicing into the child's `input` array — the Responses API rejects them as input unless paired with the corresponding tool config, which the child does not redeclare. `message` and `function_call` items round-trip cleanly and remain.

### FORK mode with `background: true` (fork-and-continue)

```json
{
  "messages": [...],
  "forks": [{"child": "subagent", "background": true}]
}
```

A `DagFork` entry with `background: true` is the inherit-context-AND-parent-continues variant of FORK. Use it when a parent should hand off context to a child that runs in the background while the parent keeps having its conversation. Common pattern: the parent is the user-facing agent thread; the child is a tool-call or sub-agent that needs the full history-to-date but doesn't gate the parent's reply.

| Property | bare `forks: ["c"]` | `forks: [{"child": "c", "background": true}]` |
|---|---|---|
| Child inherits parent context | yes | yes |
| Sticky-routing to parent worker | yes | yes |
| Parent's remaining turns | not allowed (must be terminal) | run normally |
| Join semantics | n/a (parent terminates) | none (fire-and-forget) |
| Allowed on non-final turns | no | yes |

Multiple `background: true` entries on the same turn collapse into one branch with all children fanning out together (mirroring how bare-string `forks: ["c1", "c2"]` collapses). Mixing bare-string and `background: true` on the same turn is allowed only on the terminal turn — bare-string would terminate the parent, contradicting the BG entry's "parent continues" intent on a non-final turn.

The runtime path is identical to plain FORK except that no `SPAWN_JOIN` prerequisite is generated, so the parent never suspends for the child. If the parent finishes before the child, the child runs to completion under the existing `--request-count` and cancellation gates; nothing in the run waits for the child specifically.

For agentic patterns where the parent eventually needs the child's result before continuing — true synchronous tool-call semantics — use SPAWN with an explicit `join_at` instead. (Inheriting context AND joining at a specific turn — i.e. `DagFork.join_at` — is a planned extension, not in v1.)

### SPAWN mode (agentic sub-agents)

`spawns: [session_id, ...]` desugars into SPAWN-mode branches. When the parent turn completes, each listed child session:

- Starts with an **empty** accumulator — only its own `messages` go on the wire.
- Still carries `parent_correlation_id`, so its first turn co-locates on the parent's client worker when that sticky entry is live (otherwise least-loaded). Unlike FORK, the orchestrator does **not** bump the parent's sticky refcount; instead the child pins under its own `x_correlation_id` and keeps that worker for every later turn, even after the parent finishes. The entry is released on the child's final turn (kept if that turn forks, as for roots; the orchestrator does not release such entries yet); a child that stops early keeps it until run end, as roots do. FORK children of a SPAWN child route via the SPAWN child's own entry, so they co-locate with it. A SPAWN child of a FORK child follows the FORK child's alias of its ancestor's entry when `register_child_routing` recorded it; otherwise its first turn goes least-loaded.

SPAWN targets may be referenced from multiple parents — the child conversation is effectively a fresh-context template. Use SPAWN when you're benchmarking agent-tree shapes where each sub-agent is semantically independent, not a continuation of the parent.

### Join semantics

DAG-style conversations can declare that a turn dispatches only after children from a prior SPAWN branch complete. Gating is declared via a `TurnPrerequisite(kind=SPAWN_JOIN, branch_id=...)` on the *consuming* turn rather than on the spawning branch. The runtime builds a `(conversation_id, branch_id) -> gated_turn_index` index at phase init; when `BranchOrchestrator.intercept()` sees a spawning turn complete, it resolves the gate and suspends the parent. The gated turn dispatches at the later of its normal recorded replay deadline and the completion of every outstanding child, so a fast child cannot erase the parent's authored think time and a slow child does not add that delay twice. `CreditIssuer.dispatch_join_turn` reuses the parent's already-held session slot (the gated turn has `turn_index > 0`, so session-slot acquisition is naturally skipped).

For v1, the orchestrator honors these gate shapes:

- **FORK**: no gate; child inherits parent context and sticky-routes.
- **SPAWN, immediate join (legacy bare-string form)**: parent suspends on the turn immediately after the spawning turn (`join_at = spawn_turn + 1`).
- **SPAWN, delayed join (`DagSpawn.join_at = K`)**: busy-parent semantics. The parent runs turns `[spawn_turn+1 .. K-1]` concurrently with the spawned children and only suspends when it is about to dispatch turn `K`.
- **SPAWN, fan-in (multiple branches gating one turn)**: a single gated turn may carry SPAWN_JOIN prereqs referencing multiple branches (across one or more spawning turns); the orchestrator pre-seeds an `outstanding` set and only fires when every referenced branch drains. Multi-consumer is also supported — one branch_id may be gated by prereqs on more than one downstream turn.
- **Pre-session SPAWN (`pre_session_spawns`)**: parent does not wait; the child runs fire-and-forget and may not be the target of a SPAWN_JOIN.

Constructs **not yet honored** by the orchestrator — per-child gates (`child_conversation_ids` subsets), runtime-diamond barriers (`barrier_id`), timer-based prereqs (`timer_seconds`), and external-event prereqs (`event_name`) — are accepted by the datastructures but raise `NotImplementedError` from `validate_for_orchestrator_v1` at load time.

### Mixing modes

Both shorthands may appear on the same turn. The loader disambiguates the generated `branch_id`s by appending `:fork` / `:spawn` suffixes in that case; when only one shorthand is present, the simple `<session_id>:<turn_index>` form is used. Example:

```jsonc
{
  "messages": [ ... ],
  "forks":  ["continuation-a"],
  "spawns": ["critic", "verifier"]
}
```

### `max_tokens` and other OpenAI fields

`max_tokens`, `model`, and `tools` are AIPerf-native Turn fields and sit at the top level of the turn. For any other OpenAI chat-completions parameter — `temperature`, `top_p`, `seed`, `stop`, `response_format`, `logprobs`, etc. — put it in `extra`. Vendor-specific knobs (`ignore_eos`, `min_tokens`, `top_k`, …) go in the same place and are merged into the top level of the wire body at dispatch time, matching the CLI's `--extra-inputs` convention.

## Reference: accumulation semantics (pure append)

DAG mode uses AIPerf's standard `DELTAS_WITHOUT_RESPONSES` context mode: each turn's `messages` is appended onto the session's `turn_list`, and after the response arrives AIPerf appends a captured `{role: assistant, content: <response_text>}` Turn for the next turn to see. The chat endpoint walks `turn_list` at dispatch time and concatenates every turn's messages into the wire body — so the merge is pure concatenation. No role inspection, no system-prompt rewriting, no deduplication.

Concretely, for a FORK child's first turn:

```text
accumulated (seeded from FORK parent): [root sys, root user, root assistant_response]
incoming (this turn):                  [child user_a, child user_b]

Wire payload messages:
  [root sys, root user, root assistant_response, child user_a, child user_b]
```

### Authoring rule: one `system` per conversation root

Because the merge is pure concatenation, any `system` entry on a non-root turn lands at position > 0 in the wire payload. Popular chat templates ignore system messages after index 0, so a mis-placed system entry silently disappears — a benchmarking footgun large enough that the loader rejects it.

`system` entries are permitted only on the **accumulator-seeding turn**:

- The root conversation's turn 0.
- A SPAWN child's turn 0 (SPAWN children start from an empty accumulator).

A FORK child's turn 0 is **not** a root — it inherits the parent's accumulator (which already carries the root's system prompt), so any `system` entry there would be appended after that existing one and dropped by the chat template. The loader raises on such files at load time.

If you need each phase to wrap the previous response with a new "system-like" framing, author that framing as a `user` message.

## Reference: routing and `agent_depth`

Every AIPerf session has its own `x_correlation_id` that pins it to a specific worker via sticky routing. In a DAG, FORK children inherit their parent's routing key: the router keys on the parent's correlation id, not each child's. Ordinary SPAWN children also carry `parent_correlation_id`, so their first turn co-locates on the parent's client worker while the parent sticky entry is live; after that they pin under their own correlation id (without bumping the parent's refcount). That means:

- All siblings in a fork hit the **same worker** as the parent.
- SPAWN children start on the parent's worker when that sticky entry exists (least-loaded otherwise) and send every later turn to that same worker, even after the parent finishes; if that worker leaves the run, the child re-pins to another one.
- FORK siblings send the same root prefix, so the worker (and its server) see a clean prefix-cache hit pattern across sibling pairs.

This is what makes FORK mode useful for exercising prefix-cache and KV-aware routing — without sticky routing across the fork, siblings would scatter across workers and the prefix-share benefit would be invisible on the server.

Every credit and request record is tagged with two DAG-aware fields:

- **`agent_depth`** (`int`) — `0` for root sessions, `1` for direct children, `2` for grandchildren, etc. Roots flowing through a non-DAG dataset all carry `agent_depth=0`, so post-hoc analysis can filter on this field to compare root-only vs full-tree throughput without re-running the benchmark.
- **`parent_correlation_id`** (`str | None`) — the correlation id of the immediate parent session, or `None` for roots and pre-session SPAWN children. FORK and ordinary (post-turn) SPAWN children both carry the spawning parent's correlation id so the sticky router can co-locate them while that entry is live (SPAWN: first turn only; later turns follow the child's own entry). Discriminate FORK vs SPAWN with `branch_mode`, not this field alone.

## Reference: concurrency (fanout exceeds session slots)

Children do **not** acquire fresh session slots — they inherit the root session's slot. This keeps slot accounting sane across arbitrarily deep DAGs, but it has a user-visible consequence:

> At a fork point, in-flight request count can temporarily exceed the configured session concurrency by the fanout factor. A root with `forks: [A, B, C]` and concurrency=10 will briefly show up to **30** in-flight requests while the three children are concurrently running.

If you are using `--concurrency` as a hard cap to protect a fragile server, size it with the fanout factor in mind, or keep your DAG tree shallow. Metrics are still tagged per-session (`agent_depth`, `parent_correlation_id`), so post-hoc analysis can distinguish root vs child load.

## Reference: stop conditions for DAG children

Children are dispatched reactively by `BranchOrchestrator` at credit-return time, not by the phase's `TimingStrategy` loop, and do not consume entries from the `DatasetSampler`. Their stop-condition behavior splits by intent:

- **`--request-count` (`RequestCountStopCondition`): HONORED for children.** It is a literal wire-request cap and applies to every credit on the wire. When the cap fires mid-tree, an in-flight child's remaining turns will be elided — `BranchStats.children_truncated` records the child, and `BranchStats.joins_suppressed` counts any parent join that was released without firing because the gated child was capped. Cancellation and duration timeouts honor the same rule.
- **`--num-conversations` (`SessionCountStopCondition`): BYPASSED for children.** It targets sampler-plan completion ("run N full conversations") — children belong to a conversation tree and should run as part of their parent's session, not be truncated mid-tree. The wire-cap intent is served by `--request-count` instead.

### `--num-conversations` autodefault for `dag_jsonl`

When neither `--request-count` nor `--num-conversations` is supplied for a `dag_jsonl` run, AIPerf auto-defaults `--num-conversations` to the **root count** of the file (sessions not referenced by any other conversation's `forks`, `spawns`, or `pre_session_spawns` lists) rather than auto-defaulting `--request-count`. Auto-defaulting `--request-count` for a forking dataset would silently truncate the DAG mid-tree because the cap counts fork-spawned children. The converter sets `sessions` to that root count silently (no special CLI log line).

If you do want a wire-request cap, pass `--request-count` explicitly — but be aware of the cap-applies-to-children behavior described above.

## Reference: runtime walkthrough

Using the example file above, here is what happens on the wire:

1. `root`'s turn 0 dispatches as-is (accumulator is empty, so walking `turn_list` yields just the authored system + user).
2. When its response arrives, the worker appends a captured `{role: assistant, content: <real_text>}` Turn onto `root.turn_list`.
3. The orchestrator sees `forks=["branch-a","branch-b"]` and sticky-routes both children to `root`'s worker; at the worker, `UserSessionManager.create_and_store` seeds each child's `turn_list` from the parent session's accumulator. Both children's turn 0 then dispatch concurrently.
4. `branch-a`'s turn 0 has its authored `raw_messages` appended into the child's `turn_list`; the chat endpoint walks the list and concatenates every turn's messages, producing `[root sys, root user, root assistant_response, child user_a, child user_b]`. No system-prompt rewriting happens — accumulation is pure concatenation.
5. `branch-a`'s turn 1 follows the same rule, now on top of the captured response from turn 0.
6. `branch-b` runs concurrently with `branch-a`, independently.
7. `root` has no further turns, so it terminates at the fork point. Its session is pinned in the worker cache (declared DAG branches) so late-arriving siblings can still seed their `turn_list` from it.

## Reference: validation and error messages

The loader performs strict structural checks at load time. Every error message includes the offending `file:line`.

| Failure | Example message |
|---|---|
| Invalid JSON on a line | `line 3: invalid JSON: ...` |
| Missing `session_id` | `line 3: session_id: Field required` |
| Duplicate `session_id` | `line 7: duplicate session_id 'branch-a'` |
| Missing/empty `turns` | `line 3: turns: List should have at least 1 item after validation, not 0` |
| Turn missing `messages` | `line 3: turns.0.messages: Field required` |
| `messages` not a list | `line 3: turns.0.messages: Input should be a valid list` |
| Unknown top-level turn key | `line 3: turns.0.max_token: Extra inputs are not permitted` |
| Unknown top-level conversation key | `line 3: not_a_real_field: Extra inputs are not permitted` |
| Invalid message role | `line 3: turns.0: Value error, Each message must have a 'role' key, but message at index 0 does not` |
| `system` on non-root turn | `session 'branch-a' turn 0: non-root turns may not contain a 'system' message. ...` |
| Unresolved fork target | `session 'root' turn 0: branch target 'brnch-a' not declared. Known sessions: [...]` |
| Cycle | `cycle detected: A -> B -> A` (hard error) |
| Multiple FORK parents for a session | `session 'Y' forked by both 'A' turn 0 and 'B' turn 0; FORK-mode children require a single parent` |
| Fork on non-terminal turn without a join | `session 'X' turn 0 has foreground FORK branches but is not the last turn and no join is declared` |
| `pre_session_spawns` target also FORK-targeted | `session 'Y' is referenced by 'X' pre_session_spawns but is also a FORK target; pre-session children must be SPAWN-mode` |

Cycles are a hard error because they guarantee infinite recursion.

## Reference: BranchStats output schema

Every DAG-shaped run publishes a `BranchStats` snapshot per credit phase, exported under `branch_stats` in `profile_export_aiperf.json`:

```jsonc
{
  "branch_stats": {
    "children_spawned":                   12,  // FORK + SPAWN children dispatched
    "children_completed":                 11,  // children that reached their leaf turn
    "children_errored":                    0,  // children that terminated with an error
    "children_truncated":                  1,  // children stopped mid-tree by --request-count
    "children_delayed":                    0,  // SPAWN children whose turn-0 dispatch was delayed
    "parents_suspended":                   3,  // parents that paused awaiting a join
    "parents_resumed":                     3,  // parents that resumed after all children drained
    "parents_failed_due_to_child_error":   0,  // parents aborted under AIPERF_DAG_FAIL_FAST=1
    "joins_suppressed":                    0   // joins released without firing because the
                                               // gated child was blocked by a stop condition
  }
}
```

Counters are mode-agnostic (the same shape applies to FORK-only, SPAWN-only, and mixed runs). Use `children_truncated` and `joins_suppressed` to detect when a `--request-count` cap interrupted the DAG mid-tree; they tally separately from `children_completed` so observability stays accurate. `children_delayed` counts SPAWN children whose turn-0 dispatch waited on a delay gate. A delayed child whose dispatch time falls after the phase stops sending (for example, recorded past the `--benchmark-duration` cutoff) never issues a request: it is rolled back at the cutoff and counted in `children_truncated`. The same applies to a child that has already sent some turns but whose next turn is still waiting on its think time when sending stops: it is stopped at the cutoff and counted in `children_truncated`. In both cases the phase completes once in-flight requests drain instead of waiting out `--benchmark-grace-period`. A between-round think-time on a request-free orchestrator-spine gate is also cut short when sending stops and the gated turn it precedes would be refused (duration, cancellation or `--request-count`): it is counted in `joins_suppressed` without waiting out the think-time. When `--num-conversations` stops sending, a nested spine's remaining rounds still run, so their think-time is kept. Under fixed schedule a gated turn additionally waits for its own recorded timestamp (see above); that hold follows the stricter rule and is released as soon as the turn would be refused, because a recorded instant on a timeline the phase has stopped replaying can no longer be dispatched at -- holding for it would only stretch the window throughput is divided by. Children restored from an agentic warmup snapshot at the start of profiling follow the same rule: one whose dispatch is refused is counted in `children_truncated` and releases its parent's join. Linear (non-DAG) runs leave `branch_stats` unset on `ProfileResults`.

## Reference: environment variables

- `AIPERF_DAG_FAIL_FAST` (default `false`): when `true`, the first DAG child error aborts the whole run — pending siblings are cancelled, the error raises to `PhaseRunner`, and the phase terminates. Default `false`: the orchestrator counts the error in `BranchStats.children_errored`, releases the join slot, drains pending siblings, and continues the run. Set to `1` for strict CI assertions.

## Reference: worked example with multiple roots

A three-root file that exercises FORK fanout from each root:

```jsonl
{"session_id":"root-A","turns":[{"messages":[{"role":"user","content":"plan task"}],"forks":["A-child-1","A-child-2"]}]}
{"session_id":"A-child-1","turns":[{"messages":[{"role":"user","content":"detail option 1"}]}]}
{"session_id":"A-child-2","turns":[{"messages":[{"role":"user","content":"detail option 2"}]}]}
{"session_id":"root-B","turns":[{"messages":[{"role":"user","content":"plan task"}],"forks":["B-child-1","B-child-2"]}]}
{"session_id":"B-child-1","turns":[{"messages":[{"role":"user","content":"detail option 1"}]}]}
{"session_id":"B-child-2","turns":[{"messages":[{"role":"user","content":"detail option 2"}]}]}
{"session_id":"root-C","turns":[{"messages":[{"role":"user","content":"plan task"}],"forks":["C-child-1","C-child-2"]}]}
{"session_id":"C-child-1","turns":[{"messages":[{"role":"user","content":"detail option 1"}]}]}
{"session_id":"C-child-2","turns":[{"messages":[{"role":"user","content":"detail option 2"}]}]}
```

Topology:

```mermaid
flowchart TD
    A[root-A] -->|forks| A1[A-child-1]
    A -->|forks| A2[A-child-2]
    B[root-B] -->|forks| B1[B-child-1]
    B -->|forks| B2[B-child-2]
    C[root-C] -->|forks| C1[C-child-1]
    C -->|forks| C2[C-child-2]
```

Run with the autodefault:

```bash
aiperf profile \
    --model Qwen3-0.6B \
    --endpoint-type chat \
    --url localhost:8000 \
    --input-file three-roots.dag.jsonl \
    --custom-dataset-type dag_jsonl \
    --concurrency 3
```

With neither `--num-conversations` nor `--request-count` supplied, AIPerf logs `defaulting --num-conversations to 3` (one per root). The wire sees exactly nine requests: three roots and six children. `BranchStats.children_spawned` will be `6`, `children_completed` will be `6`, and all other counters will be `0`.

## When NOT to use DAG mode

- **Linear multi-turn conversations** — use `multi_turn` or `raw_payload`. DAG is overkill if there is no fork.
- **Pre-built traces with timestamps** — use `mooncake_trace` with `--fixed-schedule`. DAG mode does not currently support per-turn timestamps.
- **Distribution-sampled synthetic conversation lengths** — DAG mode synthesizes deterministic content only for explicitly authored `prompt_spans` / `media_segments` turns; use synthetic mode (`--isl` / `--osl`) when you want random length sampling without a DAG file.
- **Diamond topologies** — a session with two FORK parents is explicitly rejected. DAG mode ships tree topology only.

## Related docs

- [Raw Payload Replay](../tutorials/raw-payload-replay.md) — the non-forking analogue.
- [Multi-Turn Conversations](../tutorials/multi-turn.md) — linear multi-turn replay.
- [Architecture](../architecture.md) — sub-agent orchestrator and credit plumbing.
- [Conversation Context Mode](../reference/conversation-context-mode.md) — background on how history accumulates.
