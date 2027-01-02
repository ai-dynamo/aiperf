---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Generated Agent Workloads
---

# Generated Agent Workloads

The `generated_agent` dataset format *synthesizes* coding-agent traffic from a
calibrated profile. You describe the traffic in a TOML file: how many turns a
session takes, how often a turn calls tools or spawns subagents, when the
context is compacted, and how long the developer thinks between prompts.
AIPerf plans one seeded request graph per top-level session tree from that
description and runs it against your endpoint. The tree includes the root
session, its subagents, tool phases and compaction attempts. Every request
waits on the requests it depends on, plus its planned delay.

For the same profile and seed, the planned trees, plan summary, harness headers
and token IDs are deterministic. Measured runtime behavior depends on your
endpoint.

## How this differs from trace replay

| | `generated_agent` (this page) | Recorded trace replay |
| --- | --- | --- |
| Input | A schema-5 TOML profile that describes the traffic | Recorded trajectories (`agent_recording`, `weka_trace`, `dynamo_trace`, …) |
| Traffic shape | Sampled from distributions; change a number to change the shape | Fixed by what was recorded |
| Prompt content | Synthesized from planned hash blocks, or exact token IDs | The recorded request wire |
| Load | The profile's `[load]` section, through a `source_paced` phase | AIPerf phases (`concurrency`, `poisson`, …) |
| Guide | This page | [Agentic Eval Trace Replay](agentic-trace-replay.md), [Weka traces](weka-trace.md) |

Use `generated_agent` when you want to vary the shape of agentic load:
fleet diurnal load, SWE-bench-style closed loops, deep subagent trees, or
compaction storms. Use replay when you want to reproduce one specific recorded
workload.

## Prerequisites

- The `aiperf` binary.
- An OpenAI-compatible inference endpoint. Every command on this page runs
  against the bundled mock server, `aiperf-mock-server`, so you can follow
  along without a GPU.
- A tokenizer. The examples use the ungated Hugging Face tokenizer
  `Qwen/Qwen3-0.6B`. Token-exact mode uses `HuggingFaceTB/SmolLM2-135M-Instruct`,
  because that mode needs a tokenizer with a local model directory.
- A checkout of the AIPerf repository, for the calibrated profiles in
  `rust/profiles/agent/`. Run the commands from the repository root.


Start the mock server in a second terminal. The recording flags are optional.
They write every request's headers and body to
`mock-requests.jsonl.bodies.jsonl`, which this page reads later to show what
went on the wire.

```bash
aiperf-mock-server --port 8000 --fast \
  --record-requests mock-requests.jsonl --record-request-headers --record-request-bodies
```

```bash
curl -s http://127.0.0.1:8000/v1/models
```

```text
{"object":"list","data":[{"id":"mock-model","object":"model"}]}
```

## Quickstart

Run the shipped Claude Code profile with Claude Code's harness headers:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file rust/profiles/agent/claude-code.toml \
  --custom-dataset-type generated_agent \
  --agent-harness-headers claude-code \
  --tokenizer Qwen/Qwen3-0.6B \
  --benchmark-duration 60 \
  --ui none \
  --artifact-dir artifacts/agent-quickstart
```

The run exits with status 0. Its output (log timestamps are the host clock;
the captured logs in this tutorial name each call site's source file without
its line number, which drifts as the code changes):

```text
... (3 lines omitted)
11:06:24.130 INFO     wrote the generated_agent plan summary artifact="generated_agent_plan_summary.json" label="profile plan, before stop conditions" ideal_prefix_hit_rate="an upper bound under unlimited cache and ideal routing" (generated_agent_plan.rs)
... (1 line omitted)
11:06:24.131 INFO     generated_agent plan context: failure policy continue; run seed ignored artifact="generated_agent_plan_context.json" failure_policy="continue" weaker_conditions=["benchmark_id-derived execution_nonce: reusing an authored or pinned benchmark_id replays wire session ids and the default run salt; benchmark_id origin is unavailable, so freshness is not established"] (generated_agent_plan.rs)
... (131 lines omitted)
                                                        NVIDIA AIPerf | LLM Metrics
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃                                        Metric ┃        avg ┃        min ┃        max ┃        p99 ┃        p90 ┃        p50 ┃        std ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│                      Time to First Token (ms) │     873.48 │     264.87 │   3,035.59 │   2,854.36 │   1,860.92 │     569.68 │     683.54 │
│              Theoretical Prefix Cache Hit (%) │      93.54 │        N/A │        N/A │        N/A │        N/A │        N/A │        N/A │
... (2 lines omitted)
│                          Request Latency (ms) │     874.58 │     264.87 │   3,036.57 │   2,855.35 │   1,862.69 │     569.68 │     683.50 │
... (5 lines omitted)
│               Output Sequence Length (tokens) │     423.49 │      26.00 │   2,291.00 │   1,938.62 │     783.80 │     294.00 │     428.19 │
│                Input Sequence Length (tokens) │  35,490.74 │  28,018.00 │  50,167.00 │  49,121.20 │  43,802.20 │  33,406.00 │   5,957.75 │
... (2 lines omitted)
│             Request Throughput (requests/sec) │       0.48 │        N/A │        N/A │        N/A │        N/A │        N/A │        N/A │
... (3 lines omitted)
│                      Request Count (requests) │      43.00 │        N/A │        N/A │        N/A │        N/A │        N/A │        N/A │
└───────────────────────────────────────────────┴────────────┴────────────┴────────────┴────────────┴────────────┴────────────┴────────────┘
... (48 lines omitted)
Benchmark Duration: 52.78 sec
... (6 lines omitted)
```

The input and output lengths are the profile's: prompts of 28k–50k tokens,
because each request carries the 12,000-token system prompt and the
14,000-token tool catalog before any history. The latencies are the mock
server's and say nothing about a real model.

The run stopped after 60 seconds because of `--benchmark-duration`. Without it, a `source_paced`
phase runs the profile's whole plan, which is its own stop condition. For
`claude-code.toml` that plan is 1,948 requests whose planned think times put
the client-side delay of one root session at 788 s on average and up to
3,041 s (see the plan summary below). A full drain therefore takes tens of
minutes or longer, even against the mock. Bound shipped profiles with
`--benchmark-duration` while you experiment (see [Stop conditions](#stop-conditions)).

The phase kind was not authored here. When the dataset is `generated_agent`
and you author no phase kind, `--request-rate` or rate series, AIPerf writes a
`source_paced` profiling phase: the profile's `[load]` section sets the pace.

## Inspect a plan without sending traffic

`aiperf graph explain` plans a profile and prints its summary. Nothing is sent:

```bash
aiperf graph explain rust/profiles/agent/claude-code.toml --graph-format generated_agent --output-format json
```

```json
{
  "profile_digest_sha256": "ca5f7aaff4be3db562cd6f71944fcd117c33fd253cbd68e1271c0e3de2e44e1e",
  "load": {
    "kind": "streams",
    "num_sessions": 16,
    "concurrent_sessions": 8,
    "startup_interval_ms": 0,
    "restart_delay_ms": {
      "kind": "fixed",
      "value": 0
    },
    "duration_minutes": null
  },
  "top_level_sessions": 16,
  "duration_minutes": null,
  "sampled_trees": 16,
  "per_tree": {
    "requests": {
      "mean": 121.75,
      "p50": 83.0,
      "p90": 293.0,
      "p99": 390.0,
      "max": 390.0
    },
    "protocol_sessions": {
      "mean": 6.8125,
      "p50": 4.0,
      "p90": 15.0,
      "p99": 18.0,
      "max": 18.0
    },
    "compaction_operations": {
      "mean": 0.1875,
      "p50": 0.0,
      "p90": 1.0,
      "p99": 2.0,
      "max": 2.0
    },
    "root_session_client_delay_s": {
      "mean": 788.2568125,
      "p50": 503.927,
      "p90": 2406.489,
      "p99": 3040.959,
      "max": 3040.959
    }
  },
  "per_request": {
    "input_tokens": {
      "mean": 60605.52772073922,
      "p50": 45232.0,
      "p90": 123632.0,
      "p99": 174416.0,
      "max": 182224.0
    },
    "output_tokens": {
      "mean": 495.45020533880904,
      "p50": 294.0,
      "p90": 1095.0,
      "p99": 3190.0,
      "max": 8000.0
    },
    "ideal_prefix_hit_rate": 0.9760369104518491
  },
  "expected_totals": {
    "requests": 1948.0,
    "input_tokens": 118059568.0,
    "output_tokens": 965137.0
  },
  "arrivals": null
}
```

How to read it:

- `load` is the resolved `[load]` section: 16 trees on 8 closed-loop streams.
- `per_tree` covers up to 1,000 sampled trees: requests per tree,
  `protocol_sessions` (the root session plus every subagent session),
  compaction operations, and the client-side delay summed along the root
  session (think time, tool latency and spawn delays, not model time).
- `per_request` describes the planned input and output token budgets.
  `ideal_prefix_hit_rate` is the share of prompt blocks a cache could reuse
  under unlimited capacity and ideal routing. It is computed per tree, with the
  shared system prompt and tool catalog counted as already seen. Treat it as an
  upper bound, not a prediction.
- `expected_totals` is the whole plan.
- `arrivals` is filled in for an arrival-schedule profile (see
  [Arrival schedules](#arrival-schedules)).

This summary describes the profile's plan *before* AIPerf's stop conditions,
which is why the console calls it "profile plan, before stop conditions". A
run writes the same document as `generated_agent_plan_summary.json`.

Without `--output-format json`, the command prints the same summary followed
by every planned trace (7,884 lines for this profile):

```bash
aiperf graph explain rust/profiles/agent/claude-code.toml --graph-format generated_agent
```

```text
Plan summary (profile plan, before stop conditions):
... (70 lines omitted)
ideal_prefix_hit_rate is an upper bound under unlimited cache and ideal routing.
Input
  source: rust/profiles/agent/claude-code.toml
  format: generated_agent
  roots: 16
  nodes: 1948
  segments: 5952
  Adapter warnings
    - none
  Bundle findings
    - none
Traces
Trace generated-agent-tree-00000000
  driver: static_graph
  arrival offset: none
  warmup: no
  environment: no
  replay: no
  Profiling plan
    Counts: nodes=27, llm_nodes=27, tool_nodes=0, edges=29, channels=27
    Nodes
      t0-n0 kind=llm output=t0-n0_out inputs=- splices=- streaming=yes model=- max_tokens=397 node_min_start_delay_us=0
      t0-n1 kind=llm output=t0-n1_out inputs=t0-n0_out:1 splices=- streaming=yes model=- max_tokens=25 node_min_start_delay_us=-
      t0-n2 kind=llm output=t0-n2_out inputs=t0-n1_out:1 splices=- streaming=yes model=- max_tokens=123 node_min_start_delay_us=-
... (7790 lines omitted)
```

Each tree is one trace and each planned request is one LLM node. `inputs`
lists the nodes it waits for. `max_tokens` is that request's planned output
budget.

The profile's own `seed` decides the plan, so the graph `--seed` flag is
refused for this format:

```bash
aiperf graph explain rust/profiles/agent/claude-code.toml --graph-format generated_agent --seed 7
```

```text
aiperf graph explain: --seed does not apply to --graph-format generated_agent; the profile's own `seed` decides the plan
```

The exit status is 2.

To get the plan as data, export it. `graph export-plan` writes the summary and
one JSON row per tree:

```bash
aiperf graph export-plan rust/profiles/agent/claude-code.toml --output claude-code-plan && ls claude-code-plan
```

```text
exported 16 trees to claude-code-plan
plan-summary.json
trees.jsonl
```

Each `trees.jsonl` row lists the tree's sessions and nodes, with their
dependencies, delays, tool events and token counts. The files are written
create-new, so exporting into the same directory again is refused (exit
status 1) rather than overwriting:

```text
aiperf graph export-plan: could not export the plan
reason: creating claude-code-plan/plan-summary.json (create-new, no-follow): File exists (os error 17)
```

`aiperf graph validate` runs the same planning and reports only whether it
succeeded.

## Profile anatomy

A profile is a schema-5 TOML file:

- `schema_version = 5` is required.
- Unknown fields are refused.
- Every omitted field takes a neutral default.
- The file is opened without following symlinks and must be at most 1 MiB.

Four calibrated profiles ship in `rust/profiles/agent/`:

| Profile | Load | Shape |
| --- | --- | --- |
| `claude-code.toml` | Streams: 16 trees, 8 at a time | Long serial tool loops, blocking subagents one level deep, 30 s median human think time. Calibrated on 496 Claude Code sessions from SWE-chat. |
| `codex.toml` | Streams: 16 trees, 8 at a time | Shell-heavy loops with parallel tool batches, non-blocking child threads, compaction at 90% of the window. |
| `swe-bench.toml` | Streams: 500 trees, 32 at a time, 1–5 s restart delay | One prompt, then a long serial bash/read/edit loop, no subagents, 20 ms median think time. |
| `diurnal-8h.toml` | Arrivals: eight hourly buckets of request rates | The Claude Code shape under a day-shaped schedule. Planning it peaked at about 107 GiB resident; see [Limits](#limits-and-overrides). |

Each profile's header comment states which values were measured and which were
assumed.

Here is `claude-code.toml`, section by section.

### Top level

```toml
schema_version = 5
seed = 42
```

`seed` is the root of every random draw in the plan. Each tree `i` samples
from its own stream, so trees plan independently and in any order. A run's
`--random-seed` is refused for this format, because the profile's seed is the
plan's root.

### `[load]`: how session trees start

```toml
[load]
num_sessions = 16
concurrent_sessions = 8
```

This is a **streams** load: `concurrent_sessions` closed-loop streams, and
`num_sessions` trees in total. The other streams fields are:

- `startup_interval_ms`: spacing between the streams' first trees.
- `restart_delay_ms`: a distribution; the delay before a stream starts its
  next tree.
- `duration_minutes`: no new tree starts after this.

The alternative is an **arrival schedule** in `[load.arrivals]`. See
[Load models](#load-models).

### `[trajectory]`: turns, think time, output budgets

```toml
[trajectory]
turns = { kind = "log_normal", median = 70.0, sigma = 0.9, min = 4, max = 600 }
think_time_ms = { kind = "log_normal", median = 30000.0, sigma = 1.0, min = 2000, max = 600000 }
output_tokens = { kind = "log_normal", median = 300.0, sigma = 1.0, min = 16, max = 8000 }
```

- `turns`: turns per root session.
- `think_time_ms`: the human pause after a text-only response, before the next
  user prompt.
- `output_tokens`: each request's output budget, sent as its `max_tokens`.

### Distributions

Every sampled value uses one of three shapes. These are the profile format's
own shapes, not AIPerf's `--isl`/`--osl` distributions.

| Shape | Fields | Sample |
| --- | --- | --- |
| `{ kind = "fixed", value = N }` | `value` | Always `N` |
| `{ kind = "uniform", min = A, max = B }` | `min`, `max` | Uniform over the inclusive range |
| `{ kind = "log_normal", median = M, sigma = S, min = A, max = B }` | `median`, `sigma`, `min`, `max` | Log-normal, rounded and clamped to `[A, B]` |

All values are non-negative integers. Every numeric field must be finite.

### `[tokens]`: the prompt's segments

```toml
[tokens]
system_prefix_tokens = { kind = "fixed", value = 12000 }
tool_catalog_tokens = { kind = "fixed", value = 14000 }
repository_tokens = { kind = "log_normal", median = 3000.0, sigma = 0.8, min = 256, max = 20000 }
session_tokens = { kind = "uniform", min = 256, max = 1024 }
user_tokens = { kind = "log_normal", median = 150.0, sigma = 1.0, min = 16, max = 4096 }
tool_result_tokens = { kind = "log_normal", median = 1500.0, sigma = 0.9, min = 128, max = 16384 }
context_window_tokens = 200000
```

A session's prompt is built from segments, in this order:

1. The system prompt and tool catalog. Every tree in the run shares these.
2. A repository segment, shared by every session in one tree.
3. An environment segment unique to the session.
4. The history: user prompts, assistant outputs and tool results.

Each segment is rounded up to whole blocks of `block_size` tokens (default 16).
Planned input lengths are therefore multiples of the block size, and equal
blocks carry equal content, which is what makes prefix reuse measurable.
`context_window_tokens` is the window compaction is measured against.

In token mode, `alphabet_size ^ block_size` must cover all `2^64` block labels.
With the full 1,024-token alphabet, `block_size` must be at least 7; a smaller
alphabet can require larger blocks. Insufficient capacity is refused, not rounded
up. This codeword constraint belongs to generated-agent token mode, not to the
length-only expansion used by `agentic_mooncake` or `applied_compute_agentic`.

### `[behavior]`: what each turn does

```toml
[behavior]
tool_probability = 0.62
parallel_tool_probability = 0.0
subagent_probability = 0.06
swarm_probability = 0.02
completion_probability = 0.01
```

Each non-final turn samples one action:

- text (the remaining probability);
- one tool call;
- a parallel tool batch;
- a subagent;
- a swarm;
- completion, which ends the session early.

Subagents and swarms are not sampled at `max_depth`, and completion is not
sampled before the second turn.

### `[compaction]`

```toml
[compaction]
trigger_fraction = 0.9
```

Compaction triggers when the context reaches
`context_window_tokens × trigger_fraction`. It emits one chain of attempts
sharing an operation ID. Exactly one attempt, `apply_once`, rewrites the
context to:

- the stable prefix;
- a summary;
- the most recent `retained_recent_tokens`.

The other fields:

- `enabled`;
- `summary_input_tokens` and `summary_output_tokens`;
- `retained_recent_tokens`;
- `abort_probability`, `retry_probability`, `max_attempts` and
  `abort_after_ms`.

Besides `apply_once`, an operation may contain a `no_mutation_aborted` attempt
and a `duplicate_noop` attempt. The `no_mutation_aborted` attempt is cancelled
by the client `abort_after_ms` after dispatch. A profile that enables abort or
retry attempts must set `max_attempts` to at least 2.

### `[subagents]`

```toml
[subagents]
max_depth = 1
turns = { kind = "log_normal", median = 10.0, sigma = 0.6, min = 2, max = 60 }
fanout = { kind = "uniform", min = 2, max = 3 }
blocking_probability = 1.0
```

- `max_depth`: nesting below the root.
- `turns`: turns per child session.
- `fanout`: children per spawn.
- `spawn_delay_ms`: delay before a child's first request.
- `blocking_probability`: the chance that the parent waits for every child's
  final request before its next turn.

A non-blocking parent continues after its spawning turn. Its children can
outlive the root session and overlap the stream's next tree.

### `[tools]` and `[[tools.classes]]`

```toml
[[tools.classes]]
name = "read"
weight = 0.30
latency_ms = { kind = "log_normal", median = 40.0, sigma = 0.8, min = 5, max = 2000 }
result_tokens = { kind = "log_normal", median = 1200.0, sigma = 1.0, min = 32, max = 16000 }
error_probability = 0.02
```

Each tool call draws a class by `weight`, and the next turn waits for the
slowest call in the batch. A failed call (`error_probability`) is retried with
the `[tools]` table's `retry_probability`, which adds a second latency and
result. `[tools]` also sets `parallel_count`, the size of a parallel batch. No
tool is executed: tools exist only as planned latency and result tokens.

### `[limits]`

`max_nodes`, `max_sessions` and `max_total_input_tokens` cap one tree. A tree
that would exceed them is cut short and listed in the plan-context artifact. A
profile may lower these limits but not raise them above AIPerf's own caps; see
[Limits and overrides](#limits-and-overrides).

### Defaults

Every field you omit takes the default below:

| Field | Default |
| --- | --- |
| `load` | streams, `num_sessions = 16`, `concurrent_sessions = 8`, no startup interval or restart delay |
| `trajectory.turns` / `think_time_ms` / `output_tokens` | uniform 4–10 / log-normal 750 ms (σ 0.8, 25–15,000) / log-normal 450 (σ 0.9, 16–4,096) |
| `tokens.block_size` / `context_window_tokens` | 16 / 128,000 |
| `tokens.system_prefix_tokens` / `tool_catalog_tokens` | fixed 7,000 / fixed 11,000 |
| `behavior` tool / parallel / subagent / swarm / completion | 0.48 / 0.08 / 0.10 / 0.025 / 0.10 |
| `compaction` | enabled, `trigger_fraction = 0.78`, `retained_recent_tokens = 8,192`, `max_attempts = 3`, no aborts or retries |
| `subagents` | `max_depth = 2`, `fanout` uniform 2–4, `blocking_probability = 0.72` |
| `tools.retry_probability` | 0.35 |
| `limits` | `max_nodes = 10,000`, `max_sessions = 1,000`, `max_total_input_tokens = 250,000,000` |

### Profile refusals

A profile must declare `schema_version = 5`; any other version is refused:

```bash
sed 's/^schema_version = 5/schema_version = 6/' agent-smoke.toml > agent-schema6.toml
aiperf graph validate agent-schema6.toml --graph-format generated_agent
```

```text
aiperf graph validate: graph input could not be lowered
reason: unsupported generator schema version 6, expected 5
```

The exit status is 1. A profile with an unknown field is refused the same
way. The harness dialect is not part of the profile: it is chosen at run time
with `--agent-harness-headers {claude-code|codex}` and never changes the plan.

## A small profile for experiments

The shipped profiles are sized for real benchmarks. The rest of this page uses
the profile below, which plans 74 requests across 6 trees and drains in a few
seconds. It enables tools, subagents and compaction. Save it as
`agent-smoke.toml`:

```toml
schema_version = 5
seed = 7

[load]
num_sessions = 6
concurrent_sessions = 3

[trajectory]
turns = { kind = "uniform", min = 6, max = 12 }
think_time_ms = { kind = "fixed", value = 50 }
output_tokens = { kind = "log_normal", median = 64.0, sigma = 0.5, min = 16, max = 256 }

[tokens]
system_prefix_tokens = { kind = "fixed", value = 1024 }
tool_catalog_tokens = { kind = "fixed", value = 512 }
repository_tokens = { kind = "fixed", value = 512 }
session_tokens = { kind = "uniform", min = 64, max = 128 }
user_tokens = { kind = "log_normal", median = 96.0, sigma = 0.6, min = 16, max = 512 }
tool_result_tokens = { kind = "log_normal", median = 256.0, sigma = 0.8, min = 32, max = 1024 }
context_window_tokens = 10240

[behavior]
tool_probability = 0.5
parallel_tool_probability = 0.1
subagent_probability = 0.15
swarm_probability = 0.0
completion_probability = 0.05

[compaction]
trigger_fraction = 0.6

[subagents]
max_depth = 1
turns = { kind = "uniform", min = 2, max = 3 }
fanout = { kind = "fixed", value = 2 }
blocking_probability = 1.0

[[tools.classes]]
name = "read"
weight = 0.5
latency_ms = { kind = "log_normal", median = 40.0, sigma = 0.5, min = 5, max = 200 }
result_tokens = { kind = "log_normal", median = 256.0, sigma = 0.8, min = 32, max = 1024 }
error_probability = 0.0

[[tools.classes]]
name = "shell"
weight = 0.5
latency_ms = { kind = "log_normal", median = 150.0, sigma = 0.8, min = 10, max = 1000 }
result_tokens = { kind = "log_normal", median = 192.0, sigma = 1.0, min = 16, max = 1024 }
error_probability = 0.1
```

```bash
aiperf graph explain agent-smoke.toml --graph-format generated_agent --output-format json
```

```text
{
  "profile_digest_sha256": "ff08e741af84c3c51d4bbefe398aebf2d0e1f69653ff7320bc3c6e2bb8e957d1",
... (13 lines omitted)
  "sampled_trees": 6,
  "per_tree": {
    "requests": {
      "mean": 12.333333333333334,
... (12 lines omitted)
    "compaction_operations": {
      "mean": 0.8333333333333334,
... (28 lines omitted)
    "ideal_prefix_hit_rate": 0.7645663774052713
  },
  "expected_totals": {
    "requests": 74.0,
    "input_tokens": 296848.0,
    "output_tokens": 13101.0
  },
  "arrivals": null
}
```

Run it with Codex headers, the Dynamo session-final marker and the
plan-fidelity gate:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --agent-harness-headers codex --dynamo-session-final \
  --plan-fidelity-gate \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-smoke
```

```text
... (98 lines omitted)
11:08:29.825 INFO     Processed 74 valid requests and 0 errors (74 total). (coordinator.rs)
... (68 lines omitted)
│              Theoretical Prefix Cache Hit (%) │      76.46 │       N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
... (16 lines omitted)
│                      Request Count (requests) │      74.00 │       N/A │        N/A │        N/A │        N/A │        N/A │       N/A │
... (49 lines omitted)
Benchmark Duration: 4.93 sec
... (6 lines omitted)
```

The whole plan of 74 requests ran, and the run exits with status 0. Here the
report's `Theoretical Prefix Cache Hit` (76.46%) equals the plan's
`ideal_prefix_hit_rate` (0.7646), because every planned request was sent. In
the quickstart they differ (93.54% against 0.976), because the duration bound
sent only 43 of 1,948 planned requests.

## Reading a run

### Artifacts

```bash
ls artifacts/agent-quickstart
```

```text
aiperf-v2.json
generated_agent_plan_context.json
generated_agent_plan_summary.json
gpu_telemetry_export.jsonl
logs
memory_inventory_admission.json
memory_inventory_final.json
profile_export.jsonl
profile_export_aiperf.csv
profile_export_aiperf.json
profile_export_console.txt
server_metrics_export.csv
server_metrics_export.json
```

Two artifacts are specific to this format. Both are written before the first
request is sent:

- `generated_agent_plan_summary.json` is the plan summary shown above. It is
  byte-equal to the `plan-summary.json` that `graph export-plan` writes, and
  `graph explain --output-format json` prints the same document byte for byte.
- `generated_agent_plan_context.json` records what AIPerf did with the plan.

```bash
cat artifacts/agent-quickstart/generated_agent_plan_context.json
```

```json
{
  "schema_version": "1",
  "summary_artifact": "generated_agent_plan_summary.json",
  "summary_label": "profile plan, before stop conditions",
  "profile_digest_sha256": "ca5f7aaff4be3db562cd6f71944fcd117c33fd253cbd68e1271c0e3de2e44e1e",
  "stop_conditions": {
    "phases": [
      {
        "name": "profiling",
        "requests": null,
        "sessions": null,
        "duration_s": 60.0,
        "grace_period_s": 30.0
      }
    ]
  },
  "truncated_trees": {
    "evaluated": true,
    "trees": []
  },
  "harness_dialect": "claude-code",
  "dynamo_session_final": false,
  "plan_fidelity_gate": false,
  "endpoint_type": "chat",
  "salt": "run",
  "effective_salt": 9824246590007774929,
  "arrival_rate_scale": null,
  "concurrency": null,
  "execution_nonce": "8856bc38-f741-8ed1-a2ae-bb46f1eb448b",
  "execution_nonce_origin": "minted",
  "replayed_identity": null,
  "run_seed": {
    "authored": null,
    "ignored": true,
    "plan_seed": 42
  },
  "failure_policy": "continue",
  "weaker_conditions": [
    "benchmark_id-derived execution_nonce: reusing an authored or pinned benchmark_id replays wire session ids and the default run salt; benchmark_id origin is unavailable, so freshness is not established"
  ]
}
```

Key fields:

- `stop_conditions` are the bounds that applied on top of the plan.
- `truncated_trees` lists any tree cut short by a per-tree limit.
- `execution_nonce` is a UUIDv8 derived from the resolved `benchmark_id`, unless
  `--agent-execution-nonce` supplies one. Ordinary CLI invocations get fresh
  benchmark IDs. Together with the phase, the nonce seeds wire session IDs.
- `execution_nonce_origin: "minted"` retains the artifact spelling for a
  parent-supplied nonce, not a freshness or independent-entropy guarantee.
  The resolved run does not retain benchmark-ID origin, so `replayed_identity` is `null` and the weaker condition warns that
  reusing an authored/pinned ID replays wire sessions and the default salt.
- `effective_salt` is derived from the nonce and mixed into every block after
  the shared prefix. Fresh IDs change this salted content across runs;
  authored/pinned identity replay can reuse warmed KV. The shared system
  prompt and tool catalog stay identical across runs.
- `failure_policy` is always `continue` for this format; see
  [Failed requests](#failed-requests-and-the-plan-fidelity-gate).
- `weaker_conditions` lists load overrides and identity replay or uncertainty
  that limit fidelity or cache-independence claims.

`aiperf-v2.json` carries a graph block with `sessions_started`: the number of
sessions whose first request was sent.

### Per-request records

`profile_export.jsonl` has one row per request. Lineage comes through the
usual keys: `conversation_id` (one per tree), `x_correlation_id` (tree and
session), `turn_index` (the request's position in its session) and
`agent_depth`. Generated-agent rows also carry these fields, and omit any that
do not apply:

| Field | Meaning |
| --- | --- |
| `agent_request_class` | `main`, `subagent` or `compaction` |
| `input_trigger` | What produced this request's newest input: `user_message`, `tool_result` or `other` (compaction attempts, for example) |
| `tool_classes` | The tool classes whose results this request carries, one entry per call |
| `planned_input_tokens` | The planned prompt length, beside AIPerf's `input_sequence_length` and the server's `usage_prompt_tokens` |
| `compaction_operation_id`, `compaction_attempt`, `compaction_expected_effect` | Compaction attempts only; the effect is `apply_once`, `no_mutation_aborted` or `duplicate_noop` |
| `predecessor_failed` | `true` when a request this one depended on failed |
| `cancelled_by_plan` | Planned-abort attempts only: `true` when the planned client cancellation fired. A fired abort is not counted as an error. |

```bash
python3 - <<'EOF'
import collections, json

rows = [json.loads(line) for line in open("artifacts/agent-quickstart/profile_export.jsonl")]
print(len(rows), "records")
for key in ("agent_request_class", "input_trigger"):
    print(key, dict(collections.Counter(row["metadata"].get(key) for row in rows)))
first = rows[0]
keys = ("conversation_id", "turn_index", "agent_depth", "agent_request_class",
        "input_trigger", "tool_classes", "planned_input_tokens", "predecessor_failed")
print(json.dumps({key: first["metadata"].get(key) for key in keys}, indent=1))
print("input_sequence_length:", first["metrics"]["input_sequence_length"]["value"])
print("run.graph:", json.load(open("artifacts/agent-quickstart/aiperf-v2.json"))["run"]["graph"])
EOF
```

```text
43 records
agent_request_class {'main': 36, 'subagent': 7}
input_trigger {'user_message': 18, 'tool_result': 25}
{
 "conversation_id": "generated-agent-tree-00000002::instance-2",
 "turn_index": 0,
 "agent_depth": 0,
 "agent_request_class": "main",
 "input_trigger": "user_message",
 "tool_classes": [
  "shell"
 ],
 "planned_input_tokens": 31216,
 "predecessor_failed": false
}
input_sequence_length: 31172
run.graph: {'input_format': 'generated_agent', 'root_count': 16, 'node_count': 1948, 'worker_count': 23, 'phase_count': 1, 'sessions_started': 11}
```

Compaction rows come from the smoke run, where the small context window forces
compaction:

```bash
python3 - <<'EOF'
import collections, json

rows = [json.loads(line) for line in open("artifacts/agent-smoke/profile_export.jsonl")]
print(len(rows), "records")
print(dict(collections.Counter(row["metadata"]["agent_request_class"] for row in rows)))
for row in rows:
    meta = row["metadata"]
    if meta.get("compaction_operation_id"):
        keys = ("agent_request_class", "compaction_operation_id", "compaction_attempt",
                "compaction_expected_effect", "input_trigger", "planned_input_tokens")
        print(json.dumps({key: meta.get(key) for key in keys}, indent=1))
        break
EOF
```

```text
74 records
{'main': 47, 'subagent': 22, 'compaction': 5}
{
 "agent_request_class": "compaction",
 "compaction_operation_id": "compaction-generated-0000000000000007-t2-s0-0-8",
 "compaction_attempt": 1,
 "compaction_expected_effect": "apply_once",
 "input_trigger": "other",
 "planned_input_tokens": 7104
}
```

## Endpoint choice: text or exact token IDs

There is no content option: the endpoint type decides how a prompt reaches the
server.

**Ordinary endpoints** (`chat`, `messages`, `responses`, `completions`, …)
receive messages built from the planned blocks. Each segment is its own
message:

- the system prompt and tool catalog form one `system` message;
- assistant segments are `assistant` messages;
- every other segment is a `user` message.

Consecutive `user` messages are never merged, so a tree's first request opens
with `system, user, user, user`. AIPerf checks the planned length in its own
token-ID space. The server then applies its chat template and re-tokenizes, so
the token counts it sees, and its KV-block alignment, drift from the plan. In
the record above, AIPerf's own count of the rendered prompt
(`input_sequence_length`, 31,172) is already 44 tokens off the plan (31,216).
The server's `usage_prompt_tokens` sits beside both in the record. The mock
server's usage figures are its own simulation, not a model's, so do not read
drift from them.

> **Chat templates that enforce alternation.** A frontend whose chat template
> requires strictly alternating user and assistant roles refuses the leading
> run of `user` messages, and the run fails at its first request.
> `mistralai/Mistral-7B-Instruct-v0.3` is one such template.

To make generation run to each planned budget on a text endpoint, pass
`--extra-inputs ignore_eos:true` as for any workload. The source adds no
vendor-specific body field.

**Token-exact mode.** Use `--endpoint-type nvext_token_data` when prefix-cache
fidelity matters. Each request then carries its exact planned token IDs in
`nvext.token_data`, so the server sees the plan's block boundaries:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type nvext_token_data --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --tokenizer HuggingFaceTB/SmolLM2-135M-Instruct \
  --ui none \
  --artifact-dir artifacts/agent-token-mode
```

The run sends all 74 requests and exits 0. It logs a `generated_agent token
dictionary manifest` line with the token alphabet's digests. The request body,
read back from the mock server's recording:

```bash
python3 - <<'EOF'
import json

for line in open("mock-requests.jsonl.bodies.jsonl"):
    body = json.loads(line)["request_body"]
    if "nvext" in body:
        shown = {key: body[key] for key in ("messages", "temperature", "max_tokens", "ignore_eos", "stream_options")}
        shown["nvext.token_data"] = f"{len(body['nvext']['token_data'])} ids, first {body['nvext']['token_data'][:6]}"
        print(json.dumps(shown, indent=1))
        break
EOF
```

```json
{
 "messages": [
  {
   "role": "user",
   "content": "shape replay"
  }
 ],
 "temperature": 0.0,
 "max_tokens": 35,
 "ignore_eos": true,
 "stream_options": {
  "include_usage": true
 },
 "nvext.token_data": "2192 ids, first [775, 409, 61, 944, 806, 46]"
}
```

The `messages` value is a fixed placeholder. The prompt is the 2,192 IDs in
`nvext.token_data`, the planned input length. The endpoint supplies
`temperature: 0.0`, `ignore_eos: true`, streaming with usage, and the
`max_tokens` spelling filled from the planned output budget.

The token alphabet is the first 1,024 ordinary token IDs of the run
tokenizer, after special tokens are excluded. Building it needs the
tokenizer's local model directory, with `tokenizer.json` and four metadata
files. A tokenizer without one is refused rather than run with a different
alphabet:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type nvext_token_data --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --tokenizer builtin \
  --ui none \
  --artifact-dir artifacts/agent-token-builtin
```

```text
... (13 lines omitted)
╭─ AIPerf System Exit Errors ──────────────────────────────────────────────────╮
│ • Service: preparation                                                       │
│    Operation: preparation_failed                                             │
│    Error: Unknown                                                            │
│    Reason: loading direct authored graph input: generated_agent token-ID     │
│            planning (an endpoint that requires raw token IDs)                │
│            needs the run tokenizer's local model directory                   │
│            (tokenizer.json and the generation_config.json,                   │
│            config.json, tokenizer_config.json and                            │
│            special_tokens_map.json metadata files); tokenizer                │
│            "o200k_base" has none, so token mode is refused rather            │
│            than run with a different alphabet                                │
╰──────────────────────────────────────────────────────────────────────────────╯
... (2 lines omitted)
```

The exit status is 1.

## Harness headers

`--agent-harness-headers` selects which harness's identity headers each request
carries. The choice is a wire choice: it never changes the plan.

| Dialect | Headers |
| --- | --- |
| `none` (default) | None. Only AIPerf's own transport headers. |
| `claude-code` | `x-claude-code-session-id` (the tree's root session), `x-claude-code-request-class` (`main`/`subagent`/`compaction`), `x-claude-code-prompt-id`, `x-claude-code-agent-id` and `x-claude-code-agent-type` on subagent requests, `x-claude-code-parent-agent-id` on nested subagents, compaction markers, and `x-claude-code-prev-tool-durations` |
| `codex` | `originator: codex_cli_rs`, `session-id`, `thread-id`, `x-client-request-id`, `x-codex-window-id`, `x-codex-parent-thread-id` and `x-openai-subagent: collab_spawn` on child threads, and `x-codex-turn-metadata` |

Pick the dialect that matches the harness your serving stack is tuned for.
Dynamo, for example, maps these headers to session, subagent and compaction
identity. `--dynamo-session-final` adds `x-dynamo-session-final: true` to each
session's last request, whatever the dialect, so the server can release
session state. `x-dynamo-session-id` is never sent.

A quickstart request after a tool call, from the mock server's recording:

```bash
python3 - <<'EOF'
import json

for line in open("mock-requests.jsonl.bodies.jsonl"):
    record = json.loads(line)
    headers = {name.lower(): value for name, value in record["headers"]}
    if "x-claude-code-prev-tool-durations" in headers:
        print(json.dumps({k: v for k, v in sorted(headers.items()) if k.startswith("x-claude-code-")}, indent=1))
        print([message["role"] for message in record["request_body"]["messages"]])
        break
EOF
```

```text
{
 "x-claude-code-prev-tool-durations": "Grep=52",
 "x-claude-code-prompt-id": "b83a15c4-c9b2-4c17-9d93-b13820815d6f",
 "x-claude-code-request-class": "main",
 "x-claude-code-session-id": "c2e41eea-71b0-498a-b617-095f95c4db12"
}
['system', 'user', 'user', 'user', 'assistant', 'user']
```

The profile's `search` tool class is reported as Claude Code's `Grep`. The
other mappings are `read→Read`, `shell→Bash`, `patch→Edit`,
`network→WebFetch` and `orchestration→TodoWrite`.

A Codex child thread's last request, from the smoke run:

```bash
python3 - <<'EOF'
import json

for line in open("mock-requests.jsonl.bodies.jsonl"):
    record = json.loads(line)
    headers = {name.lower(): value for name, value in record["headers"]}
    if "x-dynamo-session-final" in headers and "x-codex-parent-thread-id" in headers:
        names = ("originator", "session-id", "thread-id", "x-client-request-id", "x-codex-window-id",
                 "x-codex-parent-thread-id", "x-openai-subagent", "x-codex-turn-metadata",
                 "x-dynamo-session-final")
        print(json.dumps({name: headers[name] for name in names if name in headers}, indent=1))
        break
EOF
```

```json
{
 "originator": "codex_cli_rs",
 "session-id": "7b8cb8e3-1122-40a8-b1fb-522cb49f5312",
 "thread-id": "5a3aa8e1-0842-4fee-802b-4a9395c4e0ac",
 "x-client-request-id": "5a3aa8e1-0842-4fee-802b-4a9395c4e0ac",
 "x-codex-window-id": "5a3aa8e1-0842-4fee-802b-4a9395c4e0ac:0",
 "x-codex-parent-thread-id": "7b8cb8e3-1122-40a8-b1fb-522cb49f5312",
 "x-openai-subagent": "collab_spawn",
 "x-codex-turn-metadata": "{\"parent_thread_id\":\"7b8cb8e3-1122-40a8-b1fb-522cb49f5312\",\"request_kind\":\"turn\",\"session_id\":\"7b8cb8e3-1122-40a8-b1fb-522cb49f5312\",\"subagent_kind\":\"thread_spawn\",\"thread_id\":\"5a3aa8e1-0842-4fee-802b-4a9395c4e0ac\",\"turn_id\":\"77f78fb2-288a-4dc3-b9ca-a8bc33f1afac\",\"window_id\":\"5a3aa8e1-0842-4fee-802b-4a9395c4e0ac:0\",\"window_number\":0}",
 "x-dynamo-session-final": "true"
}
```

The session IDs are UUIDs derived from the run's execution nonce, the phase
and the planned session, so they are new on every run.

AIPerf owns the harness header names, `x-request-id` and the
`x-dynamo-session-*` names. It refuses them in `-H`, whatever the dialect:

```bash
aiperf profile --model mock-model --url http://127.0.0.1:8000 --endpoint-type chat --streaming \
  --input-file agent-smoke.toml --custom-dataset-type generated_agent \
  --agent-harness-headers claude-code -H "x-claude-code-session-id: mine" \
  --tokenizer Qwen/Qwen3-0.6B --ui none --artifact-dir artifacts/agent-managed-header
```

```text
aiperf: error: static validation of the resolved run
  caused by: generated_agent refuses the authored header "x-claude-code-session-id": it is a managed harness header name, owned by the plan whatever the dialect
```

A dialect combined with `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true`
is refused too:

```bash
AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true aiperf profile --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming --input-file agent-smoke.toml --custom-dataset-type generated_agent \
  --agent-harness-headers codex --tokenizer Qwen/Qwen3-0.6B --ui none --artifact-dir artifacts/agent-env-conflict
```

```text
aiperf: error: static validation of the resolved run
  caused by: generated_agent refuses a harness header dialect with AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID enabled: the toggle would add an x-dynamo-session-id the plan never sends; unset it or use harness_headers = none
```

Both exit with status 1 before any request is sent.

## Load models

A `generated_agent` run has one phase kind, `source_paced`: the profile's
`[load]` section is authoritative. There are two load models.

| Profile load | How trees start |
| --- | --- |
| **Streams** (`num_sessions`, `concurrent_sessions`, `startup_interval_ms`, `restart_delay_ms`, `duration_minutes`) | `concurrent_sessions` stream slots. Tree `i` runs on slot `i mod concurrent_sessions`. A slot's next tree starts after the restart delay, measured from the previous tree's last root-session request. Non-blocking children may still be running. |
| **Arrivals** (`[load.arrivals]`: `bucket_minutes`, `sessions_per_minute` or `requests_per_second`, `interpolation`) | Each tree starts at its planned arrival time, sampled from the piecewise rate schedule. `interpolation` is `step` (default) or `linear`. |

Under streams, a slower server lowers the request rate. Under arrivals, a
slower server raises live concurrency.

### Overriding the stream count

`--concurrency` does not select another phase kind. It replaces a streams
profile's `concurrent_sessions`. The trees themselves are unchanged; only
their assignment to slots changes. This lets you sweep concurrency without
editing a calibrated profile:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --concurrency 2 \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-concurrency-2
```

The run sends the same 74 requests and exits 0. The override is recorded:

```bash
python3 -c 'import json; c = json.load(open("artifacts/agent-concurrency-2/generated_agent_plan_context.json")); print(json.dumps({k: c[k] for k in ("concurrency", "weaker_conditions")}, indent=1))'
```

```json
{
 "concurrency": 2,
 "weaker_conditions": [
  "benchmark_id-derived execution_nonce: reusing an authored or pinned benchmark_id replays wire session ids and the default run salt; benchmark_id origin is unavailable, so freshness is not established",
  "concurrency override: this run replaces the profile's concurrent_sessions, so its resolved load differs from the profile's and it makes no plan byte-equality claim"
 ]
}
```

### Arrival schedules

Save this as `agent-arrivals.toml`. It is two 15-second buckets, at 8 and then
24 sessions per minute:

```toml
schema_version = 5
seed = 7

[load.arrivals]
bucket_minutes = 0.25
sessions_per_minute = [8.0, 24.0]
interpolation = "step"

[trajectory]
turns = { kind = "uniform", min = 3, max = 6 }
think_time_ms = { kind = "fixed", value = 50 }
output_tokens = { kind = "fixed", value = 32 }

[tokens]
system_prefix_tokens = { kind = "fixed", value = 512 }
tool_catalog_tokens = { kind = "fixed", value = 256 }
repository_tokens = { kind = "fixed", value = 256 }
session_tokens = { kind = "fixed", value = 64 }
user_tokens = { kind = "fixed", value = 64 }
tool_result_tokens = { kind = "fixed", value = 128 }

[subagents]
max_depth = 0
```

For an arrival schedule, the plan summary adds a per-bucket table:

```bash
aiperf graph explain agent-arrivals.toml --graph-format generated_agent --output-format json
```

```text
... (67 lines omitted)
  "arrivals": {
    "bucket_minutes": 0.25,
    "calibration_requests_per_tree": null,
    "buckets": [
      {
        "start_minute": 0.0,
        "configured_rate": 8.0,
        "sessions_per_minute": 8.0,
        "sampled_sessions": 4,
        "expected_requests_per_second": 1.0181818181818183
      },
      {
        "start_minute": 0.25,
        "configured_rate": 24.0,
        "sessions_per_minute": 24.0,
        "sampled_sessions": 7,
        "expected_requests_per_second": 1.7818181818181817
      }
    ]
  }
}
```

`--agent-arrival-rate-scale` multiplies every rate in the schedule. Run the
profile as written, then scaled by 2:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-arrivals.toml \
  --custom-dataset-type generated_agent \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-arrivals

aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-arrivals.toml \
  --custom-dataset-type generated_agent \
  --agent-arrival-rate-scale 2 \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-arrivals-x2
```

Both exit 0, after 28.63 s and 24.57 s of benchmark time:

```bash
python3 - <<'EOF'
import json

for run in ("agent-arrivals", "agent-arrivals-x2"):
    summary = json.load(open(f"artifacts/{run}/generated_agent_plan_summary.json"))
    graph = json.load(open(f"artifacts/{run}/aiperf-v2.json"))["run"]["graph"]
    print(run, "rates:", summary["load"]["rates"], "planned sessions:", summary["top_level_sessions"],
          "expected requests:", summary["expected_totals"]["requests"], "sessions_started:", graph["sessions_started"])
EOF
```

```text
agent-arrivals rates: [8.0, 24.0] planned sessions: 11 expected requests: 42.0 sessions_started: 11
agent-arrivals-x2 rates: [16.0, 48.0] planned sessions: 13 expected requests: 51.0 sessions_started: 13
```

Arrival times are sampled, so doubling the rate does not double a small plan
exactly: this seed plans 13 sessions instead of 11. The scaled run's plan
context lists an "arrival rate override" under `weaker_conditions`.

### Refused load settings

Each override is refused where it has no meaning. `--request-rate` is refused
because the profile plans its load in sessions:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --request-rate 5 \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-request-rate
```

```text
aiperf: error: materialize sweep coordinate 0 (base)
  caused by: validate canonical benchmark configuration
  caused by: generated_agent phase "profiling" must be source_paced: the profile's load section sets the pace, so --request-rate and other phase kinds (author the stream count as the source_paced phase's concurrency) are refused
```

The same command with `--agent-arrival-rate-scale 2` in place of
`--request-rate 5` fails on a streams profile:

```text
... (3 lines omitted)
11:09:38.472 ERROR    AIPerf run failed: generated_agent_plan_artifacts_failed: preparing the generated_agent plan artifacts before sending: invalid `dataset.options.arrival_rate_scale`: an arrival-rate scale applies to an arrival schedule; this profile's load is streams (profile.rs)
... (12 lines omitted)
```

`--concurrency 4` against `agent-arrivals.toml` fails the other way round:

```text
... (3 lines omitted)
11:11:03.128 ERROR    AIPerf run failed: generated_agent_plan_artifacts_failed: preparing the generated_agent plan artifacts before sending: invalid `phase.concurrency`: a source_paced concurrency (--concurrency) replaces a streams profile's concurrent_sessions; this profile's load is an arrival schedule, which has no stream count (profile.rs)
... (13 lines omitted)
```

`--random-seed 1` in place of `--request-rate 5`:

```text
aiperf: error: static validation of the resolved run
  caused by: generated_agent refuses an authored run --random-seed: the profile's `seed` is the plan root
```

All four exit with status 1. These are also refused for this format: `--warmup-concurrency`, `--warmup-request-rate`, a phase
request-cancellation policy, `agentic_cache_warmup_duration`, and cache-bust
targets.

### Stop conditions

A `source_paced` phase needs no stop condition, because the plan is finite and
the source ends when it is exhausted. You can still bound a run:

- `--benchmark-duration` stops sending at the deadline; in-flight requests
  finish. Use this to bound the shipped profiles, as the quickstart does.
- `--num-sessions` caps the number of sessions admitted.
- `--request-count` caps admission on a profile with a fixed tree count.
  `--request-count 8` and `16` against `claude-code.toml` sent exactly that
  many requests and finished. **Observed limitation:** `--request-count 32` and
  `64` against the same profile sent exactly that many requests and then made
  no further progress. One run sat idle for 33 minutes, wrote no records, and
  was stopped by hand. `agent-smoke.toml`, with its 50 ms think time, is not
  affected. Prefer `--benchmark-duration` with profiles that plan long think
  times.

## Duration-only profiles

A streams profile with `duration_minutes` and no `num_sessions` has no fixed
tree count. AIPerf plans its trees lazily, one when a stream slot asks for the
next, and releases each tree when its trace completes. Save this as
`agent-duration.toml`:

```toml
schema_version = 5
seed = 7

[load]
concurrent_sessions = 3
duration_minutes = 0.25

[trajectory]
turns = { kind = "uniform", min = 6, max = 12 }
think_time_ms = { kind = "fixed", value = 50 }
output_tokens = { kind = "fixed", value = 32 }
```

A lazily planned phase cannot honour a request count, so `--request-count` is
refused. The refusal comes at phase preparation, after setup, because laziness
is a property of the profile file, and `aiperf config validate` does not read
that file:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-duration.toml \
  --custom-dataset-type generated_agent \
  --request-count 20 \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-duration-request-count
```

```text
... (29 lines omitted)
11:11:36.387 ERROR    AIPerf run failed: execution_failed: a lazily planned stream phase cannot be bounded by a request count (`--request-count` / `requests`): its admission is the source's own plan, so it cannot honour a per-dispatch budget. Author `sessions` or `duration` on this phase instead (`--num-sessions` / `--benchmark-duration` for the profiling phase, the warmup items for a warmup). (profile.rs)
... (15 lines omitted)
```

The exit status is 1. Without the count, the run sends requests for the
profile's 15 seconds and exits 0. It processed 63 requests in 24.46 s of
benchmark time:

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-duration.toml \
  --custom-dataset-type generated_agent \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-duration
```

```bash
python3 - <<'EOF'
import json

base = "artifacts/agent-duration"
print("truncated_trees:", json.load(open(f"{base}/generated_agent_plan_context.json"))["truncated_trees"])
print("run.graph:", json.load(open(f"{base}/aiperf-v2.json"))["run"]["graph"])
print("lazy truncations:", json.load(open(f"{base}/generated_agent_lazy_truncations.json")))
EOF
```

```text
truncated_trees: {'evaluated': False, 'artifact': 'generated_agent_lazy_truncations.json', 'note': 'duration-bounded stream: trees are planned lazily and are not scanned at startup; the trees the run actually planned and cut short are reported in the named artifact after the run'}
run.graph: {'input_format': 'generated_agent', 'root_count': 0, 'node_count': 0, 'worker_count': 23, 'phase_count': 1, 'planned_on_demand': True, 'sessions_started': 12}
lazy truncations: {'evaluated': True, 'trees': []}
```

A lazy run plans nothing up front, so the graph block reports
`planned_on_demand: true` with zero roots and nodes. Truncated trees are
reported after the run, in `generated_agent_lazy_truncations.json`.

## Config v2

The same run as a Config v2 file. Save it as `agent-smoke.yaml`:

```yaml
schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint:
    url: http://127.0.0.1:8000
    type: chat
    streaming: true
  tokenizer:
    name: Qwen/Qwen3-0.6B
  dataset:
    type: file
    format: generated_agent
    path: agent-smoke.toml
  phases:
    - name: profiling
      type: source_paced
runtime:
  ui: none
```

```bash
aiperf config validate agent-smoke.yaml
```

```text
Configuration valid: agent-smoke.yaml
```

A Config v2 `type: file` dataset does not accept an `options:` block. Adding
`options: {harness_headers: codex}` under `dataset` fails validation (exit
status 1):

```text
aiperf: config invalid: analyze Config-v2 YAML agent-smoke-options.yaml
  caused by: file Config-v2 dataset rejects public dataset selectors
```

Set the generated-agent options with their CLI flags on top of the file
instead:

```bash
aiperf profile --config agent-smoke.yaml \
  --agent-harness-headers codex --dynamo-session-final \
  --artifact-dir artifacts/agent-smoke-yaml
```

```bash
python3 -c 'import json; c = json.load(open("artifacts/agent-smoke-yaml/generated_agent_plan_context.json")); print({k: c[k] for k in ("harness_dialect", "dynamo_session_final", "salt", "failure_policy")})'
```

```text
{'harness_dialect': 'codex', 'dynamo_session_final': True, 'salt': 'run', 'failure_policy': 'continue'}
```

The run sends all 74 requests and exits 0. The six flags `--agent-harness-headers`,
`--dynamo-session-final`, `--agent-arrival-rate-scale`,
`--plan-fidelity-gate`, `--agent-salt` and `--agent-execution-nonce` set the
dataset options `harness_headers`, `dynamo_session_final`,
`arrival_rate_scale`, `plan_fidelity_gate`, `salt` and `execution_nonce`.
Each is refused for any dataset format other than `generated_agent`. In a
`--config` run, `--concurrency N` sets the `source_paced` phase's stream-count
override.

The salt defaults to `run`, which derives it from the run's fresh execution
nonce. `--agent-salt` selects another mode: `none` sends unsalted block labels,
and `fixed:<u64>` replays a recorded salt, such as an earlier run's
`effective_salt`, so two runs of the same profile send identical token content.
A fixed salt takes ASCII decimal digits only (no sign, prefix or whitespace)
that fit a `u64`. The plan-context artifact records the authored `salt` and the
`effective_salt`. Config v2 has no field for the salt, so set it on the CLI
on top of `--config`.

An ordinary CLI invocation otherwise gets a fresh execution nonce, derived
from its fresh `benchmark_id`, which seeds the harness wire session IDs and the
default `run` salt. `--agent-execution-nonce <uuid>`
replays an earlier run's `execution_nonce` instead, so the run sends the same
wire session IDs and, with the default salt, the same token content. A replay
deliberately gives up the guarantee that a re-run never reuses KV cache. The
nonce must be a UUID and is refused before the run starts otherwise. The
plan-context artifact records `execution_nonce_origin: "authored"` and
`replayed_identity: true`, and lists `authored execution_nonce: this run
replays an earlier run's identity, so its request ids are not fresh` under
`weaker_conditions`.

Mounted-run producers can author or pin `benchmark_id` (the public `profile`
CLI does not expose that field). Reusing it through
`aiperf controller --benchmark-run <path>` derives the same UUIDv8 nonce,
wire session IDs and default salt, including across separate invocations.
This intentionally preserves mounted-run retry identity, but may reuse warmed
KV; do not treat those runs as cache-independent. The resolved `BenchmarkRun`
carries no benchmark-ID origin, so all benchmark-derived nonces conservatively
record `execution_nonce_origin: "minted"`,
`replayed_identity: null` and the conditional weaker condition shown above.
That warning does not assert replay occurred on an ordinary fresh-ID CLI run.
No new protocol field is needed, and authored nonce replay remains explicit.

## Failed requests and the plan-fidelity gate

Graph formats normally stop a trace at its first failed request. A
`generated_agent` run instead uses the `continue` failure policy, which cannot
be overridden: a failed request releases the requests that depend on it, so
the offered load and the session shape stay as planned. Prompts are planned,
not derived from model output, so a failed predecessor changes no later
request. Requests released this way carry `predecessor_failed: true`.

By default, a run whose requests failed still exits 0. `--plan-fidelity-gate`
makes the run judge itself against the plan. It fails (exit status 1, outcome
`plan_fidelity_gate_failed`) when any of these holds:

- a sent request failed;
- a successful request's `usage.completion_tokens` differs from its planned
  output budget, or the response has no usage;
- a planned abort did not abort as planned.

The gate is independent of `--failed-request-threshold`, and either one can
fail the run. Only profiling-phase requests are judged. An operator-cancelled
run ends `cancelled` instead.

The smoke run above passed the gate. The mock server reports
`usage.completion_tokens` equal to each request's planned budget, and nothing
failed. To see the gate fail, start a second mock server that fails its fifth
request:

```bash
aiperf-mock-server --port 8001 --fast --fail-request 5
```

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8001 \
  --endpoint-type chat --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --plan-fidelity-gate \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-gate-fail
```

```text
... (64 lines omitted)
11:08:44.376 ERROR    plan-fidelity gate failed message=plan-fidelity gate failed over 74 planned request(s): 1 request(s) failed (entrypoints.rs)
... (171 lines omitted)
11:08:44.904 ERROR    AIPerf run failed: plan_fidelity_gate_failed: plan-fidelity gate failed over 74 planned request(s): 1 request(s) failed (profile.rs)

╭─ AIPerf System Exit Errors ──────────────────────────────────────────────────╮
│ • Service: execution                                                         │
│    Operation: plan_fidelity_gate_failed                                      │
│    Error: Unknown                                                            │
│    Reason: plan-fidelity gate failed over 74 planned request(s): 1           │
│            request(s) failed                                                 │
╰──────────────────────────────────────────────────────────────────────────────╯
Log File: artifacts/agent-gate-fail/logs/aiperf.log
```

The exit status is 1. `--fail-request` fails one call per mock-server process,
so restart the mock on port 8001 before running the same command without
`--plan-fidelity-gate` and with `--artifact-dir artifacts/agent-gate-off`.
That run logs `Processed 73 valid requests and 1 errors (74 total).` and exits
0. Both runs still sent every planned request:

```bash
python3 - <<'EOF'
import json

for run in ("agent-gate-fail", "agent-gate-off"):
    rows = [json.loads(line) for line in open(f"artifacts/{run}/profile_export.jsonl")]
    errors = sum(1 for row in rows if row.get("error"))
    released = sum(1 for row in rows if row["metadata"].get("predecessor_failed"))
    print(run, "records:", len(rows), "errors:", errors, "predecessor_failed:", released)
EOF
```

```text
agent-gate-fail records: 74 errors: 1 predecessor_failed: 1
agent-gate-off records: 74 errors: 1 predecessor_failed: 1
```

## Limits and overrides

A profile is untrusted input. Fourteen bounds, per tree, per profile and per
run, stop a runaway profile
from exhausting the machine. They are set far above the largest shipped
profile, so a legitimate run does not meet them. Each has an environment
override:

| Variable | Default | Bounds |
| --- | ---: | --- |
| `AIPERF_GENERATED_AGENT_MAX_NODES` | 10,000,000 | Nodes in one tree |
| `AIPERF_GENERATED_AGENT_MAX_SESSIONS` | 1,000,000 | Sessions in one tree |
| `AIPERF_GENERATED_AGENT_MAX_STORED_TREE_TOKENS` | 4,294,967,296 | Stored unique prompt tokens in one tree |
| `AIPERF_GENERATED_AGENT_MAX_TREE_INPUT_TOKENS` | 4,000,000,000 | Cumulative input tokens in one tree |
| `AIPERF_GENERATED_AGENT_MAX_STORED_TREE_BLOCKS` | 16,777,216 | Blocks in one tree |
| `AIPERF_GENERATED_AGENT_MAX_DELAY_MS` | 31,536,000,000 | Any authored delay (one year) |
| `AIPERF_GENERATED_AGENT_MAX_BLOCK_SIZE` | 262,144 | Tokens per prompt block |
| `AIPERF_GENERATED_AGENT_MAX_CONTEXT_WINDOW_TOKENS` | 1,073,741,824 | Declared context window |
| `AIPERF_GENERATED_AGENT_MAX_DEPTH` | 1,024 | Subagent nesting |
| `AIPERF_GENERATED_AGENT_MAX_PLANNED_NODES` | 64,000,000 | Nodes in a whole eager plan |
| `AIPERF_GENERATED_AGENT_MAX_STORED_TOKENS` | 8,589,934,592 | Stored tokens in a whole eager plan |
| `AIPERF_GENERATED_AGENT_MAX_INPUT_BLOCKS` | 100,000,000,000 | Cumulative input blocks in a whole eager plan |
| `AIPERF_GENERATED_AGENT_MAX_SEGMENTS` | 2,000,000,000 | Cumulative planned segments in a whole eager plan |
| `AIPERF_GENERATED_AGENT_MAX_ARRIVAL_PROPOSALS` | 1,000,000,000 | Arrival proposals in one schedule |

The per-distribution caps derive from these bounds. Each distribution's
declared range is checked against the cap that would refuse its sample anyway,
so an unhonourable value is refused before anything is allocated for it. The
generated [environment variable reference](../environment-variables.md)
documents each variable.

An eager plan holds an estimated 38 bytes per stored token; measured, it is
closer to 46. `diurnal-8h.toml` stores about 2.35 Gi tokens, and planning it with
`graph validate` peaked at about 107 GiB resident. It is within the default
`AIPERF_GENERATED_AGENT_MAX_STORED_TOKENS`, so it plans on a host that can hold
it. On a smaller host, lower the bound to get a refusal instead of an
out-of-memory kill.

A lowered bound refuses a profile that exceeds it, naming the field:

```bash
AIPERF_GENERATED_AGENT_MAX_NODES=5 aiperf graph explain agent-smoke.toml --graph-format generated_agent
```

```text
aiperf graph explain: generated-agent profile could not be loaded
reason: `turns` is 12, above the AIPerf cap of 5
```

An override that is set but is not a whole number is refused, naming the
variable, rather than silently falling back to the default:

```bash
AIPERF_GENERATED_AGENT_MAX_NODES=10k aiperf graph explain agent-smoke.toml --graph-format generated_agent
```

```text
aiperf graph explain: a generated-agent limit override could not be read
reason: AIPERF_GENERATED_AGENT_MAX_NODES rejected: is not a whole number: "10k"
```

The override is the operator's own environment, not the profile, so the
headline says so; `--output-format json` reports code `environment-invalid`
and names the variable in `details`.

Both exit with status 1. `aiperf profile` refuses a malformed override the
same way, with exit status 1. An unset or empty variable uses the default:

```bash
AIPERF_GENERATED_AGENT_MAX_NODES= aiperf graph validate agent-smoke.toml --graph-format generated_agent
```

```text
OK: 0 errors, 0 warning(s).
```

## Distributed and Kubernetes runs

`source_paced` is part of the protocol-v2 `BenchmarkRun` contract, so it
crosses the boundary between the native parent and the engine process. It
also reaches worker groups and Kubernetes workers.

With `--worker-groups N`, each worker group plans and paces only its own share
of the seeded plan:

- streams partition by stream slot, so a slot's chain of trees stays on one
  group;
- arrivals partition by tree index, with arrival offsets kept global.

The controller writes the plan summary and plan context once, and judges
`--plan-fidelity-gate` once on the merged tally.

```bash
aiperf profile \
  --model mock-model --url http://127.0.0.1:8000 \
  --endpoint-type chat --streaming \
  --input-file agent-smoke.toml \
  --custom-dataset-type generated_agent \
  --worker-groups 2 \
  --tokenizer Qwen/Qwen3-0.6B \
  --ui none \
  --artifact-dir artifacts/agent-worker-groups
```

```text
... (65 lines omitted)
11:13:17.778 INFO     Processed 28 valid requests and 0 errors (28 total). (coordinator.rs)
... (24 lines omitted)
11:13:18.833 INFO     Processed 46 valid requests and 0 errors (46 total). (coordinator.rs)
... (145 lines omitted)
Benchmark Duration: 5.19 sec
... (6 lines omitted)
```

The two groups sent 28 and 46 of the 74 planned requests. The merged report's
`sessions_started` is 15, as in the single-group run, and the run exits 0.
Across worker groups:

- the merged report carries `Theoretical Prefix Cache Hit`, folded from the
  block totals each group ships at teardown, so it is block-weighted across the
  groups rather than an average of their percentages; the totals equal the
  single-group run's for the same trace set;
- a clean shutdown logs no `Transport error: ... Connection refused` lines: a
  group holds its messenger host until the controller's terminal broadcast
  lands, and the controller drains that broadcast before it reaps the groups.
  The hold is bounded rather than absolute: a connected controller that takes
  longer than 300 s to seal can still outlive it, and a controller that has
  already died is detected through the phaser's silence recovery (about 63 s)
  rather than at once.

Across more than one worker group, a phase `sessions` or `requests` bound has no
per-group owner, and is refused, as is `runtime.dispatch: centralized`. The
same command with `--worker-groups 2 --request-count 20`:

```text
aiperf: error: materialize sweep coordinate 0 (base)
  caused by: validate canonical benchmark configuration
  caused by: generated_agent across 2 worker groups refuses a sessions or requests bound on phase "profiling": the profile's load section sets the tree count, and worker groups partition the plan themselves (a streams profile by stream slot, an arrivals profile by planned arrival), which a phase bound sliced by tree residue would not match
```

The exit status is 1. Use `--benchmark-duration`, or the profile's own plan,
to bound a multi-group run.

> **Not exercised on this page.** No Kubernetes run was made for this
> tutorial. A single-worker-group Kubernetes run uses the same path as a local
> run with no source-specific change, and the multi-group refusals above apply
> to Kubernetes runs with more than one worker group.

## Known limitations

- **Request counts.** A duration-only profile is planned lazily and refuses
  `--request-count` at phase preparation; `aiperf config validate` cannot catch
  it. On a profile with a fixed tree count, `--request-count` caps admission,
  but large counts were observed to stall against `claude-code.toml` (see
  [Stop conditions](#stop-conditions)). Use `--benchmark-duration` to bound
  shipped profiles.
- **Multiple worker groups** refuse a phase `sessions` or `requests` bound and
  `runtime.dispatch: centralized`. A single-worker-group Kubernetes run is
  supported. A request-count bound applies to single-group runs only.
- **`--request-rate`** is refused. Use `--concurrency` for a streams profile or
  `--agent-arrival-rate-scale` for an arrival schedule. Each override is
  refused for the other load model.
- **Text endpoints drift.** On ordinary endpoints the server re-tokenizes, so
  its prompt token counts and KV-block alignment differ from the plan. Use
  `nvext_token_data` when prefix-cache fidelity matters.
- **Chat templates that enforce role alternation** refuse the planned leading
  run of `user` messages.
- **Per-tree caps.** A tree that exceeds `limits.max_nodes`,
  `limits.max_sessions` or `limits.max_total_input_tokens` is cut short and
  reported, not refused. A profile above an AIPerf cap is refused, naming the
  cap.
- **Config v2** cannot carry the generated-agent dataset options. Set them
  with CLI flags on top of `--config`, including `--agent-salt` for the
  adapter's `salt` and `--agent-execution-nonce` for its `execution_nonce`.
- **Large plans live in memory.** Planning `diurnal-8h.toml` eagerly peaked at
  about 107 GiB resident under `graph validate`.
- **Not modelled.** Specialized child roles, child-to-child messages, voting,
  work stealing, spawning driven by model output, cancelling non-blocking
  children, executing tools, and generating meaningful text are all out of
  scope.

## Reference

- [Environment variables](../environment-variables.md): the
  `AIPERF_GENERATED_AGENT_*` limits.
- [Agentic Eval Trace Replay](agentic-trace-replay.md) and
  [Weka traces](weka-trace.md): replaying recorded agent traffic instead.
