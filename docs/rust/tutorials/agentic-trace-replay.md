<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agentic Eval Trace Replay

AIPerf replays recorded agent trajectories as perf load: the recorded requests
are sent as they were captured, and responses are not fed back into a live
agent. Two sources are supported:

- **Harbor ATIF v1.7/v1.8 trajectories**:
  `aiperf profile --graph-format agent_recording --graph-recording-source
  harbor_atif --input-file <trajectory.json or trial/job dir>`. Directory
  inputs co-select sibling `trajectory.*.json` documents (summarization
  subagent exports and continuation segments), and `replace`
  context-compaction boundaries are honored: a post-boundary call replays
  only the boundary step's observation content and the later turns.
  Fidelity boundary: recorded tool calls whose results were never recorded
  replay with dangling `tool_calls` (`tool_results_complete=false`), which
  strict OpenAI-compatible validators may reject; the importer never invents
  the missing replies. Where a producer's boundary step records no observation
  content (Terminus2 records only subagent references there), the honored
  replay is later-turns-only, smaller than the model's true post-reset input,
  because the summary exchange was never recorded in the trajectory.
- **Native `aiperf eval run` trials**: `aiperf eval run` records every native
  trial as an `aiperf.trajectory/1` directory (the trial's `trajectory.jsonl`
  plus its digest-verified `blobs/` store), and `aiperf profile` replays it with
  `source_format: aiperf_trajectory`, with no translator and no export step. See
  [the native route](#native-trajectory-replay) below.

## Native trajectory replay

`aiperf eval run` (see [Eval CLI](../reference/eval-cli.md) for the config and
the run layout) writes each trial's full trajectory under the run directory
at `trials/<endpoint-profile>/<task>/rep-<n>/trial-<m>/`. The replay route
is exercised for instruction-task trials (the echo preset); Harbor-task
(`aiperf-shell-v1`) trial replay is not covered here. Replay one
trial directory — or a whole tree of trial directories — as perf load:
responses are not fed back into a live agent; the recorded requests replay
as-is.

```bash
aiperf eval run eval.yaml -o runs/echo
aiperf profile --graph-format agent_recording \
  --graph-recording-source aiperf_trajectory \
  --input-file runs/echo/trials/echo/instruction/rep-0/trial-0 \
  --model my-model --url http://localhost:8000/v1 --endpoint-type chat \
  --streaming --tokenizer org/tokenizer
```

or the same route as Config v2:

```yaml
schemaVersion: "2.0"
benchmark:
  model: my-model
  endpoint: { url: http://localhost:8000/v1, type: chat, streaming: true }
  tokenizer: { name: org/tokenizer }
  dataset:
    type: file
    path: runs/echo/trials/echo/instruction/rep-0/trial-0
    format: agent_recording
    sampling: sequential
    graph: { sourceFormat: aiperf_trajectory }
  profiling: { type: concurrency, sessions: 1, concurrency: 1 }
runtime: { workers: 1, ui: none }
```

The source format is explicit: `auto` never sniffs a trial directory, so
always set `--graph-recording-source aiperf_trajectory` / `sourceFormat:
aiperf_trajectory`. The tokenizer matters here: an exact-wire replay counts
output tokens client-side, so the named tokenizer must load for the replayed
model.

What comes from the recording: every request's messages are the exact
recorded request wires spliced verbatim, the recorded tools array and sampling
temperature ride along, each call's recorded output-token cap is its token
cap, and the inter-call gaps are the trajectory's logged plan-to-settlement
durations. What comes from the *replay* endpoint profile: `model`, `stream`,
`stream_options`, the envelope's key order, the token-cap spelling
(`max_completion_tokens`, or `max_tokens` with `--use-legacy-max-tokens`), and any
extra body fields — an eval-time `extra` such as `chat_template_kwargs` or
`reasoning_effort` replays only if you re-author it on the replay endpoint.

A rate phase (e.g. `poisson`) paces session arrivals exactly as it paces any
recorded trace input. `profiling.sessions` (with `sampling: sequential`)
walks the imported sessions in session-id order. The shared lowering sorts by
`(session_id, source_path)`, and native session ids are random UUIDs, so the
order follows neither the directory layout nor root-before-child. To replay
every recorded session once, including a delegated trial's children, set
`sessions` to at least the imported session count. Extra instances cycle the
population. A tree selection collects trial directories at most 8 levels
below the selected path; deeper trials are skipped without a diagnostic.
A delegated (child) session replays as an independent sibling
program — the recorded parent/child call timing and nesting are not
reproduced. The endpoint must be `type: chat` (the recorded wires are OpenAI
chat messages), and replay refuses a trajectory whole — before any benchmark
traffic — when its payloads were elided by redaction or never stored (a
Summary/Off-mode record is not replayable).

Trial directories are **Sensitive**: the log and its blob store carry raw
prompts, model outputs and tool I/O. Do not copy trial directories off the
owning host other than through the authenticated distributed artifact plane.

For a single task's verifier result, see
[Agentic Evaluations](../accuracy/agentic-evals.md); for standalone replay of
other trace formats, see
[`aiperf profile` trace inputs](../../benchmark-modes/trace-replay.md).
