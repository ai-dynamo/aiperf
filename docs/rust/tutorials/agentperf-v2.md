<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-FileCopyrightText: Copyright (c) 2026 Artificial Analysis. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AgentPerf v2

AgentPerf v2 measures an inference server under coding-agent load by replaying recorded coding-agent sessions from many
users at once. Every request is sent with its recorded history, its recorded tools and its recorded pause, and each reply
is the server's own.

## Quick start

You need an OpenAI-compatible server and access to the dataset on Hugging Face, which is granted on request at
https://huggingface.co/datasets/ArtificialAnalysis/agentperf-v2. Set `HF_TOKEN` to a token of the account that has access.

```bash
aiperf profile \
    --scenario agentperf-v2 \
    --public-dataset agentperf_v2 \
    --hf-subset glm-5.3-flash/public \
    --url localhost:8000 \
    --model <served model name> \
    --endpoint-type chat \
    --tokenizer builtin \
    --use-server-token-count \
    --request-timeout-seconds 3600 \
    --concurrency 128
```

`--hf-subset` picks the recordings: `<model>/public`, where model is `deepseek-v4.1-flash`, `glm-5.3-flash` or `kimi-k3`.
`--concurrency` is the number of users. `--benchmark-duration` is a time limit, not the length of the run, and defaults
to 12 hours.

A run can use several worker groups (`--worker-groups N`, a Kubernetes job or a SLURM allocation) on either engine:
the controller places users, decides the slices and stops the run, and the worker groups send the requests.
Every worker group reads the dataset itself, so on Kubernetes or SLURM the hub cache or file must be reachable from
every worker. Dataset cache archives (`aiperf cache create` and `--dataset-cache-archive`) are refused.

`--endpoint-type messages`, for a server with the Anthropic Messages API, sends `max_tokens: 1` on priming requests and
`max_tokens: 1024` on every other request. The API requires a cap; AIPerf uses 1024 when a turn sets none, as the
recordings do. Messages runs on `--replay-engine graph` only: the default `trajectory` engine refuses `messages` before
the run starts, because it compiles recorded histories for `chat` only. `completions` is refused: the scenario needs the
cache bust, which `completions` does not support.

Use the recordings of the model your server is serving. Your server must report cached tokens in its usage figures for the
cache results to appear: for example, `--enable-cache-report` on SGLang.

## What a run does

The dataset's sessions sit end to end on one timeline, which is the loop. `N` users are spaced evenly along it, and each
replays the stretch up to the next user. Together they replay every request once.

| Stage | What happens | Measured |
| --- | --- | --- |
| Priming | Each user sends its history as one request capped at one output token, over 5 minutes. The cap is written to the endpoint's own generation field: `max_completion_tokens` on `chat`, or `max_tokens` with `--use-legacy-max-tokens`. See [Endpoints](#endpoints) for which endpoints run. Subagents running at that moment are primed too. | No |
| Burn-in | Each user replays the 15 minutes of the loop before its slice, so the server's cache fills as it would on a running system. | No |
| Slice | Each user replays its slice. | Yes |
| Overrun | A user that finishes early keeps replaying, so load stays at `N` until the last slice is done. | No |

The run stops when every user has finished its slice.

`--burst-phase-starts` sends every priming request at once instead of over 5 minutes.

Short loops serve low concurrency. A run uses the longest of the first 16, 32 and 64 hours of the loop, or the whole loop,
that gives each user at most 75 minutes, and the 16-hour set if none does. Each set matches the whole dataset closely.

## Endpoints

Use `--endpoint-type chat`, the endpoint the quick start uses. Unless stated otherwise, the behaviors below describe single-process HTTP runs. Multi-worker `trajectory` admits only HTTP `chat`: controller-owned routing rejects every other endpoint and transport before launching workers. What the other endpoints do:

- `completions` does not run AgentPerf v2, by design. The scenario requires the `first_turn_prefix` cache bust, and `completions` declares no cache-bust capability, so the run is refused before it starts (rule `endpoint.cache_bust.v1`).
- `messages` runs on `graph` and, for a compiled request, on the primer binding. Planning explicitly sets each primer's `max_tokens` to 1, graph formatting retains that value in its `Turn`, and Messages reserves and fills its normal `max_tokens` output slot. The API requires a cap but does not define a default; Messages declares AIPerf's 1024 as its default output limit, so an uncapped profiling request sends 1024 and a compiled primer replaces it with 1. `trajectory` refuses the published `dag_jsonl` recordings earlier, during preparation, because recorded source programs require independently compiled Chat messages.
- `responses` supports the cache bust and writes a cap to `max_output_tokens` only when a turn has one, so its single-process HTTP primer follows the `chat` path. Its `trajectory` path meets the same recorded-source-program refusal as Messages. WebSocket does not share the binding path: `trajectory` refuses every numeric output binding over WebSocket, including the one-token primer, and graph execution refuses WebSocket outright.

## Engines

`--replay-engine` picks the engine that runs the loop:

- `trajectory`, the default, runs it the way the Artificial Analysis AgentPerf v2 reference implementation does. Priming is a warmup phase
  of its own, before the measured phase starts.
- `graph` is opt-in. It runs the same loop, slices and stopping rule on the graph engine, with these differences:
  - Priming runs as a synthetic WARMUP phase ahead of PROFILING. It is excluded from results and has no duration, so it
    does not consume `--benchmark-duration`; a drain barrier waits for every primer to settle before any lane starts replaying.
  - A priming request sends its session's history up to the user's starting point. The first replayed request after it
    is a separate request that does not include its one-token reply.
  - `--burst-phase-starts` also starts every user's replay together, rather than keeping each session's recorded offset
    from the earliest one.
  - Both engines replay the recorded-response modes the published dataset uses (`deltas_with_responses` and
    `message_array_with_responses`): every request carries the recorded replies and the server's own reply is measured
    and discarded. `graph` also runs the live-reply modes, `deltas_without_responses` (the `dag_jsonl` default) and
    `message_array_without_responses`, which thread the server's live replies into the history; `trajectory` refuses
    them.

Both engines run across worker groups. On `trajectory` the controller sends each request to a worker group. On `graph`
it sends each user's next session to a worker group, which replays the whole session and tells the controller when the
user has finished its slice. The slices, priming and stopping rule are the same as in one process. When the last user
finishes, a session that another user started in the meantime can still send a few requests; they are not measured.
Both engines refuse dataset cache archives.

## Reading the results

- Latency and token figures count slice requests only.
- Rates, such as output tokens per second, divide by the average length of one slice, because slices overlap without lining
  up exactly.
- `profile_export.jsonl` has a row for every request except those the server refused for exceeding its context length,
  which are only in the raw export (`--export-level raw`). Requests with `outside_slice: true` were sent for load and are
  not in the results. Slice requests carry `slice_lane`.

If the run reaches its time limit first, the log says how many slices were unfinished. Those results do not cover the whole
loop, so do not compare them with a finished run.

## Dataset format

The dataset is `dag_jsonl` with one addition: turns have a `timestamp`, in milliseconds, on the loop's timeline. This is
how far along the loop the turn sits, assuming a fixed server speed, so that users can be spaced evenly by time.

To run your own file, use `--input-file <file> --custom-dataset-type dag_jsonl` in place of `--public-dataset` and
`--hf-subset`. The run still ends after one pass of the loop; `--benchmark-duration` is only a time limit, and defaults to
12 hours. Your file must follow these rules:

- Each session tree needs at least one turn with a `timestamp`. A turn without one is sent for load but not measured, and
  the log says so.
- On the `trajectory` engine, each conversation must set `context_mode` to a recorded-response mode:
  `deltas_with_responses` (each turn adds its messages, recorded replies included, to the history) or
  `message_array_with_responses` (each turn is its whole request). The `graph` engine accepts all four modes:
  those recorded-response modes plus `deltas_without_responses` (the `dag_jsonl` default) and
  `message_array_without_responses`, which thread live replies into later requests (see [Engines](#engines)).
  A FORK child cannot use either message-array mode.

`--system-prompt` is added to the front of each session's system message, or sent as one if the session has none.
