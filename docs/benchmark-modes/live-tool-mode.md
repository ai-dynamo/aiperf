<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent Sessions with Live Tool Execution

AIPerf can replay recorded coding-agent sessions in the AgentPerf trajectory format (`--custom-dataset-type agentperf`) or as a conversation DAG (`--custom-dataset-type dag_jsonl`, see [DAG datasets](#dag-datasets-agents-and-their-subagents)). By default, before each request it waits the time the agent recorded for running its tools. In live-tool mode it instead runs those recorded tool calls in a sandbox, one sandbox per session, so a benchmark has real model inference and real tool execution together: the tools' CPU and I/O land on the host while the model works on other sessions.

The model's output never reaches the tools and the tools' output never reaches the model. The next request is always the recorded one, so the requests are identical in both modes and only the wait between them changes.

## The dataset

Each JSONL row is one complete chat request of a recorded session:

```json
{"conversation_id": "session-001", "conversation_idx": 3,
 "messages": [{"role": "system", "content": "... Working directory: /home/user/ant-design ..."},
              "...", {"role": "assistant", "tool_calls": ["..."]}, {"role": "tool", "content": "..."}],
 "tools": ["..."], "tool_call_delay_ms": 1185}
```

Rows with the same `conversation_id` form a session and are sent in `conversation_idx` order, each as recorded (MESSAGE_ARRAY_WITH_RESPONSES). The loader is never auto-detected, because the rows are also valid Mooncake rows; select it by name.

A row's `tool_call_delay_ms` is the time the agent spent running the tool calls whose results that row carries, so AIPerf waits it before sending the row. In the AgentPerf v2 dataset every session's first row has delay 0 (it carries no tool results) and its last row never does.

Each row asks for as many tokens as the recorded response to it had (`max_tokens`, or `max_completion_tokens` on the chat endpoint): the response is the assistant message the next row carries right after this row's messages, counted at four characters a token over its content, reasoning and tool-call arguments. A session's last row has no recorded response and asks for no limit; `--extra-inputs max_tokens:<n>` gives it one. Against a mock server that honours the limit (`ignore_eos`), the model time of a turn then follows the recorded output length.

## Which tool calls run, and when

Row *k* ends with the results of the tool calls the assistant made just before it: the `tool_calls` of the last assistant message, followed by its `tool` messages. In live-tool mode those calls replace row *k*'s delay:

```mermaid
sequenceDiagram
    participant T as Timing Manager
    participant W as Worker (owns the session)
    participant S as Sandbox (one per session)
    participant M as Model server
    T->>W: credit for turn k-1
    W->>M: request k-1 (as recorded)
    M-->>W: response
    W->>S: run the calls whose results row k carries
    S-->>W: exit codes, durations
    W-->>T: credit return
    T->>W: credit for turn k (no delay)
    W->>M: request k, its record carries the tool phase
```

- The worker that owns the session runs the calls after turn *k-1*'s response and before returning its credit. The loader clears the delays in this mode, so turn *k* is issued as soon as the credit returns.
- Calls of one turn run concurrently, as the agent ran them.
- opencode's `bash`, `read`, `grep`, `glob`, `edit` and `write` run in the sandbox. Tools the agent harness runs itself (`todowrite`, `task`, ...) are reported as `skipped`. A call missing a required argument is reported as `invalid`, since the harness refuses it before running anything.
- The sandbox is created when the session's first credit arrives, while the model works on the first request, and destroyed when the session ends.

## Running it

Live-tool mode needs:

- the `dynamo-sandbox` package in AIPerf's environment. It registers the `dynamo_sandbox` tool executor with AIPerf (see [The tool executor](#the-tool-executor-what-happens-between-turns)); without it the run stops at startup and says to install it;
- a root filesystem for each repository the sessions work in, with the repository checked out at the commit the session expects, at `/home/user/<repo>`;
- for the `runc` and `gvisor` drivers, AIPerf itself running under `rootlesskit`.

AIPerf's workers are its child processes, so they inherit the namespace. `--live-tools-image` is a template: `{repo}` is the repository named by the session's working directory.

```bash
rootlesskit --net=host --copy-up=/etc aiperf profile \
    --model my-model --url http://127.0.0.1:8000 --endpoint-type chat --streaming \
    --input-file sessions.jsonl --custom-dataset-type agentperf \
    --concurrency 16 --num-sessions 16 \
    --live-tools-driver runc \
    --live-tools-image 'dir:/local/stage/rootfs/{repo}' \
    --live-tools-driver-options '{"state_dir": "/local/stage/state"}'
```

The same run without the `--live-tools-*` flags (and without `rootlesskit`) waits the recorded delays instead. In a config file the options sit on the file dataset:

```yaml
datasets:
  - name: default
    type: file
    path: sessions.jsonl
    format: agentperf
    live_tools:
      driver: runc
      image: dir:/local/stage/rootfs/{repo}
      driver_options: {state_dir: /local/stage/state}
      suspend: none
      timeout: 120
```

| Option | Flag | Meaning |
|---|---|---|
| `executor` | `--live-tools-executor` | The `tool_executor` plugin that owns the gaps between turns: `dynamo_sandbox` (default) or `recorded_delay`, or one another package registers. Any `--live-tools-*` flag turns the mode on. |
| `driver` | `--live-tools-driver` | dynamo.sandbox driver: `runc`, `gvisor`, `docker`, `noop`, or `module:Class`. `dynamo_sandbox` needs it and `image`. |
| `driver_options` | `--live-tools-driver-options` | Driver options as JSON. Each worker gets its own subdirectory of `state_dir`, because a starting driver removes sandboxes in its state directory that it does not hold. |
| `image` | `--live-tools-image` | Image template; `{repo}`, `{repo_lower}` and `{id}` (the conversation ID) are filled in. `dir:` root filesystems need no image daemon and are shared by all workers. |
| `suspend` | `--live-tools-suspend` | `pause` or `release` the sandbox after each tool phase, while the model works; `none` by default. |
| `timeout` | `--live-tools-timeout` | Timeout of one call in seconds (default 120). A bash call's own recorded timeout wins, up to 600 s. |
| `network` | `--live-tools-network` | `all` (default) or `none`: the sessions' sandboxes get no network. |
| `repos` | `--live-tools-repos` | JSON file mapping a conversation ID to the `{repo}` of its image, for sessions whose working directory names no `/home/user/<repo>` (the AgentPerf v2 SWE-bench sessions work in `/testbed`). |

## What the records show

In live-tool mode, each request after a session's first carries a `live_tools` block in `profile_export.jsonl`. The block describes the tool phase that ran in place of the request's recorded delay:

```json
"live_tools": {
  "recorded_delay_ms": 1185.0,
  "tool_time_ns": 12260000,
  "start_wait_ns": 0,
  "suspend_wait_ns": 0,
  "calls": [
    {"tool": "bash", "status": "exited", "exit_code": 0, "duration_ns": 412000000,
     "queue_ns": 1000, "resume_ns": 381000000, "run_ns": 30000000, "guest_run_ns": 28000000},
    {"tool": "read", "status": "exited", "exit_code": 0, "duration_ns": 9810000}
  ]
}
```

`tool_time_ns` is the whole phase. Two parts of it are broken out:

- `start_wait_ns`: waiting for the sandbox to be created. Only a session's first phase does this.
- `suspend_wait_ns`: waiting for the previous suspend to finish.

A call's `duration_ns` is its whole time. For a command, dynamo.sandbox also reports its parts: `queue_ns` waiting behind the sandbox's other lifecycle operations, `resume_ns` resuming the sandbox when the phase found it paused or released, and `run_ns` running it, with `guest_run_ns` the run time measured inside the sandbox when the runtime gives it. File calls carry only `duration_ns`.

Request metrics (TTFT, latency, throughput) are measured exactly as in the default mode. Without the flags, records carry no `live_tools` block and nothing else changes.

## DAG datasets: agents and their subagents

`dag_jsonl` datasets run in live-tool mode too (`--custom-dataset-type dag_jsonl`). In a `deltas_with_responses` conversation, each turn's delta opens with the recorded assistant message and the results of its tool calls. The calls a turn carries therefore run in place of its `delay`. In this mode the loader moves each `delay` onto the record, and a turn without `max_tokens` asks for its recorded response length.

- **One sandbox per session tree.** An agent and the subagents it spawns work in one filesystem, so they share the sandbox of the tree's root (`root_correlation_id`).
- **Where subagents run.** Sticky routing starts a subagent on its agent's worker while the agent runs. A subagent that lands on a worker without its agent's sandbox waits its recorded delays, and its records say so.
- **Sandbox lifetime.** The sandbox lasts until the tree's last session on that worker ends. It is suspended only when no turn is running in it.
- **Images.** `--live-tools-repos` maps each conversation to the `{repo}` of its image.
- **Sandbox shape.** `--live-tools-cpus` and `--live-tools-memory-gib` give the sandboxes the shape the recorded environment had.
- **Output layouts.** The tools print in the layout of the agent harness version whose output the recording holds: opencode 0.x or 1.x read, grep and glob.

Every call record carries the recorded `call_id` and the bytes the call printed (`out_bytes`), so a run can be compared call by call with the recording.

## The tool executor: what happens between turns

The gap between two turns belongs to a `tool_executor` plugin (`aiperf.workers.tool_executor.ToolExecutorProtocol`). AIPerf builds one per worker as `cls(run, worker_id)`. For each session, the worker calls it in this order:

- `begin` on the session's first credit;
- `run_before(x_correlation_id, turn, turn_index)` after each response, for the gap before the next turn (`turn.recorded_delay_ms` is the recorded pause);
- `take` for the record of that gap, which goes on the session's next request;
- `end` when the session is over.

| Executor | From | What fills the gap |
|---|---|---|
| `dynamo_sandbox` | the `dynamo-sandbox` package | The session's recorded tool calls, run in a sandbox. It is `LiveToolRunner` (`aiperf.workers.live_tools`) over dynamo.sandbox. |
| `recorded_delay` | built in | A wait of the recorded delay in the worker: the timing strategy's pause, moved to this hook. |

Without live tools there is no executor, and the timing strategy waits the recorded delays as before.

The hook runs in the worker, not in the timing strategy, because tool work scales with sessions. Workers are many processes, and sticky routing keeps each session, and its sandbox, on one of them. The timing manager is a single process, already busy at high concurrency.

Another sandbox or tool runner plugs in the same way:

1. Implement the protocol. Building on `LiveToolRunner` with your own `SandboxBackend` keeps its per-tree sessions, records and fallbacks.
2. Register the class under `tool_executor` in your package's `plugins.yaml`.
3. Expose that `plugins.yaml` through the `aiperf.plugins` entry point (see [Plugin system](../plugins/plugin-system.md)).
4. Select it with `--live-tools-executor`.

## Where the sandboxes live

With `dynamo_sandbox`, each worker runs its own dynamo.sandbox service in process. Sticky routing keeps every turn of a session on one worker, so the session's sandbox sits next to its state. This needs no other process and no Dynamo runtime, and it scales with `--workers-max`.

The cost is that the sandbox work shares the worker's event loop with the requests the worker streams. Keep enough workers that tool phases do not crowd one loop.

## Limits

- **Sessions without a repository.** A session whose working directory names no repository (for example `/testbed`) and that `--live-tools-repos` does not map cannot get an image from a `{repo}` template. It waits its recorded delays instead, and its records say so in `live_tools.error`. The same fallback applies when a sandbox cannot be created or is lost.
- **Sessions cut at a phase boundary.** They keep their sandbox until the worker stops.
- **What the time stands for.** Tool time is the sandbox's real time on this host. The recorded delays in the AgentPerf v2 dataset do not depend on the tool (about 1 s for a file read and for a test run alike), so the two are not expected to match.
