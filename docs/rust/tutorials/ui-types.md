---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: User Interface
---

# User Interface

AIPerf has three progress-display modes: `simple`, `none`, and `dashboard`.
Both `--ui-type` and `--ui` select the mode. The default is `dashboard` on an interactive terminal and `none` when stdout is not a TTY.

## Simple

`simple` uses lightweight TQDM progress bars:

```bash
aiperf profile \
  --model Qwen/Qwen3-0.6B \
  --url localhost:8000 \
  --endpoint-type chat \
  --concurrency 10 \
  --request-count 100 \
  --streaming \
  --ui-type simple
```

Use `simple` for interactive progress, including verbose runs.

## None (default when stdout is not a TTY)

`none` disables progress UI while retaining normal application logs. It is
useful for scripts and CI:

```bash
aiperf profile \
  --model Qwen/Qwen3-0.6B \
  --url localhost:8000 \
  --endpoint-type chat \
  --concurrency 10 \
  --request-count 100 \
  --streaming \
  --ui-type none
```

## Dashboard (default on an interactive terminal)

`dashboard` takes over the terminal with an interactive, full-screen view of
the run. It needs an interactive terminal: when stdout is not a TTY (pipes,
CI) it warns once and falls back to `simple`.

```bash
aiperf profile \
  --model Qwen/Qwen3-0.6B \
  --url localhost:8000 \
  --endpoint-type chat \
  --concurrency 10 \
  --request-count 100 \
  --streaming \
  --ui dashboard
```

The dashboard has up to three pages; `tab` (or clicking the footer entry)
cycles through those that exist:

- **Run** — phase and records progress with rate and ETA, real-time metrics,
  worker status, GPU telemetry, and logs. Keys `2`–`6` (or a double click)
  maximize a panel and `1` or `esc` returns to the overview (`5` shows GPU
  telemetry, which a dashboard run collects live from the start), `l` toggles
  the logs, `c` copies them, and ctrl+s saves
  an SVG screenshot under `<artifact-dir>/screenshots/`.
- **Sweep** — for a parameter sweep, a multi-run (`--num-profile-runs`), or an
  adaptive search: progress across runs and cooldowns, the best configuration
  per headline metric, run history, a throughput-versus-latency chart with the
  Pareto frontier (`y` cycles the latency metric), and per-configuration
  results. One screen spans every run; when it closes, a results summary and
  the artifact path stay on the console. See [Parameter sweeps](sweeps.md).
- **Adaptive** — for an `adaptive_scale` phase, every measurement window as it
  completes: control value and verdict over time, the selected SLA against its
  threshold (`s` cycles the SLA), per-value summaries, and the window table.
  See [Adaptive scale](../../tutorials/adaptive-scale.md).

ctrl+c cancels gracefully (partial results are kept); a second ctrl+c skips
the drain. In a sweep, multi-run, or adaptive search, ctrl+c during a
cooldown also stops it and keeps its summary (marked as cancelled); an
adaptive search can be resumed later, re-measuring the interrupted point. Use post-run plot commands or the
Kubernetes dashboard for dashboards over finished results.
