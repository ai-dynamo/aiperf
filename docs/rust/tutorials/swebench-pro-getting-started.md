---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: SWE-bench Pro Getting Started
---

# Get started with SWE-bench Pro

Run one SWE-bench Pro task through OpenRouter, Anthropic, or OpenAI, then read
its grade.
You do not need Harbor, Python, a local dataset checkout, or a YAML file.

## 1. Have these ready

- The native `aiperf` binary on your `PATH`, on Linux or macOS (see the
  [native README](https://github.com/ai-dynamo/aiperf/blob/main/rust/README.md)).
- A running Docker daemon, with room for task images. Up-front image
  preparation (`--eager-images` or `--prepare-only`) keeps 20 GiB free on the
  daemon by default (`--min-free-bytes`); the default per-trial builds and
  pulls use the daemon directly, with no up-front free-space check.
- Network access to download tasks and images and reach your model provider.
- Your chosen provider's API key exported as `OPENROUTER_API_KEY`,
  `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` in the same shell.
  Pass only the variable name below—never put the key itself in the command.

## 2. Run one task

Choose one provider:

### OpenRouter

```bash
aiperf eval run \
  -d cais/swebenchpro -l 1 \
  -m 'deepseek/deepseek-v4.1-flash' \
  --url 'https://openrouter.ai/api/v1' \
  --api-key-env OPENROUTER_API_KEY \
  --job-name pro-flash-first
```

### Anthropic (Claude)

```bash
aiperf eval run -d cais/swebenchpro -l 1 \
  -m 'claude-opus-5-5' \
  --endpoint-type messages --url 'https://api.anthropic.com' \
  --api-key-env ANTHROPIC_API_KEY --job-name pro-claude-first
```

### OpenAI (ChatGPT models)

Set `OPENAI_MODEL` to a tool-capable API model available to your account.
This uses OpenAI API billing, not a ChatGPT subscription.

```bash
aiperf eval run -d cais/swebenchpro -l 1 \
  -m "$OPENAI_MODEL" \
  --url 'https://api.openai.com/v1' \
  --api-key-env OPENAI_API_KEY --job-name pro-openai-first
```

`-l 1` selects the first task, not the whole dataset.
The progress display appears immediately and shows the task-package downloads as
a live count; downloads are cached, so later runs skip straight to running.
AIPerf checks the model endpoint and runs its built-in shell agent, and each
task's Docker image builds as that task's trial starts rather than in a
separate up-front phase. The task's own tests grade the work using its authored
environment; no separate image-preparation command is needed.
The first run can take longer while packages download and images build.
Pass `--eager-images` to prepare all images up front instead—for example, when
pre-warming a shared machine.

## 3. Read the results

Open `jobs/<job-name>/report.md` for the run summary—for example,
`jobs/pro-flash-first/report.md` for the OpenRouter command.
The same folder contains:

- `results.jsonl`: each task's outcome and scalar reward, when available.
- `dataset-metrics.json`: the dataset's aggregate score. This Pro release uses
  **Mean** by default; look under `profiles.default` for the `mean` entry's values.
- `trials/`: detailed agent traces, grading records, and test output.

For this one-task run, the mean describes only that selected task—not the full
benchmark. These are results under AIPerf's agent, not a leaderboard score.

## 4. Resume if interrupted

After the original process has stopped, run:

```bash
aiperf eval resume jobs/pro-flash-first
```

Use your chosen job directory and keep the same API-key variable exported.
Finished trials are kept; interrupted work may restart rather than continue
the model's conversation.
For a new run with different settings, choose a new `--job-name`.

More options: [Eval CLI reference](../reference/eval-cli.md).
