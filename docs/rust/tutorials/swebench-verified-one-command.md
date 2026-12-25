---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: SWE-bench Verified Getting Started
---

# Getting started with SWE-bench Verified in `aiperf eval run`

This tutorial runs [SWE-bench Verified](https://www.swebench.com/) against
your own model endpoint with one command. It starts with a single task, then
covers scaling to all 500, resuming, reading results, and comparing two
endpoints.

You need a model server, a Linux or macOS host with Docker, and the native `aiperf`
binary (see the [native README](https://github.com/ai-dynamo/aiperf/blob/main/rust/README.md);
`aiperf eval run --help` below confirms it's on your `PATH`). You don't need a YAML file, a dataset
checkout, or a Harbor installation: the command resolves Harbor Hub membership,
records immutable source identities, then fetches, builds, runs and grades selected tasks.

> **What the score means.** By default `aiperf` runs its own agent,
> `aiperf-shell-v1`, with its own prompt. A pass rate is **relative evidence**
> for comparing endpoints, models, quantizations or serving configurations
> under that agent. It is not a leaderboard number and is not comparable to
> scores from other agent scaffolds. Every synthesized configuration starts
> with this caveat.

## Contents

1. [How it works](#how-it-works)
2. [Prerequisites](#prerequisites)
3. [Step 1: Preview the configuration](#step-1-preview-the-configuration)
4. [Step 2: Run one task](#step-2-run-one-task)
5. [Step 3: Watch it run](#step-3-watch-it-run)
6. [Step 4: Read the results](#step-4-read-the-results)
7. [Step 5: Scale up](#step-5-scale-up)
8. [Resume, rerun and regrade](#resume-rerun-and-regrade)
9. [Verification modes](#verification-modes)
10. [Reference-solution eligibility](#reference-solution-eligibility-and-oracle-runs)
11. [Endpoint and agent options](#endpoint-and-agent-options)
12. [Compare two endpoints (A/B)](#compare-two-endpoints-ab)
13. [Cache, disk and Docker Hub limits](#cache-disk-and-docker-hub-limits)
14. [Sharing results safely](#sharing-results-safely)
15. [Troubleshooting](#troubleshooting)
16. [Flag reference](#flag-reference)

## How it works

```bash
aiperf eval run -d swebench-verified -m MODEL --url URL [options]
```

`-d swebench-verified` queries Harbor Hub and uses Harbor's default-version
ordering. Use `-d swebench-verified@1.0` for an explicit release. Membership and
source pins come from the service, not a catalog compiled into `aiperf`.

```bash
aiperf eval dataset list
aiperf eval dataset info swebench-verified@1.0
aiperf eval dataset download swebench-verified@1.0 -l 1
```

Download verifies selected task content and publishes an immutable V2 lock; it
does not prepare Docker images. `--offline` reuses a validated snapshot for the
exact selector and requires the selected sources and prepared images in cache.

After the flags are checked, the command works through these stages in order.
The dashboard lists the preparation stages as they run and shows the Eval run
stage as live trial progress.

| Stage | What happens | Network / Docker |
|---|---|---|
| **Resolve** | Admits flags/credentials, resolves Hub membership, selects and acquires task sources, then synthesizes a strict `aiperf.eval/1` document. Cached metadata/content may be published before job creation. | Hub and source transport unless offline |
| **Sources** | Reopens and verifies the selected sources against their acquired receipts. V2 Hub locks retain full metadata but acquire only selected tasks. Warm offline hits fetch nothing. | Git/package storage on permitted cache misses |
| **Preflight** | Sends one non-scored probe to your endpoint: a models listing (Chat Completions only), then one tool-calling request with a 60 s timeout (capped at 256 output tokens for Chat and Messages). No tool is executed and the probe never counts toward the score. Skipped for `--prepare-only`, resumes, oracle runs and `claude-code`/`codex`/`pi`. | model endpoint |
| **Images** | By default each task's image is built or pulled from its published `environment/` (unmodified) when that task's trial starts, as Harbor does, so a Docker, build or disk failure surfaces as a per-trial infrastructure failure inside the journaled job. `--eager-images` selects the up-front bulk phase (`--prepare-only` and external package runs always prepare eagerly): it checks the Docker daemon is Linux x86_64 (or Linux arm64, which runs the x86_64 images under recorded emulation), that it can see trial material, and that it has enough free space, then prepares every selected image with ledger-pinned receipts before any agent starts. | Docker, registries |
| **Eligibility** | Optional (`--eligibility`). Runs each task's reference solution to identify tasks that cannot pass. | Docker |
| **Eval run** | Runs every *(task × repetition)* trial: provision container → agent works → freeze the patch → run the task's tests → record the reward. The trials are journaled so the run can resume. | Docker, model endpoint |
| **Report** | Writes `report.json`/`report.md` and the per-endpoint metrics, and prints the summary. | none |

Probe, admission and offline-source refusals happen before the job directory
is created, so they leave no partial job behind. A failed probe does leave
Protected diagnostics under `<cache>/preflight-failures/`, and finished
sources stay in the cache. Rerun the same command once the cause is fixed.
Image-stage failures (Docker, architecture, trial material, disk) depend on
the image posture: under `--eager-images`, `--prepare-only` or `aiperf eval
images` every image is prepared before the job directory is created, so a
preparation refusal leaves no partial job and finished images stay reusable
in the cache; in the default lazy posture the job is created first and an
image build or pull failure surfaces as a per-trial infrastructure
failure in the journaled job. `aiperf eval resume <dir>` continues such a job
only if it was interrupted before closing; a job that closed incomplete is
not retried, so fix the cause and start a new job name (or allow more
infrastructure retries with `-r`). The oracle path is the exception either
way: it creates its job directory before the reference sweep, so a failed
sweep leaves a partial oracle job.

The agent runs inside the task container with a `bash` tool (each call is a
fresh `/bin/sh -lc` shell in `/testbed` with the task's `testbed` conda
environment activated), a `bash_poll` tool for
long-running commands, and `submit`. When it submits, or hits a limit, its
working tree is frozen with `git add -A` into `patch.diff`. The task's
`tests/test.sh` then grades that patch.

## Prerequisites

| Requirement | Why |
|---|---|
| **Linux or macOS host** | The pipeline uses Unix no-follow file admission. On a Mac, read [Run on macOS](../accuracy/agentic-evals.md#run-on-macos) first. Other hosts refuse with `Harbor datasets (-d) need Unix (Linux or macOS) no-follow admission`; `--print-config` still works on any host with a resolvable cache root. |
| **Docker daemon, Linux x86_64 or arm64** | Task images are x86_64. An arm64 daemon (Apple silicon Docker Desktop, OrbStack or colima, or a Linux arm64 host) runs them under its emulation, as Harbor does: `aiperf` builds them for `linux/amd64`, warns, and records `emulation: amd64_on_arm64` in the report's `environment:` caveat (and in the image ledger when up-front preparation writes one). Timing is not comparable with native x86_64 runs. Any other daemon refuses with `E-ARCH` under up-front preparation; in the default lazy posture an unsupported daemon fails the affected trials as infrastructure failures after the job exists. A remote daemon works only if trial staging paths are visible to it: set `AIPERF_EVAL_MATERIAL_ROOT` to an absolute path of an existing directory you own, with no group or other access, that exists at the same path on the daemon. A daemon that cannot see them refuses with `E-MATERIAL` before any image builds under up-front preparation (`--eager-images`); in the default lazy posture the failure surfaces after the job exists, as a per-trial Materialization error naming `AIPERF_EVAL_MATERIAL_ROOT`. |
| **Docker storage** | Plan for several GiB per task, counting shared layers repeatedly; built task images add a layer on top of their pulled base images. Up-front preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) keeps 20 GiB free on the daemon by default (`--min-free-bytes`); in the default lazy posture each trial builds or pulls on the daemon directly, with no up-front free-space check. The watermark is a safety floor, not a size estimate. |
| **Git** on `PATH`, plus network access | Needed to fetch task sources and pull base images. Each task's container also uses the network the task authors (public for SWE-bench). |
| **A model endpoint** | By default, an OpenAI-compatible **Chat Completions** endpoint that supports **streaming** and **tool calling**. Responses and Anthropic Messages endpoints are also supported (see [Endpoint options](#endpoint-and-agent-options)). |
| **Docker Hub capacity** (for larger runs) | Anonymous Docker Hub pulls are rate limited. Run `docker login` or use a mirror or pull-through cache before preparing many tasks. |

Check the binary and Docker:

```bash
aiperf eval run --help        # the shortcut flags are listed under "Options"
docker info --format '{{.OSType}}/{{.Architecture}}'   # expect linux/x86_64, or linux/aarch64 on Apple silicon
```

If your endpoint needs a key, export it in your shell. `aiperf` takes the
variable's **name** and reads the value itself. With the native agents, the
key never appears in argv, logs, configuration files or the job directory.
Installed CLI agents are the exception: their credential enters the task
container and the host `docker` client's argv (see
[Installed CLI agents](#installed-cli-agents-claude-code-codex-pi)).

```bash
export MODEL_API_KEY='…'      # your secret; set it however you normally manage secrets
```

`--api-key` and `--api-key=VALUE` are refused before parsing, so a value is
never echoed: `--api-key is not accepted: export the key and pass
--api-key-env VAR (the value never enters argv, logs or the run directory)`.
`--api-key-env NAME=VALUE` is refused too, because the option takes a name
only.

Throughout this guide, `org/model`, `http://model-host:8000/v1` and
`MODEL_API_KEY` are placeholders. Replace them with your model id, endpoint
base URL and key variable.

## Step 1: Preview the configuration

`--print-config` prints the document without contacting Docker or the model.
Hub resolution and selected source acquisition still use the network unless
`--offline` is supplied with a warm cache. An explicit `--dataset-lock FILE`
can be inspected without resolving mutable Hub membership:

```bash
aiperf eval run -d swebench-verified -m org/model \
  --url http://model-host:8000/v1 --api-key-env MODEL_API_KEY \
  -i 'django__django-15098' --print-config
```

For a keyless local server, drop `--api-key-env`. In the sample output below,
`<resolved-lock-sha256>` is a placeholder: yours shows the digest of the
selected, acquired lock. Hub inputs default
to private task identifiers; the following YAML is illustrative, not a pinned
release artifact.

```yaml
# Synthesized by aiperf eval run; immutable dataset lock.
# Native agent scores are relative evidence, not Harbor/leaderboard-comparable.
# Executable dataset lock SHA-256: <resolved-lock-sha256>
schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: dataset.lock.json
  repositories: {}
  fetch: true
  max_source_bytes: 536870912
  max_source_entries: 100000
  tasks:
  - django__django-15098
endpoint_profiles:
  default:
    type: chat
    urls:
    - http://model-host:8000/v1
    model: org/model
    streaming: true
    api_key_env: MODEL_API_KEY
    extra: null
agent:
  kind: native
  preset: aiperf-shell-v1
  limits:
    model_calls: null
    wall_time_seconds: null
    command_timeout_seconds: null
    context_tokens: null
  sampling:
    temperature: null
    max_output_tokens: null
sandbox:
  verify: authored
  verifier_egress: authored
run:
  repetitions: 1
  order: interleaved
  seed: 0
  retry:
    max_trials: 1
    model_call_max_attempts: 3
  concurrency:
    trials: 4
    verifiers: auto
    docker_ops: 8
capture:
  raw: true
```

Things to notice:

- **`null` sampling** means Chat Completions and Responses requests omit
  `temperature` and the output-token cap, so your **server's defaults
  apply**. Anthropic Messages requires `max_tokens`, so it sends 4096 unless
  you pass `--max-output-tokens`. For Chat Completions and Messages, set them
  with `--temperature` and `--max-output-tokens`. Responses refuses both
  flags; put its generation options in endpoint-profile `extra` fields in a
  YAML document instead.
- **`model_calls: null`** resolves to 1,000,000, the default turn ceiling of
  Harbor's Terminus-2 agent, so in practice the task's own wall time is the
  limit. **`wall_time_seconds: null`**
  uses the task's authored timeout.
- **The native agents and Claude Code send `-m` verbatim**, so provider
  prefixes such as `hosted_vllm/` are not stripped. Codex keeps only the last
  slash-separated segment, so `org/model` becomes `model`. Pi strips a
  recognized LiteLLM provider prefix through the first `/` (as Harbor's
  parser does); unrecognized prefixes and bare ids pass through unchanged.
- **This is the default lazy image posture.** The document binds no
  `sandbox.image_ledger`: each task's image is built or pulled as its trial
  starts. `--eager-images` (and `--prepare-only`) adds `sandbox.image_ledger`
  with the lock-bound ledger path, an absolute path under your cache root,
  and prepares every image up front.
- **`--api-key-env` is checked even here.** If the named variable is unset or
  empty, the command exits `1` before printing anything.

## Step 2: Run one task

Start with one task. This exercises the whole pipeline: sources, probe, image
build, agent, grading and report.

```bash
aiperf eval run -d swebench-verified -m org/model \
  --url http://model-host:8000/v1 --api-key-env MODEL_API_KEY \
  -i 'django__django-15098' --job-name first-task
```

The first run is the slowest because it fetches sources and builds the image.
Each task first pulls a base image of several GiB, so a cold run can be
slow; the dashboard shows image progress while it runs. Later jobs that
select the same task reuse both, through the eval cache and the daemon's
image cache (under `--eager-images`, through the recorded image ledger).

If you'd rather warm the cache first without involving the model, use
`--prepare-only`. It fetches sources and builds images, then stops. It sends
no probe and runs no trials:

```bash
aiperf eval run -d swebench-verified -l 10 --prepare-only
```

```json
{"schema_version":"aiperf.eval.prepared/1","job_dir":"…/jobs/2026-10-16__09-30-00","tasks":10,"model_executed":false,"eligibility":false}
```

Without `-m`, this goes through the model-free oracle path: the job directory
gets only `dataset.lock.json`, with no `eval.yaml`. With `-m`/`--url` added,
it also writes `eval.yaml`, and the output omits the `eligibility` key.

A prepare-only job is not a scored eval run and cannot be resumed into one. Give
the real run a **new** `--job-name`. The prepared images are found through
the shared cache, not through the job directory, so use the same cache root
for both runs.

## Step 3: Watch it run

On an interactive terminal, the run opens a full-screen **dashboard**. It
shows the preparation steps and image progress, every executing trial with
its stage, time in stage, wall-budget use, model calls and tokens, a repetition map
of the whole eval run, finished trials, outcome, reward and stop-reason
distributions, completions over time, and logs.

| Key | Action |
|---|---|
| `1` | Overview |
| `2`–`7` | Maximize a panel: Active, Trials, History, Outcomes, Timeline, Logs |
| `esc` | Restore the overview |
| `l` | Show or hide logs |
| `c` | Copy logs (OSC 52 clipboard) |
| `ctrl+s` | Save an SVG screenshot to `<job-dir>.screenshots/` |
| `ctrl+c` | Cancel. Once trials are running, the first press retires live containers and leaves the job resumable, and a second press stops immediately (exit 130). While resolving or fetching sources, the first press exits at once. During up-front image preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) or the eligibility sweep it cancels gracefully; for images that is `E-STOP` (exit 3), and finished images stay reusable. In the default lazy posture images build inside trials, so the trial-cancel rules above apply. |

The [eval CLI reference](../reference/eval-cli.md#live-progress-and-the-dashboard)
is the authoritative list of dashboard keys and UI modes.

Use `--ui simple` for progress lines (the default when stdout isn't a
terminal) or `-q`/`--ui none` for the final summary only. The UI mode never
changes what runs or what gets recorded.

For more detail, set `AIPERF_LOG=debug`.

From another terminal, `aiperf eval status jobs/first-task` reads the journal
without locking or changing anything.

## Step 4: Read the results

When the run finishes, it prints a readable summary to stderr and one JSON
line to stdout:

```json
{"schema_version":"aiperf.eval.run-summary/1","scope":"multi_trial","run_dir":"…/jobs/first-task","generation":0,"complete":true,"counts":{…},"results_sha256":"…"}
```

New runs also carry an `environment` key: each task's network label and any
recorded-but-unenforced requests.

### Exit codes

| Exit | Meaning |
|---|---|
| `0` | Every trial reached a scored or otherwise final outcome. **Tasks that scored zero still exit `0`.** |
| `1` | Command error before or outside the eval run: a missing credential variable, a failed endpoint probe, a non-Unix host, or a job-directory conflict; also the up-front image-preparation refusals `E-ARCH`, `E-DOCKER`, `E-MATERIAL`, `E-OFFLINE` and `E-PREFLIGHT-UNKNOWN` under `--eager-images`, `--prepare-only` or `aiperf eval images`. In the default lazy posture those conditions surface as per-trial infrastructure failures (exit `3`) instead. |
| `2` | A flag combination was refused (usage), or a **harness fault**: `aiperf` itself broke, not the trial. A harness fault takes precedence over `3`. |
| `3` | Incomplete. Either the eval run finished with infrastructure failures, unrun trials or recorded cleanup failures, or up-front image preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) stopped (per-task failures, `E-DISK`, a Docker Hub rate limit or shutdown) before the job was created. A job that was **interrupted** before it closed can be resumed. A job that **closed** incomplete is not retried by `aiperf eval resume` or an identical rerun, so start a new job name to retry it. After an up-front preparation stop, rerun the same command; finished images are reused. |

### The job directory

Without `-o`, jobs go to `jobs/<job-name>/`, or `jobs/<YYYY-MM-DD__HH-MM-SS>/`
when no name is given. Set the parent with `--jobs-dir`.

```text
jobs/first-task/
  eval.yaml                 the synthesized configuration (same as --print-config)
  dataset.lock.json         the executable lock that ran
  preflight.json            the endpoint probe's report
  eligibility.json          reference-solution verdicts (only with --eligibility)
  plan.json                 Protected  materialized plan
  journal.jsonl             Protected  append-only, fsynced trial journal
  results.jsonl             Protected  one row per repetition: status, classification, reward, stop reason
  records/default.jsonl     Protected  standard request records (per endpoint profile)
  metrics/default.json      Protected  client-side timing and token metrics
  report.json  report.md    Shareable  aggregate report
  trials/default/django__django-15098/rep-0/trial-0/    Sensitive
      trajectory.jsonl  blobs/  blobs.idx   the agent's full conversation and tool I/O
      records.jsonl  raw.jsonl              per-request records and raw HTTP capture
      patch.diff                            the frozen change that was graded
      trial.json                            agent stage: stop reason, counters, image, patch, capture labels
      verify-0/{verification.json, stdout.txt, stderr.txt}   reward, classification, fidelity labels; verifier output
```

The directory is created mode `0700` and its files `0600`.

### What to look at

- **`report.md`** gives, per endpoint profile, *N passed / M eligible* with
  excluded, unscored, infrastructure-failed and harness-faulted counts,
  pass@1 ± SE, pass@k and pass^k at k = `-k` (the line prints at `-k 1`
  too), a per-repository breakdown,
  stop-reason and turns-to-submit histograms, and format-error and limit-hit
  rates. Regenerate it with `aiperf eval report jobs/first-task`. Until the
  job's `results.jsonl` has been assembled (it is written when the job
  closes), report falls back to the trial records and may show finished
  trials as unscored, so resume an interrupted job before interpreting its
  scores. The command is refused while another `aiperf` process holds the
  job.
- **`patch.diff`** and **`verify-0/stdout.txt`** show what the agent changed
  and how the tests judged it.
- **The trajectory**, rendered as a readable timeline:

  ```bash
  aiperf eval inspect jobs/first-task                      # works only if the job holds exactly one trial
  aiperf eval inspect jobs/first-task \
    --trial default/django__django-15098/rep-0 --format html > t.html
  aiperf eval inspect jobs/first-task \
    --trial default/django__django-15098/rep-0 --redact  # payloads elided, ids pseudonymized
  ```

  When the job holds more than one trial, `--trial
  PROFILE/TASK/rep-N[/trial-M]` is required, and inspect exits 2 without
  it. An infrastructure retry adds `trial-1`, so even a one-task job can
  need it. The trial index defaults to `trial-0`.

A missing reward is never counted as a pass. Infrastructure failures, harness
faults, exclusions and unscored trials are reported separately and never
folded into the pass rate silently.

## Step 5: Scale up

### Select tasks

Selection is applied in this order: includes, then excludes, then `-l` or
`--sample`. Tasks keep registry order.

```bash
-i 'django__*'                 # include by fnmatch glob; repeat for more patterns
-x 'django__django-16*'        # then exclude
-l 50                          # then the first 50 that remain
--sample 50                    # or: a deterministic, lock-seeded sample of 50 (conflicts with -l)
```

Leaving all four out selects all 500 tasks. If the `-i` patterns together
match nothing, the error shows the dataset size and example names. A single
pattern that matches nothing is not an error while another pattern matches.

### Repetitions, concurrency and retries

| Flag | Default | Meaning |
|---|---|---|
| `-k`, `--n-repetitions` | `1` | Independent repetitions per task (no upper bound). This enables pass@k and gives tighter error bars. Repetitions are not retries. |
| `-n`, `--n-concurrent` | `4` | Concurrent trials, or `auto` = min(⌊0.75 × cores⌋, 24, ⌊memory / 4 GiB⌋). Size this to your **endpoint** and the host. |
| `--verifier-concurrency` | `auto` | Concurrent verifiers. |
| `--docker-ops` | `8` | Concurrent Docker operations (1–256). |
| `-r`, `--max-retries` | `0` | Extra **infrastructure** retries (no upper bound; the synthesized `run.retry.max_trials` is retries + 1, so the default is `1`). One execution by default, matching Harbor; opt in to additional retries explicitly. A scored zero is never rerolled. |
| `--seed` | `0` | Seeds the task shuffle and retry jitter. |
| `--image-concurrency` | `4` | Parallel image-preparation workers. |

Trials run in the order *(repetition, seeded task shuffle, endpoint profile)*.

Model calls inside a trial also retry transient failures (HTTP 429, 5xx,
or transport failures before any content arrives), up to 3 physical tries per
call. Retries honor `Retry-After` and stay within the task's wall time.
Authentication, context-length and output-length failures are not retried
within the call, and a model output the agent rejects (a format error) is
never retried. A malformed response *stream* is not retried within the call
either, but it earns the trial a whole-trial retry.

If infrastructure or transient endpoint failures repeat (5 within 60 s), the
eval run **pauses** new trials until Docker and the endpoint respond again.
Running trials continue. An auth or `model_not_found` failure before the
endpoint has served any session aborts that endpoint's remaining trials as
`not_run`.

### Limits

| Flag | Default | Meaning |
|---|---|---|
| `--agent-wall-time-seconds S` | the task's authored timeout | Absolute wall-clock limit for the agent. |
| `--command-timeout-seconds S` | `60` | How long one `bash`/`bash_poll` observation waits (default 60 s) at most; the authored value replaces the default. A window that expires is a non-fatal `running` observation — the command is **not** killed, and the agent can `bash_poll` it. |
| `--model-calls N` | 1,000,000 (Harbor Terminus-2's default) | Hard limit on model turns. |
| `--temperature T`, `--max-output-tokens N` | server default (Messages output cap: 4096) | Sampling overrides for Chat Completions and Anthropic Messages. Refused for Responses and for installed CLI agents. |

### A full run

```bash
aiperf eval run -d swebench-verified -m org/model \
  --url http://model-host:8000/v1 --api-key-env MODEL_API_KEY \
  -n 16 --job-name full-500
```

Before you start the full run, check the daemon's storage and your Docker Hub
limits (see [Cache, disk and Docker Hub limits](#cache-disk-and-docker-hub-limits)),
and confirm the endpoint can serve `-n` concurrent agent sessions.

## Resume, rerun and regrade

**A job interrupted by a crash, `ctrl+c` or a lost host** before it closed
resumes from its journal. A job that already closed, even incomplete, isn't
re-run by resume; it only re-reports its results.

```bash
aiperf eval resume jobs/full-500
```

`aiperf eval resume` takes only the job directory plus `--ui`/`-q`. Finished
trials are kept. A trial with sealed independent artifact inputs or an
explicit Fresh patch can rerun **verification only**. A lost live/shared
verification reruns the agent as that repetition's next trial. Containers from the interrupted process are swept by label. A lost
model conversation is never resumed mid-way.

Rerunning the **same `eval run` command with the same `--job-name`** resumes
too, but only if the synthesized configuration is byte-identical to the
stored `eval.yaml`. If anything changes the configuration, the command
refuses and names the top-level fields that differ:

```text
job directory …/jobs/full-500 already exists and was created with a different configuration (differs: run); choose another --job-name, or resume it with aiperf eval resume …
```

These flags don't change the configuration, so they can differ on a rerun:
`--offline`, `--allow-full-tree`, `--eligibility`, `--image-concurrency`,
`--min-free-bytes`, `--export`, `--ui` and `-q`. `--prepare-only` also leaves
the configuration unchanged, but it isn't a resume control: use a new job
name for preparation-only runs. These do change it: the task selection,
every flag that appears in `--print-config`, and `--docker-ops`. The cache
root (`--cache-dir`, `AIPERF_CACHE_DIR`, `XDG_CACHE_HOME`, `HOME`) changes it
in both postures: under `--eager-images` the lock-bound image-ledger path is
part of the configuration, and in the default lazy posture the document
records the effective cache root directly as `sandbox.source_cache` (the lock
is the relative `dataset.lock.json`), so resume and regrade rebind sources
from the recorded root and rerunning a named job under a different cache root
is refused like any other configuration change. `-o DIR` names the exact job directory (unlike
Harbor's `-o`, which names the jobs parent), and it must not already exist.
It cannot be combined with `--jobs-dir` or `--job-name`.

Only one process can hold a job directory at a time. A second `run`, `resume`
or `regrade` is refused with ``another aiperf process holds the run
directory …; a run directory takes one `eval run`, `eval resume` or `eval
regrade` at a time``.

**Regrade** verifies retained inputs in a fresh container into a new journal
generation. Shared/live and `in_place` runs replay their sealed declared
artifacts, not the old agent environment; the result can differ from the live
grade. Explicit Fresh comparison replays its clean Git patch. The agent never
reruns. Regrade needs a closed job. For example, the `ab-bf16` job from the A/B
section below:

```bash
aiperf eval regrade jobs/ab-bf16
```

If a regrade is interrupted, run `aiperf eval regrade` on the job again;
`aiperf eval resume` refuses jobs with regrade generations.

For Hub (`-d`) jobs, `aiperf eval resume` and `aiperf eval regrade` recover the
original source cache from the recorded exact-lock image-ledger layout under
up-front preparation (`--eager-images`), and preserve the saved
`dataset.fetch` policy. Re-running the same named shortcut
with `--offline` also preserves that policy while forbidding source and image
acquisition from the network. Omitting `--offline` cannot relax a saved no-fetch
policy. Offline cache misses refuse without network fallback; restore that cache
before retrying. Hand-authored custom
ledger layouts retain environment-based cache resolution. For custom-registry
(`--registry-path`) jobs using `--cache-dir` or `--allow-full-tree`, rerun the
same named shortcut to retain those source-acquisition options.

## Verification modes

| `--verify` | Where the tests run | Use it when |
|---|---|---|
| `authored` (**default** for native and oracle runs; providers default to `fresh`) | Shared tasks grade the live agent environment; separate tasks upload declared artifacts into their verifier image. Neither requires Git. | You want Harbor's authored topology. |
| `in_place` | In the agent's own container; conflicts with an authored separate verifier. | You explicitly want shared state. |
| `fresh` | Without an authored separate verifier, apply a Git patch in a new container from the same image. | You explicitly want native patch-only comparison. |

The plan records the mode (`authored` / `in_place` / `fresh`), and report and
comparison caveats retain that choice and resolved grading authority. None makes
native-agent scores leaderboard-comparable.
`--verifier-egress authored|none|offline_prewarmed` controls the verifier's
network: the task's authored policy (default), no network, or no network
with a label stating that you assert the image already holds every verifier
dependency. That assertion is not verified.

**Keep the default `authored` verifier egress for SWE-bench Verified.** Every task's
`tests/test.sh` installs its grader from PyPI at grading time
(`uv run parser.py`, which needs `swebench`, `datasets` and `fastcore`) and
writes reward `0` when that fails. Without network, otherwise-scorable
trials turn into scored zeros when that setup fails (infrastructure
failures and excluded trials stay separate), and an A/B with both arms
offline still "compares" cleanly. The published task Dockerfiles don't
prewarm those packages and the shortcut adds no prewarming step, so don't
assert `offline_prewarmed` unless you have independently established that
offline grading works. A shared task cannot change the retained agent
container's network: an incompatible narrowed verifier network is refused
before trial execution (`… authored shared/in_place …; use verify: fresh`).
Use explicit Fresh comparison or an authored separate verifier for independent
network policy.

## Reference-solution eligibility and oracle runs

Some SWE-bench Verified tasks can't pass even with the reference solution,
because of environment drift, timeouts or upstream harness issues. `aiperf`
ships a known-issues list derived from the "Known Issues and Excluded Tasks"
section of Harbor's SWE-bench adapter README at `bf991e49`: six deterministic
reference failures, such as `astropy__astropy-8872` and
`django__django-10097`, and one timeout-dependent task,
`scikit-learn__scikit-learn-14710`. Harbor lists the two `sphinx-doc` tasks
separately, as upstream SWE-bench harness issues; `aiperf` counts them with
the deterministic failures. The list is **annotation only**: it never
removes tasks from your selection. Those historical annotations apply only to
the original V1 executable-lock digest; a current Hub lock sharing the dataset
name does not inherit them. Its actual reference verdict is still recorded.

To measure eligibility on your own host, run each task's reference solution:

```bash
# Model-free: run the reference solutions only (no -m/--url).
aiperf eval run -d swebench-verified -l 50 --job-name oracle-50
# The same as passing -a oracle explicitly.

# Or alongside a model run, which then reports an eligible denominator:
aiperf eval run -d swebench-verified -m org/model --url http://model-host:8000/v1 \
  --eligibility --job-name scored-50 -l 50
```

The oracle job writes `eligibility.json` and calls no model. It refuses
endpoint, sampling, native-agent limit (`--model-calls`,
`--command-timeout-seconds`), capture, repetition, pool, retry, seed and
export flags, and `--print-config`.

With `--eligibility`, the reference sweep runs before the scored eval run —
after up-front image preparation when `--eager-images` is in effect. If it
can't complete (for example on an
infrastructure failure), no model eval run starts. Once it completes, all
selected tasks still run, and the report adds the eligible denominator and
lists exclusions with their reasons (a reason that isn't safe to share prints
as `redacted_reason`). Results are cached at
`<cache>/eligibility/<key>.json`, keyed by lock, prepared images (when
up-front preparation recorded them), verify mode
and egress, verifier version and the oracle wall budget.

## Endpoint and agent options

### Endpoint dialect and authentication

```bash
# OpenAI Chat Completions (default)
--url https://host/v1 --api-key-env OPENAI_API_KEY

# OpenAI Responses
--endpoint-type responses --url https://host/v1 --api-key-env OPENAI_API_KEY

# Anthropic Messages (x-api-key + anthropic-version)
--endpoint-type messages --url https://host --api-key-env ANTHROPIC_API_KEY

# Anthropic Messages with a bearer token instead of x-api-key
--endpoint-type messages --auth-type bearer --bearer-token-env MY_TOKEN

# Extra env-backed headers (repeatable), and a custom request path
--header-env X-Org-Id=MY_ORG_ID --endpoint-path /custom/chat/completions
```

All credential flags take **environment variable names**. Values are redacted
everywhere they would otherwise be persisted. `--url` must be HTTP(S) with no
userinfo, query or fragment.

`--endpoint-profile LABEL` renames the `default` profile. The label is printed
in shareable reports, so **don't put hostnames or secrets in it**.

### Agent presets

| `-a` | Tools | Notes |
|---|---|---|
| `aiperf-shell-v1` (default when `-m` is given) | `bash`, `bash_poll`, `submit` | Native agent. |
| `aiperf-shell-editor-v1` | adds `str_replace_editor` (`view`/`create`/`str_replace`/`insert`) | Native agent with a file editor tool. |
| `oracle` (default when no `-m`) | none | Reference solutions; no model. |
| `claude-code`, `codex`, `pi` | the CLI's own | Installs (when missing) and runs the vendor CLI inside the task container (below). |

Any other `-a` value, including Harbor's other installed agents, is refused
with the list of available agents.

### Installed CLI agents (`claude-code`, `codex`, `pi`)

```bash
aiperf eval run -d swebench-verified -a claude-code -m MODEL \
  --url https://anthropic-compatible-host --api-key-env ANTHROPIC_API_KEY -l 5
```

This runs the vendor CLI the way Harbor's installed agents do. Before the
agent starts, `aiperf` checks for the CLI and, when it's missing, installs it
inside the task's agent container using Harbor's distro-specific setup (npm
on Alpine; the official installer or nvm plus npm on glibc images such as the
Ubuntu-based SWE-bench images). The endpoint reaches the container as
`ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL`, passed through exactly as you typed
`--url`, so give each CLI the base it expects. Claude Code gets the key as
`ANTHROPIC_API_KEY`. Codex gets Harbor's carrier: `OPENAI_API_KEY` plus a
private `$CODEX_HOME/auth.json`, and its `config.toml` gets `openai_base_url`
(a custom `model_providers` entry on the capture arm).
The task instruction arrives through the `AIPERF_INSTRUCTION` environment
variable. `--bearer-token-env` alone instead selects `ANTHROPIC_AUTH_TOKEN`
(Claude Code) or a ChatGPT `auth.json` (Codex). Codex keeps only the last
slash-separated segment of `-m`.

Know the differences before you use them:

- **Setup has its own fixed 360-second budget** and runs on the task's
  authored network, before the agent's wall time starts.
  `--agent-wall-time-seconds` doesn't extend it. Expect roughly 2 to 3.5
  minutes per trial on glibc images: a real `psf__requests-1142` image
  measured about 2 minutes for each CLI. Setup runs again on every trial
  and every infrastructure retry, because each one starts a fresh container.
  Offline images must already contain a usable CLI.
- **Pin a version with `--agent-version RELEASE`** (or `agent.version` in
  YAML). Without a pin, a usable CLI already in the image is reused;
  otherwise it's installed in each fresh container. Channels such as
  `latest` reinstall every trial, and floating versions aren't
  reproducible.
  `trial.json.provider_setup` records the requested and installed version,
  the setup commands and their duration.
- **Setup failures are infrastructure, not zeros.** A failed install, a CLI
  that still isn't usable afterwards, and a provider exit `126`/`127` are
  retryable infrastructure failures with no reward. They're never scored
  zeros.
- **Endpoint problems after a successful install still grade.** If the CLI
  installs but can't reach or authenticate to your endpoint, it exits nonzero
  and the unchanged tree is graded, so the task can score zero. The endpoint
  probe is skipped for these agents. Recent Codex releases try a WebSocket
  connection to `/v1/responses` first, and a server that rejects that
  handshake may produce such zeros. Try one task first
  (`-l 1`) and check the trial's `agent/stdout.txt`.
- **Unlike the native agent, the credential enters the task container**, as a
  secret environment variable (and, for Codex, a private `auth.json`). It is
  redacted from retained output but is visible on the host `docker` client's
  argv while the agent runs.
- Verification defaults to `fresh` for these agents — a provider's verifier
  never runs in a container third-party CLI code controlled — not to the
  task's authored shared/separate topology as for native agents. Choose
  explicit `--verify authored` only when you mean to grade in that authored
  topology; shared grading then inherits state the CLI controlled.
- The CLI builds its own requests, so `--temperature`, `--max-output-tokens`,
  `--model-calls`, `--command-timeout-seconds`, `--endpoint-path` and
  `--capture-raw`/`--no-capture-raw` are refused, and so are `--header-env`
  and `--auth-type`. `--bearer-token-env` must be used alone, never with
  `--endpoint-type`; otherwise `--endpoint-type` is accepted but ignored. No
  native raw capture is recorded.

The [eval CLI reference](../reference/eval-cli.md#agentkind-external) is the
authoritative description of provider setup, credentials and failure
classification.

## Compare two endpoints (A/B)

The most common use is a controlled comparison: the same tasks, agent and seed
against two serving configurations, such as BF16 vs FP8.

**Option 1: two jobs, compared afterwards.**

```bash
aiperf eval run -d swebench-verified -m org/model --url http://bf16-host:8000/v1 \
  --sample 100 -k 3 --verify fresh --endpoint-profile bf16 --job-name ab-bf16
aiperf eval run -d swebench-verified -m org/model --url http://fp8-host:8000/v1 \
  --sample 100 -k 3 --verify fresh --endpoint-profile fp8 --job-name ab-fp8

aiperf eval compare jobs/ab-bf16 jobs/ab-fp8
```

Endpoint URL, model name and profile label are not part of the comparability
key, so these two jobs compare without `--allow-diff`. Under
`--eager-images` the prepared-image ledger is part of the key, so run both
jobs against the same Docker daemon and cache root. In the default lazy
posture the plan key binds no image identity; if image identity matters to
the comparison, keep that same-daemon hygiene yourself.

**Option 2: one job with two endpoint profiles.** Trials are interleaved task
by task, so both arms see the same conditions over time. Start from the
synthesized document:

```bash
aiperf eval run -d swebench-verified -m org/model --url http://bf16-host:8000/v1 \
  --sample 100 -k 3 --verify fresh --endpoint-profile bf16 --eager-images --print-config > ab.yaml
aiperf eval run -d swebench-verified --sample 100 --prepare-only --job-name ab-prep
cp jobs/ab-prep/dataset.lock.json .        # ab.yaml refers to ./dataset.lock.json
# Edit ab.yaml: copy the endpoint_profiles.bf16 block to a new fp8 block and change its urls.
aiperf eval run ab.yaml -o jobs/ab-one-job
aiperf eval compare jobs/ab-one-job --endpoint-profile-a bf16 --endpoint-profile-b fp8
```

Running from a YAML document behaves differently from the shortcut:

- **It never builds images** when the document binds an image ledger — which
  is why the `--print-config` step above passes `--eager-images`. It only
  uses images already in the ledger, and fails on any selected task that is
  missing. That makes the `--prepare-only` step required, and it must use the
  same cache root as the `--print-config` run.
- **Its image-ledger path is fixed in the YAML** at `--print-config` time, and
  it reads the source cache from the environment (`AIPERF_CACHE_DIR`,
  `XDG_CACHE_HOME`, `HOME`). Keep the environment unchanged between the
  print, prepare and run steps. `--cache-dir`, `--offline` and
  `--allow-full-tree` can't be combined with a YAML document.
- **It sends no endpoint probe** for either profile, so check both endpoints
  yourself first.

`compare` prints the paired difference (B − A) against a tolerance (default
0.03 absolute pass rate, or `--tolerance D`), a repository-clustered bootstrap
interval, an exact McNemar test (one repetition) or a sign-flip permutation
test (`-k` > 1), a power table with `repetitions_needed`, and per-task flips.

| Exit | Verdict |
|---|---|
| `0` | `within` tolerance |
| `3` | `outside` tolerance |
| `4` | `inconclusive` |

Two runs compare only if their comparability fields match. On a mismatch,
`compare` names the differing fields, gives no verdict and exits `1`. A bad
`--tolerance` value is rejected from argv alone, so it exits `2`. An unknown
`--allow-diff` field can only be judged against the run directory's own
comparability fields, so it is an input error that exits `1`, not a usage
error (and it prints no `usage:` line). Use
`--allow-diff FIELD` only when you mean to waive that field. **Read the
caveats block** before acting on any verdict. The
[compare reference](../reference/eval-cli.md#aiperf-eval-compare) is the
authoritative description of its statistics and exit codes.

## Cache, disk and Docker Hub limits

**Cache root.** The cache is `--cache-dir DIR` if given, otherwise
`$AIPERF_CACHE_DIR/eval`, otherwise `$XDG_CACHE_HOME/aiperf/eval`, otherwise
`~/.cache/aiperf/eval` (`XDG_CACHE_HOME` and `HOME` are used only when they
are absolute paths). It holds the verified source cache, the image ledger
(`images/<lock-sha256>/as-published-v1.jsonl`, written by up-front
preparation), eligibility results and
preflight diagnostics. Directories are created owner-only. Ledger image IDs
are local to one Docker daemon, so copying the ledger to another host moves
no images.

**Offline reruns.** `--offline` forbids source and image fetches and never
falls back to the network. Missing sources fail first, with `--offline: not
cached: task source commits or member blobs; run once online or pass
--repository URL=PATH` (exit `1`, before the job is created). Under
`--eager-images`, `--prepare-only` or `aiperf eval images`, missing images
fail with `E-OFFLINE: N prepared images are not cached and verified` (exit
`1`); in the default lazy posture an offline image miss instead fails the
affected trials as infrastructure failures after the job exists. Once the
images are cached, `aiperf eval resume <dir>` continues the job only if it
was interrupted before closing; a job that closed incomplete is not retried,
so start a new job name (or allow more infrastructure retries with `-r`).
`--offline` doesn't block the model endpoint or a task's own network. If the
Git server doesn't support
sparse (blobless) fetching, live Hub acquisition permits a full-tree fallback
for parity. Custom-registry V1 acquisition requires `--allow-full-tree`.
Full-tree acquisition is distinct from sparse acquisition; the source-cache
receipt records which happened.

**Disk.** When at least one selected image must be built, up-front image
preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) first
measures the daemon's free space with a digest-pinned Alpine helper
container. If every image is reused, the helper is still staged (a
`--pull=never` run, re-staged with a bounded pull online when pruned) so the
material-visibility probe can run, but the free-space measurement is
discarded — no allocation decision rides on full reuse. It refuses with
`E-DISK` (showing bytes available, the watermark and the estimated
requirement) when measured free space is below the estimate, and exits `3`
before the job is created; in the default lazy posture a short disk instead
fails the affected trials as infrastructure failures after the job exists.
The estimate is a heuristic, not a reservation. With uncalibrated sizing, the
initial check of the selected set uses only the watermark, while each worker
still checks the watermark plus in-flight scratch space. `aiperf` never
prunes Docker. To fix it, free space, lower the selection, or adjust
`--min-free-bytes`.

**Docker Hub HTTP 429.** Up-front image preparation (`--eager-images`,
`--prepare-only`, `aiperf eval images`) shares a backoff across workers. If
the budget runs out, the command stops with `Docker registry rate limit (HTTP
429)` and exits `3` without creating the job. Images that finished are
recorded in the ledger and reused when you rerun. In the default lazy posture
a rate limit instead fails the affected trials as infrastructure failures
after the job exists; `aiperf eval resume <dir>` retries them only while the
job is still open (interrupted before closing) — a job that closed incomplete
is not retried, so start a new job name or allow more infrastructure retries
with `-r`. Either way, raise the limit first with `docker login` or a
mirror/pull-through cache.

## Sharing results safely

| Artifact | Class | Share? |
|---|---|---|
| `report.json`, `report.md`, `aiperf eval compare` output | Shareable | Yes. They contain no endpoint URL, model name or credential variable name. SWE-bench task ids are public and print verbatim. |
| `eval.yaml`, `plan.json`, `journal.jsonl`, `results.jsonl`, `records/`, `metrics/` | Protected | Run identity and per-trial records; `eval.yaml` and `plan.json` contain endpoint URLs, model names and env-var names. Don't share raw. |
| `trials/**` (trajectory, blobs, `raw.jsonl`, patches, verifier output) | Sensitive | Prompts, model outputs and tool output. Don't share raw. `aiperf eval inspect --redact` renders a Protected projection; review it before sharing. |

`--export harbor` (or `aiperf eval export jobs/NAME --format harbor` later)
writes a public Harbor-format projection of the report rows under
`jobs/NAME/exports/harbor/`, for tools that read Harbor job results.

Native raw HTTP capture (`raw.jsonl`) is on by default. Turn it off with
`--no-capture-raw`.

## Troubleshooting

| Message | Cause and fix |
|---|---|
| `eval run needs an aiperf.eval/1 document or -d/--dataset NAME[@VERSION]` | Pass `-d swebench-verified` or a YAML path. |
| `CONFIG cannot be combined with shortcut flags` | Use either a YAML document or `-d …` flags. Use `--print-config` to turn flags into a document. |
| `-m needs --url` | The native agent needs your endpoint base URL. |
| `credential environment variable X is not set or is empty` (exit 1) | Export it in the same shell. |
| `--api-key is not accepted: export the key and pass --api-key-env VAR` | Keys are never accepted on argv. Export the key and pass its variable name. |
| `credential option expects an environment variable name, not NAME=VALUE` | Pass only the variable name. |
| `Harbor dataset/version not found` | Inspect `aiperf eval dataset list` and `info` for names and releases returned by the live registry, or use an exact retained lock offline. |
| `Protected preflight diagnostics: <DIR>; requested job was not created` | The endpoint probe failed. Common causes: wrong URL or model, authentication (401/403), a timeout or connection failure, another HTTP error status, a malformed stream, or a server that rejects tool calling (HTTP 400). The `aiperf: …` line on stderr names the cause. Read the diagnostics in `<DIR>` (under `<cache>/preflight-failures/`). They are Protected, so review them before sharing. |
| `non-scored endpoint probe is inconclusive or has unknown usage` (warning) | The probe got no valid tool arguments, no usage, or a truncated reply. The run continues, but check that the server's tool-call parser is enabled. |
| `E-ARCH: amd64-pinned Harbor task images need a Linux amd64 Docker daemon, or a Linux arm64 daemon …` | The daemon is neither linux/amd64 nor linux/arm64 (for example a Windows-containers daemon). Use a Linux amd64 or arm64 daemon. |
| `aiperf: image preparation failed: … exec format error …` (arm64 daemon, up-front preparation) | The daemon cannot run x86_64 binaries. Enable its amd64 emulation (`colima start --vz-rosetta`, or QEMU binfmt on a Linux arm64 host); the message names the fix. In the default lazy posture the same condition fails the affected trials as infrastructure failures after the job exists. |
| `E-MATERIAL: …` | The daemon cannot see trial material (colima shares only your home directory; a remote daemon shares nothing). Set `AIPERF_EVAL_MATERIAL_ROOT` to an existing `0700` directory you own that the daemon sees at the same path, for example under `$HOME`. This refusal happens before the job is created under up-front preparation (`--eager-images`); in the default lazy posture it surfaces as a per-trial Materialization error naming `AIPERF_EVAL_MATERIAL_ROOT`, after the job exists. |
| `E-DOCKER: Docker is required and the daemon did not answer` | Start Docker or point `DOCKER_HOST` at it. |
| `E-PREFLIGHT-UNKNOWN: daemon image storage could not be measured` | Up-front preparation could not measure the daemon's free space. Allow the pinned Alpine helper image to be pulled, or use a supported daemon. |
| `aiperf: image preparation failed: task=…, stage=…, reason=…` | Up-front preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) failed. Every failure is listed, followed by `requested job was not created`. Fix the failures and rerun; finished images are reused. In the default lazy posture a per-task image failure is a per-trial infrastructure failure inside the journaled job instead. |
| `--offline: not cached: task source commits or member blobs …` | Run once online with the same cache root, or map local clones with `--repository URL=PATH`. |
| `E-OFFLINE: N prepared images are not cached and verified` | Up-front preparation (`--eager-images`, `--prepare-only`, `aiperf eval images`) under `--offline` found selected images missing from the ledger. Prepare the selected tasks online first (`--prepare-only` works). In the default lazy posture an offline image miss is instead a per-trial infrastructure failure after the job exists. |
| `job directory … already exists and was created with a different configuration (differs: …)` (exit 1) | Use a new `--job-name`, or `aiperf eval resume` without changed flags. See [Resume, rerun and regrade](#resume-rerun-and-regrade) for which flags count. |
| `output … already exists; use a new -o path or aiperf eval resume …` (exit 1) | `-o` and timestamped jobs never reuse a directory. |
| `timeout multipliers are not supported yet` | Use `--agent-wall-time-seconds`. |
| `unsupported --ak key …; supported keys: …` | `--ak` / `--agent-kwarg` is admitted only for the native aiperf-shell presets, and only for the listed keys. For installed CLI providers use `--agent-version`, and for credential variable names `--api-key-env` / `--bearer-token-env`. Task-environment injection itself is supported: `--agent-env KEY=VALUE` (`--ae`) and `--verifier-env KEY=VALUE` (`--ve`), both repeatable and last definition wins, override the agent and verifier task environments, and `--env-file FILE` supplies private dotenv values for explicitly authored task-variable references. |

For a job that was created and then failed or was interrupted, the evidence
on disk can be read without rerunning anything:

```bash
aiperf eval status jobs/NAME           # journal counts: pending, active, finished, retries
aiperf eval report jobs/NAME           # scores appear once the job has closed
aiperf eval inspect jobs/NAME --trial PROFILE/TASK/rep-N --redact
```

## Flag reference

`aiperf eval run --help` is authoritative. A positional `CONFIG` (or
`-c/--config FILE`) runs a YAML document instead and can't be combined with
the shortcut flags. Shortcut flags by group (`-k` also accepts
`--repetitions`, and `--ui` also accepts `--ui-type`):

| Group | Flags |
|---|---|
| Dataset | `-d/--dataset NAME[@VERSION]`, `--dataset-lock FILE`, `--registry-path DIR` (+ `--registry-revision`, `--registry-url`), `--repository URL=PATH` |
| Selection | `-i/--include-task-name GLOB`, `-x/--exclude-task-name GLOB`, `-l/--n-tasks N`, `--sample N` |
| Agent | `-a/--agent`, `-m/--model`, `--agent-version` (claude-code/codex/pi only), `--model-calls`, `--agent-wall-time-seconds`, `--command-timeout-seconds`, `--temperature`, `--max-output-tokens` |
| Endpoint | `--url`, `--endpoint-type chat\|responses\|messages`, `--endpoint-path`, `--api-key-env`, `--auth-type bearer`, `--bearer-token-env`, `--header-env H=ENV`, `--endpoint-profile` |
| Eval run | `-k/--n-repetitions`, `-n/--n-concurrent`, `--verifier-concurrency`, `--docker-ops`, `-r/--max-retries`, `--seed` |
| Verification | `--verify authored\|in_place\|fresh`, `--verifier-egress`, `--eligibility` |
| Preparation | `--eager-images`, `--image-concurrency`, `--min-free-bytes`, `--cache-dir`, `--offline`, `--allow-full-tree`, `--prepare-only`, `-e/--env docker` |
| Task environment | `--agent-env KEY=VALUE` (`--ae`), `--verifier-env KEY=VALUE` (`--ve`), `--env-file FILE` |
| Output | `--jobs-dir`, `--job-name`, `-o/--output DIR`, `--print-config`, `--export harbor`, `--capture-raw` / `--no-capture-raw`, `--ui`, `-q` |

Related reading:

- [Eval CLI reference](../reference/eval-cli.md) covers the `aiperf.eval/1`
  document, suites, `status`/`report`/`compare`/`inspect`/`export`, and raw
  capture.
- [Agentic evaluations](../accuracy/agentic-evals.md) covers single local and
  Git task packages.
