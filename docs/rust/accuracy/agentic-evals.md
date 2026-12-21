<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agentic Evaluations

`aiperf eval run` runs Harbor-compatible tasks through the native AIPerf
evaluator. Start with the one-command SWE-bench shortcut below; use a YAML
document when you need an explicit configuration or a local task package.
This is separate from `aiperf profile --accuracy-benchmark`, which scores
responses to benchmark questions during a performance run. See
[Accuracy Benchmarking](accuracy-benchmarking.md) for that workflow.

For a short one-task OpenRouter walkthrough, see
[Get started with SWE-bench Pro](../tutorials/swebench-pro-getting-started.md).

For explicit Docker or native Kubernetes task Pods, schema `aiperf.eval/2`,
`ready_v2` budgets and executable fresh/in-place task/suite configurations, use
[Foreground eval runtimes](foreground-eval-runtimes.md). For operator-managed
detached runs, see [Detached Kubernetes evals](detached-evals.md).

## Run SWE-bench Verified in one command

You need the native `aiperf` executable on Linux or macOS (see
[Run on macOS](#run-on-macos)), Git installed and available on
`PATH`, a running Docker daemon, network access for dataset/image preparation,
and an OpenAI-compatible chat endpoint
that supports streaming and tool calling. Export your endpoint's API key as
`MODEL_API_KEY` before running; `--api-key-env` takes the variable name, not its
value. Replace the quoted `<model>` and `<url>` placeholders:

```bash
aiperf eval run -d swebench-verified -m '<model>' --url '<url>' --api-key-env MODEL_API_KEY
```

For a step-by-step walkthrough (scaling, resume, verification modes, A/B
comparison and troubleshooting), see the
[SWE-bench Verified getting-started tutorial](../tutorials/swebench-verified-one-command.md).

Allow substantial Docker storage: image preparation defaults to a 20 GiB
free-space watermark, not an estimate of the full suite's storage needs. Start
with the single-task filter below before attempting the full suite.

This resolves current Harbor Hub membership, records immutable source identities,
prepares selected sources, probes the endpoint, and runs the native
`aiperf-shell-v1` agent. Each task's image builds as its trial starts;
`--eager-images` selects up-front image preparation. Use `aiperf eval dataset
info swebench-verified@1.0`
to inspect an explicit release before running. Start small by adding
`--include-task-name 'django__django-15098'`; repeat `--include-task-name` for
more tasks (quoted glob patterns are also accepted). No YAML or manually
created dataset lock is needed. The default output is `jobs/<timestamp>/`;
`--job-name my-first-swebench` gives it a stable name. Add `--print-config` to
view the synthesized strict YAML without Docker execution. Do not combine
shortcut flags with a positional YAML configuration.

### Choose verification fidelity

Shortcuts and YAML documents default to `sandbox.verify: authored`; shortcut
runs with an installed provider agent (`claude-code`, `codex` or `pi`) default to
`fresh`. Shared tasks grade the live agent environment without Git;
separate tasks upload declared artifacts into their verifier image. Shared
verification is exposed to agent state, not independent isolation.

`--verify fresh` explicitly selects native frozen-patch comparison when the task
does not author a separate verifier; this requires a real Git baseline. The
`fresh_verify` label describes that patch-based comparison, not Harbor's shared
default. Neither topology makes native agent scores Harbor-provider or
leaderboard-comparable.

### Run on macOS

The same command is supported on macOS against Docker Desktop, OrbStack or
colima; Harbor has no host-OS gate for local Docker runs either.
Task containers run in the runtime's Linux VM, so these points differ from a
Linux host:

- **Apple silicon emulates the SWE-bench images.** The pinned SWE-bench
  Verified bases are `linux/amd64` only, and an Apple silicon daemon is
  `linux/arm64`. Harbor runs them under the daemon's emulation (Rosetta or
  QEMU); AIPerf does the same, but explicitly: it builds those images with
  `--platform linux/amd64`, prints a warning, records
  `emulation: amd64_on_arm64` in the image ledger and the run plan, and adds an
  `environment:` caveat to the report. Scores are recorded normally; timing is
  not comparable with native `linux/amd64` runs, and the ledger identity keeps
  emulated runs out of a native run's comparability key. If the runtime cannot
  emulate `linux/amd64` (colima without `--vz-rosetta` or binfmt), the image
  build fails with `exec format error` before any job is created, and the
  failure names how to enable emulation. Intel Macs run the images natively.
- **Bind-mount visibility.** Trial material lives under `TMPDIR`, resolved
  to `/private/var/folders/...`, which Docker Desktop and OrbStack share by
  default.
  colima shares only your home directory; set `AIPERF_EVAL_MATERIAL_ROOT` to an
  existing `0700` directory you own under `$HOME`. A daemon that cannot see
  the material is refused with `E-MATERIAL`, naming that variable, before any
  image builds.
- **Concurrency.** The default runs 4 trials at once, as Harbor does.
  `--n-concurrent auto` sizes from this Mac's cores and memory, not the Docker
  VM's; on Docker Desktop, raise its memory limit (Settings → Resources) or
  pass a fixed count.
- **Cache directory.** The source cache refuses symlinked ancestors, and macOS
  `/tmp` and `/var` are symlinks. The default (`~/.cache/aiperf/eval`) works;
  pass `--cache-dir` under `$HOME` or `/private/tmp`, not `/tmp`. A refused
  path names the symlink and the real path to pass instead.
- **Installing.** The in-container command-authority helper is a static Linux
  executable for the VM's architecture. See the
  [native README](https://github.com/ai-dynamo/aiperf/blob/main/rust/README.md)
  for installation and build requirements.

### Diagnose failures and read interrupted runs

`AIPERF_LOG` applies to eval runs as well as profiling; for example:

```bash
AIPERF_LOG=debug aiperf eval run -d swebench-verified -m '<model>' --url '<url>' --api-key-env MODEL_API_KEY --include-task-name 'django__django-15098'
```

If the shortcut's endpoint preflight fails, stderr prints
`Protected preflight diagnostics: <DIR>; requested job was not created`.
The diagnostics are stored under `<eval-cache>/preflight-failures/<pid>-<ordinal>/`
in protected directories (mode `0700`). Use the printed path, not a
nonexistent `jobs/` run. These are diagnostic artifacts, not scored results;
review them before sharing.

If execution created a run directory before failing or being interrupted,
read its durable evidence without rerunning the model:

```bash
aiperf eval status '<run-dir>'
aiperf eval report '<run-dir>'
aiperf eval inspect '<run-dir>' --trial '<PROFILE/TASK/rep-N/trial-M>' --redact
```

Replace the paths and trial selector with the actual run's values.
`status` reads live/interrupted journal counts; `report` summarizes available
results, not a promise that every trial completed. `inspect` validates one
captured native trajectory and can also take its bare trial directory.
It requires retained, valid trajectory evidence; any recorded seal must
validate. Incomplete or malformed trials may refuse inspection. Without `--redact`, inspection is
Sensitive (raw prompts and tool output); `--redact` selects the Protected
projection. Preflight-only diagnostics and command-only external trials are
not trajectory inputs. See the [eval CLI reference](../reference/eval-cli.md)
for read-back formats and resume controls.

## YAML path: run one local task

You need the native `aiperf` executable and a running Docker daemon. Create
`./task/` with the following four files (the checked-in `aiperf` crate's
`local_task` fixture uses these exact contents).

`task/task.toml`:

```toml
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
schema_version = "1.0"
artifacts = ["/work/result.txt"]

[task]
name = "example/write-result"

[environment]
workdir = "/work"

[agent]
timeout_sec = 30.0

[verifier]
environment_mode = "shared"
timeout_sec = 10.0
```

`task/environment/Dockerfile`:

```dockerfile
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
FROM alpine:3.20
RUN apk add --no-cache git && mkdir -p /work /logs/verifier
RUN printf '#!/bin/sh\nprintf result > /work/result.txt\n' > /usr/local/bin/aiperf-task-agent \
    && chmod +x /usr/local/bin/aiperf-task-agent
WORKDIR /work
```

`task/instruction.md`:

```text
Write a file named result.txt containing the word result.
```

`task/tests/test.sh`:

```sh
#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
set -eu
test "$(cat /work/result.txt)" = result
mkdir -p /logs/verifier
printf '{"reward":1.0}' > /logs/verifier/reward.json
```

Beside `task/`, create `task.yaml`:

```yaml
schema: aiperf.eval/1
dataset: { kind: local, path: ./task }
agent:
  kind: external
  command: ['/bin/sh', '-c', 'printf result > /work/result.txt']
sandbox: { verify: in_place }
```

Then run (the output directory must not already exist):

```bash
aiperf eval run task.yaml -o task-run
```

> In-place verification does not require Git: the verifier consumes the live
> agent environment, including this fixture's `/work`. Separate Harbor
> verification consumes declared artifacts instead. Neither route creates a
> repository or invents a baseline. Explicit native `fresh` patch comparison
> requires Git.

This is a **command-only** external agent: omit `model_binding` and
`endpoint_profiles` entirely. A dummy endpoint profile is refused, not
required. The argv runs once inside Docker, in `/work`; it is not a host
shell command. With `command` omitted, AIPerf uses the package's installed
agent command instead.

`capture.raw: true` is supported only for native agents on instruction,
Harbor and Open Lab datasets. It is refused on local/Git datasets and for
external agents; on those routes raw capture stays off with no
`client_capture` member.

`sandbox.verify` defaults to `authored`: shared tasks grade the live agent
container, while separate tasks grade declared artifacts in a new verifier.
This trusted, deterministic first-run example explicitly chooses `in_place`:
the verifier runs in the agent's own container after agent command settlement,
without requiring a Git patch. This is not independent isolation; use shared
grading only when that agent-state exposure is appropriate.
`backend: auto` (the default) and `backend: docker` both use Docker; the CLI
has no host-local execution. `eval run` requires standard `task.toml` packages. Local/Git images carry
unproven provenance, not lock-bound image admission. `sandbox.image_ledger` is refused. Multi-step,
Compose and authored container-healthcheck packages are not supported on this
single-task route. Replace the command and verifier with your actual agent
and grading criteria; keep credentials out of commands and artifacts. See the
[local/Git reference](../reference/eval-cli.md#datasetkind-local-or-git).

## Read the result

The command prints one `aiperf.eval.run-summary/1` JSON summary on stdout (its `scope` is `"single_trial"`). For this
example, `reward` is the scalar `1.0` when verification succeeds; inspect
`verification` too, rather than treating process exit alone as a score.
A missing or malformed reward is not a successful score. This is a verifier
result, not a model-latency report.

The durable evidence is under `task-run/`:

```text
plan.json
trials/command/example_write-result/rep-0/trial-0/
    trial.json
    patch.diff
    verifier/stdout.txt
    verifier/stderr.txt
    artifacts/00-result.txt
```

`plan.json` records the local source and package digests, the effective command
and sandbox settings, with empty endpoint profiles and no model binding.
Its dataset sandbox records image provenance
`built_unproven` (or `operator_override_unproven` for an image
override); `image_ledger_sha256` is absent. Local/Git single trials carry
these digests and labels but **no suite comparability key by design**; they
fabricate no lock or selection identities. Report/compare comparability is a
separate suite-domain contract. The actual pinned `image_id` is in
`trial.json`, not proof of dataset-level solution hygiene.
`trial.json` records `reward`, `verification`, the command termination and
`sandbox.verify: in_place`. Declared artifacts carry `trust: untrusted`: the
agent's file is evidence, not the reward's authority. External runs report
`capture: missing`, `model_metrics: absent`, and `counters: null` (never zero),
with no `records.jsonl` or `trajectory.jsonl`; `eval inspect` is a trajectory
viewer, not a reader for this command-only result. The run plan is Protected
and the trial directory is Sensitive — do not share their raw contents.

Bare `aiperf eval` shows subcommand help without execution.

## A native agent on Harbor dataset tasks

`aiperf eval run eval.yaml` runs AIPerf's own `aiperf-shell-v1` (or
`aiperf-shell-editor-v1`) agent against your endpoint using an existing V1
Harbor lock (`aiperf eval dataset lock`) or V2 acquired-subset lock
(`aiperf eval dataset download`). Set `dataset.kind: harbor`; for V2, the
ordered `tasks` must match the lock's acquired members. Optional preparation
with `aiperf eval images eval.yaml` records immutable task image IDs in
`sandbox.image_ledger`; `aiperf eval eligibility eval.yaml` separately runs
reference solutions and writes `eligibility.json`. Images keep their
published tags/history.
With no ledger, images are built per trial.
The agent works in a Docker container from that image, on the network its task
authors (public for Harbor's SWE-bench tasks); image identity does not certify
that history is answer-free, and public upstream fixes remain fetchable.
Verification defaults to `sandbox.verify: authored`: a shared verifier grades
live agent state; a separate verifier receives only declared artifacts in a
fresh verifier environment. Neither requires Git. Explicit `sandbox.verify: fresh`
uses Git-based patch comparison when the task has no authored separate
verifier. The run directory retains trajectory, request records and trial
and verification evidence; patch fields are present only for patch comparison.
Whole-run/leaderboard comparability is not claimed. See the
[eval CLI reference](../reference/eval-cli.md#datasetkind-harbor) for the
document, the lifecycle and its labels.

Several members, several endpoint profiles (for example two quantizations of
one model) or a `run:` section make the document a **suite**: the eval run plans
one repetition per task × profile × repeat index, interleaved so the arms run
task by task. Each repetition can have multiple trials if retried.
Infrastructure retries reuse independently replayable verifier inputs when
available; shared live-state verification can require rerunning the agent.
`aiperf eval resume <DIR>` continues the journal after interruption, not an
agent conversation. `aiperf eval regrade <DIR>` reruns verification without the
agent; shared runs replay declared artifacts rather than their old live state,
so the grade can differ. `results.jsonl` holds one row per repetition. See the
[suite reference](../reference/eval-cli.md#harbor-suites-aiperf-eval-resume-and-aiperf-eval-regrade).
`aiperf eval report <DIR>` writes a Harbor suite's aggregate report;
`aiperf eval compare <DIR_A> [<DIR_B>]` compares endpoint-profile arms with
explicit comparability and tolerance checks. Local/Git single trials do not
carry the suite comparability key and are outside that report/compare contract.
`eval run` does not consume eligibility verdicts; `eval eligibility` writes
them separately.

## Native client capture evidence

For native `eval run` on supported datasets, client raw capture writes Sensitive
`raw.jsonl` beside the standard records. It is on by default; set
`capture: {raw: false}` (or pass `--no-capture-raw`) to turn it off. Memory and
hot-path overhead are not yet characterized. Request/response credential headers
are redacted, but bodies are not safe to share raw.

`trial.json.client_capture.reconciliation` checks issued/record/raw counts,
UUIDs and completed-call usage without changing score or classification. A
wall-limit cancellation retains its request-only row with
`partial(exchange_incomplete)`; matching counts never imply retained response
bytes. Its typed raw cancellation error carries evidence not reflected in the
ingest-derived cancellation flag/time or metric-settlement end, which remain
unchanged from standard records. The same request retention and raw error
projection apply to `aiperf profile --export-level raw` agent workloads.
Tool-container calls are labelled `impossible` offline or
`not_observed` on public networks, never zero. Writer or reconciliation faults
keep the score and add partial labels. Verify-only/regrade preserve capture;
report, compare and export never read raw bodies. See the
[raw-capture reference](../reference/eval-cli.md#native-client-raw-capture)
for exact fields, privacy and persistence limits.

## Other current modes and what comes later

`aiperf eval run` also accepts pinned Git task packages with `dataset.kind: git`
(local/Git refuses image ledgers). Resumable multi-task Harbor runs use `eval run` suites (above),
including the suite report/compare commands. Local/Git single trials do not
inherit that suite comparability contract. Fresh verification is not a
Harbor-runtime parity claim. Consult the [eval CLI reference](../reference/eval-cli.md)
for the public command and configuration surface.

The following recipes are **not yet runnable end-to-end**:

- [Quantization A/B evaluation](../tutorials/agentic-eval-quantization-ab.md)
  needs a scored, comparable agentic benchmark and a comparison verdict.
- [Agentic trace replay](../tutorials/agentic-trace-replay.md) needs a
  translator-free eval-to-profile trace bridge.

Future work will add trial outcome/denominator policy, scalable suite
collection, comparisons, and replay provenance. Until those contracts land,
use this page for a single package's verifier result, not for claims about
statistical fitness or performance of an agentic workload.
