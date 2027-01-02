<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Eval CLI Reference

`aiperf eval` is a command namespace. With no arguments, or with `--help`,
it prints subcommand help to stdout and exits successfully. It never imports a
task, reads a run configuration, provisions a sandbox, or starts an evaluation.

Choose a command for the operation you want:

| Operation | Command |
|---|---|
| Run an authored evaluation | `aiperf eval run CONFIG [-o DIR]` |
| Run using shortcut flags | `aiperf eval run -d DATASET -m MODEL --url URL` |
| Continue an eval run / re-verify retained grading inputs | `aiperf eval resume DIR` / `aiperf eval regrade DIR` |
| Recover retained direct-run Kubernetes custody | `aiperf eval cleanup CONFIG -o DIR` |
| Prepare Docker images / reference-solution eligibility | `aiperf eval images CONFIG` / `aiperf eval eligibility CONFIG` |
| Publish task images for a Kubernetes run | `aiperf eval images CONFIG --publish-repository REPO --registry-credentials FILE` |
| Lock, acquire, or inspect a dataset | `aiperf eval dataset lock\|acquire\|inspect` |
| Read results | `aiperf eval status\|view\|report\|inspect\|export ...` |
| Compare or replay recorded runs | `aiperf eval compare\|replay\|replay-compare ...` |

All execution options belong to a subcommand. A root-level execution option is a
usage error (exit 2), reported before any input is read or artifact is created.
Recorded-agent replay uses `eval replay`; external agent commands use
`agent.kind: external` in an `eval run` document.

Start with the [single-task guide](../accuracy/agentic-evals.md), then see
[local/Git packages](#datasetkind-local-or-git). Each command's `--help` describes
its own options; `eval run --help` groups input mode, task selection, agent and
endpoint, evaluation policy, preparation/acquisition, output/lifecycle, and
presentation controls.

## `aiperf eval run`

`aiperf eval run <CONFIG> [-o <DIR>]` (default output directory `eval-run`)
accepts `--output` as the long form of `-o` and runs an eval run from a strict `aiperf.eval/1` or `aiperf.eval/2` YAML document
(JSON is accepted too) and writes a fresh run directory. Schema /1 preserves Docker `current_v1`; schema /2 defaults
to `ready_v2` and supports explicit native Kubernetes task Pods. See the
[foreground runtime guide](../accuracy/foreground-eval-runtimes.md) for current
admission limits, exact helper/prepared registry schemas, executable examples,
the `eval images` preparation form and its separate `--publish-repository` publication form, and custody/resume caveats. The Docker-specific examples
below retain their schema /1 behavior; they do not declare schema /2 unsupported. A native single-trial run
admits exactly one `chat`, `responses`, or `messages` endpoint profile
(streaming required); a Harbor
**suite** (below) admits several members and profiles. Native agents take
`agent: { kind: native, preset }`, `limits.model_calls` and
`sampling: { temperature, max_output_tokens }`. Both keys must be authored:
for `chat`, explicit `null` uses the server default and omits that request field.
`responses` requires null agent sampling defaults; provider-specific generation
options are explicit profile `extra` fields. `messages` uses the authored output
cap or its required `max_tokens: 4096` default when null. A numeric
temperature must be finite and non-negative; a numeric output cap must be
positive. For the aiperf-shell presets an omitted
`limits.model_calls` resolves to Harbor's exact 1,000,000-turn default
(the task's wall remains the practical stop; an explicit tighter
cap is honored and disclosed as-run), while the echo preset requires an
explicit count. A single local, Git or Harbor task can instead
run an external command (below): one profile with a keyless model binding, or
**no profiles** for command-only execution. The supported dataset kinds are:

- `dataset.kind: local` or `git` — one ordinary `task.toml` package in Docker,
  with a native aiperf-shell preset or external command; no `run:` section (below).
- `dataset.kind: instruction` with an inline `instruction` and
  `preset: echo` — the Docker-free journey; no `sandbox:` section.
- `dataset.kind: harbor` — members of an **existing**
  `harbor-dataset-lock-v1` or `harbor-dataset-lock-v2` lock under
  `preset: aiperf-shell-v1` or `aiperf-shell-editor-v1`, in a Docker sandbox
  (below). V2 locks contain an acquired subset; the document's ordered `tasks`
  must match that subset. One member, one profile and no `run:` section is a
  single-trial run; anything more is a suite.
- `dataset.kind: openlab` — retained overlay live tasks under native
  `preset: aiperf-shell-v1`, always on the shared eval-run scheduler, even one task and
  one profile. See [Open Lab live tasks](#datasetkind-openlab).

`limits` also accepts `wall_time_seconds`, `command_timeout_seconds` and
`context_tokens` (each finite and positive), plus `max_parallel_tool_calls`
(1–4). The concurrency limit defaults to 1, which is the reference harness's
strictly-sequential command semantics; raising it lets a turn's independent tool
calls run concurrently and makes the run's scores non-comparable to the Harbor
reference, so the value is part of the score-comparability key. Context
projection runs only when
both a context limit and an output cap are authored; otherwise the provider
remains authoritative for context overflow. History is not trimmed by this
projection. A `chat` profile's `use_legacy_max_tokens: true` selects `max_tokens`
instead of the default `max_completion_tokens`, only when a cap is authored;
with a null cap neither spelling is sent. A profile's optional `extra` map carries
endpoint-level body fields, but may not name the envelope keys the agent
session writes itself (`messages`, `tools`, `model`, `stream`,
`stream_options`, `max_tokens`, `max_completion_tokens`, `temperature`) —
validation refuses the duplicate (Responses may explicitly author `extra.temperature`).
Only provider profiles reserve `input`, `store`, and `previous_response_id`;
Responses additionally owns `instructions`, Messages owns `system`, and Chat
permits `extra.store`. Profiles may override `path`; Codex
uses `/responses` under `https://chatgpt.com/backend-api/codex`.
The shortcut spells these options `--endpoint-type chat|responses|messages`,
`--endpoint-path PATH`, and repeatable `--header-env HEADER=ENV`.
Messages additionally accepts `auth_type: bearer` with `bearer_token_env: ENV`
(shortcut `--endpoint-type messages --auth-type bearer --bearer-token-env ENV`).
The host-held token becomes `Authorization: Bearer <token>`; x-api-key is suppressed.
Setting both `api_key_env` and `bearer_token_env` fails closed. Bearer mode requires
both fields above and is Messages-only; `headers_env` still reserves Authorization.
Token values are env-provenance secrets, redacted across captures and diagnostics;
only the environment variable name enters the configuration.
The profile's map key is used as a
run-directory segment, so it must be one safe path component
(`[A-Za-z0-9._-]+`; `.` and `..` refused) — absolute or parent-bearing ids
are rejected at validation. An optional `agent.delegation: { max_depth,
max_live, max_total, child_model_calls }` (every field a positive integer)
enables the echo preset's built-in `delegate` tool (local, Git and Harbor
SWE documents, whose presets have no `delegate`, are refused): the model passes an
`instruction`, and the session runs a child session with that instruction as
its task, at most `max_live` at once, `max_total` per session and `max_depth`
levels below the root. A child requests the root's limits with
`child_model_calls` model calls and is granted the minimum of that request
and what its parent has left; its model calls, tool calls and tokens charge
the parent's limits. Child records interleave into the trial's one
`trajectory.jsonl` under their own `path`, and child requests appear in
`records.jsonl` with `agent_depth` and the parent's correlation id. Unknown fields fail at
parse time, so an authored config never silently runs narrowed.
`dataset.kind: openlab` is supported as described below. Native-client credentials come only
from the profile's `api_key_env` or Messages `bearer_token_env`, plus optional
`headers_env` (header to variable-name map). Values are host-resolved and provenance-redacted in capture, spool, trace,
diagnostic and trajectory persistence with `[REDACTED:env-sourced]` markers;
only reference names enter configuration/plan artifacts. Messages uses x-api-key by default and
anthropic-version:2023-06-01; explicit bearer mode uses Authorization instead
and suppresses x-api-key. Codex additionally uses an
environment-backed chatgpt-account-id header and OpenAI-Beta:responses=experimental.
Listener capture works with custom env headers; redacted persistence is labelled
non-byte-exact and cannot reconstruct the original conversation. Original live
model/history bytes are unchanged. Exact known-secret tool-execution output is
rejected before execution. A custom-command `agent.kind: external` run refuses any profile that
names `api_key_env`, `bearer_token_env` or `headers_env` (below); installed
CLI providers use the separate credential delivery described below.

A typed plan or admission refusal exits `1`, with its diagnostic on stderr and
no result on stdout; pre-effect refusal creates no run directory or sandbox.

The run directory is created fresh (it must not already exist):

```text
DIR/plan.json                                          # the validated plan
DIR/records/<profile>.jsonl                            # standard record rows
DIR/trials/<profile>/<task>/rep-0/trial-0/
    trajectory.jsonl  blobs/  blobs.idx  trial.json  records.jsonl
    raw.jsonl                                           # only with `capture.raw`
DIR/report.json  report.md                             # derived by aiperf eval report (shareable)
```

The command prints one `aiperf.eval.run-summary/1` JSON summary with `scope: "single_trial"` on stdout (run
directory, the agent's recorded stop reason, records written, session retirement
errors) and exits nonzero when the session ends in a harness fault. On a
cancellation during verification the recorded stop is the agent's earlier one
(for example `submitted`) and `verification` is `not_run`, so `stop` alone is
not the run's terminal reason. The summary therefore also carries the run's
recorded `completion` — the same `aiperf.eval.terminal-completion/1` record
`trial.json` holds, present on every route that writes one — so the document
emitted at the moment of interruption distinguishes an interrupted run from a
finished-but-unverifiable one without reading the process exit status.
`plan.json` and
the `records/` roll-up are **Protected** (endpoint URLs, model names, `*_env`
variable names, correlation ids): do not share them raw — share the derived
`report.json` / `report.md` (`aiperf eval report`) or the comparison output
(`aiperf eval compare`) instead. The per-trial directory (including `trajectory.jsonl` and
`blobs/`) is **Sensitive**: it can carry prompts, model outputs, and tool
output, and is never shared raw.

### `dataset.kind: local` or `git`

A local task is a standard package directory containing `task.toml`,
`instruction.md` and `tests/test.sh`, plus `environment/Dockerfile` or a nonempty
root `[environment].docker_image`. The image selector wins even when a Dockerfile
exists; image-only tasks need no environment directory. Relative local paths
resolve against the YAML file's directory.

```yaml
schema: aiperf.eval/1
dataset: { kind: local, path: ./task }
agent:
  kind: external
  command: ['/bin/sh', '-c', 'printf result > /work/result.txt']
sandbox: { verify: in_place }
```

This is the [first-run fixture](../accuracy/agentic-evals.md#yaml-path-run-one-local-task).
To use Git instead, replace only `dataset` with the following block (replace
the illustrative repository, SHA and task path with your own):

```yaml
dataset:
  kind: git
  repository: ./tasks-repo
  revision: 0123456789abcdef0123456789abcdef01234567
  path: tasks/write-result
```

`revision` must be an immutable 40-character lowercase hex commit, never a
branch or tag. `path` is repository-relative, with no absolute or parent
components, and names the task directory or its `task.toml`. A local repository
path resolves against the YAML file; a repository URL is acquired at the exact
commit. Import retains one immutable snapshot for binding and execution;
`plan.json` records the authored source, raw source digest and normalized
package digest, not a fabricated Harbor lock.

These datasets run **one task and one trial**, without `run:` (Harbor-only
suite scheduling). Multi-step, Docker Compose and authored container healthchecks
in either the task or verifier environment are refused before execution.
Native agents use `aiperf-shell-v1` or `aiperf-shell-editor-v1`, one
endpoint profile and the native limits/sampling above. Native and external agents
use `sandbox.workdir`, then the task's authored workdir, otherwise the effective
image's `WORKDIR` (Docker's `/` when unset), matching Harbor. The image is
built/resolved and inspected by immutable ID before the plan is written; bounded
or malformed inspection failures refuse, never a `/work` fallback.
External agents accept:

| Field | Meaning |
|---|---|
| `agent.command` | Optional argv; when absent, uses the package's installed agent command (default `aiperf-task-agent`), which must exist in the image. An authored argv must be non-empty and bounded as in the external-agent section. |
| `agent.model_binding` | Optional. Absent means command-only: omit `endpoint_profiles` (or use an empty map); a dummy profile is **refused**. Present means the keyless binding and exactly one matching profile described below. |
| `sandbox.image` | Optional Docker image override, pinned to its resolved local image ID but labelled `operator_override_unproven`; otherwise use the package's root `docker_image` or build its `environment/` Dockerfile. Package preparation retains the `built_unproven` label; it is not lock-bound image-admission proof. |
| `sandbox.image_ledger` | Refused for local/Git sources: no lock provenance is fabricated. |
| `sandbox.workdir` | Optional absolute normalized container path override; otherwise honor the task or pinned image's default. |
| `sandbox.backend` | `auto` (default), `docker`, or `kubernetes`. `auto` and `docker` both run Docker; `kubernetes` runs task pods with no Docker fallback and requires schema `aiperf.eval/2` plus `sandbox.kubernetes`. `local` host-process execution is refused. |
| `sandbox.verify` | `authored` by default: use the task's shared/live or separate/declared-artifact verifier. Explicit `in_place` uses the agent container and conflicts with an authored separate verifier; explicit `fresh` selects native patch comparison when no separate verifier is authored. |

`image`, `workdir`, and an explicit non-default `backend` are local/Git-only
overrides; they are not accepted for Harbor lock or instruction datasets.
All task trials use provision → agent → freeze → verify → teardown and the
phase-network/verifier-egress rules below. Command-only runs inject no model
binding and have no model metrics or request trajectory. Their trial path
uses `command` instead of a profile id, and task-name `/` becomes `_` (the
fixture is `trials/command/example_write-result/rep-0/trial-0`).

Local/Git plans record the image provenance labels above; `image_ledger_sha256` is entirely **absent**, not null
or a fabricated digest. `trial.json` records the actual pinned `image_id`.
Local/Git single trials carry digest/label metadata but **no suite comparability
key by design**: report/compare belongs to the suite domain. No lock or selection
identity is invented, and an image override remains unproven even
when its local ID is pinned.

**Git-independent grading.** Harbor's shared verifier uses live agent state;
a separate verifier uses declared artifacts. Neither needs Git or a
whole-filesystem snapshot, and the native trial omits nonexistent baseline
and patch fields. Explicit native Fresh patch comparison remains Git-based;
it is not Harbor's default behavior. No filesystem-baseline fallback is needed.

**Explicit weaker verification.** `in_place` is useful for a trusted local
command or package whose verification needs the same environment, but the
agent could modify that environment; it does not establish independent
verification or isolation. (On Harbor lock datasets whose task declares no
separate verifier environment, the same topology is Harbor's own default
SHARED verifier mode; a task setting `environment_mode = "separate"` or
declaring a `[verifier.environment]` without an explicit mode override
resolves SEPARATE in Harbor instead. Neither mode
claims whole-run/leaderboard comparability.) The default is `authored` for
native and provider agents; credential forwarding is still explicit. The verifier's
finite reward, not an agent-declared artifact, is the score authority; raw
trial evidence remains Sensitive.

### Native client raw capture

Native instruction, single-Harbor, Harbor-suite and Open Lab-suite runs can
retain settled model-call exchanges from the built-in client's own transport.
`capture.raw` itself adds no listener or proxy hop and does not change the
route:

```yaml
capture:
  raw: true
```

`raw` defaults to `true` for these native eval routes. Explicit
`false` is a recorded user choice and stays off; this default applies only to
`aiperf eval`. `plan.json` carries authored selection, while actual trial labels establish
retained coverage; a trial without a capture label has no recorded coverage. The knob refuses external agents: their model client runs inside
the task container, off the native client plane. It also refuses
`capture.raw: true` on local/Git
datasets, including native agents. Absent or explicit `false` leaves their raw lane off
and produces no `client_capture` member.

With the lane on, each trial writes `raw.jsonl` beside `records.jsonl`
(create-new and fsynced, with no-follow/owner-only `0600` on Unix; non-Unix
uses ambient filesystem permissions, not a verified private ACL). Eval run
publication is atomic before Verify. Each row is a finalized model call with
a retained exchange: the exact
request body (`payload`, byte-equal to what the endpoint received), request
and response headers (credential headers redacted in both directions), the
status, and every parsed SSE message with its arrival instant (not framing
or transport chunk bytes), joined
to the trajectory and `records.jsonl` by `x_request_id`. The trial's
`trial.json` carries a `client_capture` label naming the artifact's path,
digest, row count and status, and `eval inspect` renders it. The lane sits
off the request route, so a writer fault is labelled `partial` with a typed
reason — the trial keeps its score. A failed directory sync after eval run
publication retains the complete file's rows/digest but labels it
`partial(directory_sync_failed)` rather than claiming durable publication.
Native agent request bytes and redacted authored headers are retained before
dispatch. A mid-flight wall-limit cancellation keeps a request-only raw row,
labelled `partial(exchange_incomplete)`, with no retained status or response
packets. A confirmed cancellation projects a content-free
`RequestCancellationError` with pseudo-code 499; an unabsorbed dispatch fault instead
states that the completed transport exchange is unavailable, without claiming
that the request never reached the wire. Retention alone is not server receipt.
On a request-only row, `start_perf_ns` is the begin-time retention stamp from the
capture clock, before dispatch, not a transport send stamp or proof of wire receipt;
on an absorbed row it is the transport request start.
The shared row's `metadata.was_cancelled`, optional cancellation time and required
`request_end_monotonic_ns` remain metric-ingest-derived, exactly as in
`records.jsonl`: the end is metric settlement, not proof of a complete transport
exchange. In the wall-limit case the metric flag remains false and cancellation
time absent; the raw error carries the richer confirmed-cancellation evidence
while the unchanged standard error is the generic native-transport failure.
The retained `RequestRecord.cancellation_ns` selects that raw error; it is not
itself a published cancellation timestamp. Missing/empty payloads remain
explicitly counted in `rows_skipped` with `payload_missing`.

`client_capture.reconciliation` reports `matched` or `mismatched`, issued
`model_calls`, finalized `records`, published `raw_rows`, `rows_skipped`,
`request_only_rows` and `completed_calls`. Published rows plus explicit skips
must equal records, records must equal issued calls, UUIDs must be unique,
and each completed trajectory call must join exactly once with matching
server-reported prompt/cache/output usage. Absent usage is `usage_unavailable`,
never assumed zero; count clamping is not hidden. `request_only_rows` counts
published rows only (zero on a write failure). Unavailable evidence or a mismatch
adds closed reasons and `partial(reconciliation_mismatch)`, never an
infrastructure verdict. Matched counts do **not** claim complete response
coverage. `in_container_model_calls` is `impossible` for instruction runs
(no container) or a `no-network` task, otherwise `not_observed` on `public`
tasks — never an invented count. The host credential never enters a task
container. These labels never change score, classification or comparability;
report, compare and export do not read `raw.jsonl`, and verify-only/resume
reuse and regrade preserve the original trial label.
`raw.jsonl` is **Sensitive** (prompts, model outputs): it is never shared raw.

Plans preserve the authored endpoint identity and record capture
configuration. Native plan/trial `token_source` is `server_reported`; eval
run plans additionally record optional `timing_comparability_key`, a timing
consistency facet rather than score identity or authentication. It is
recorded-only: report/compare accept it but do not validate it or use it to
gate timing comparisons. Absent provenance is not assigned a default. Both
plan shapes remain readable by report/compare with or without these optional
fields; flat plans omit an unconfigured `capture`.

### `dataset.kind: harbor`

```yaml
schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: swe.lock.json            # an existing harbor-dataset-lock-v1 lock
  repositories: { "https://github.com/org/tasks.git": ./tasks-repo }
  fetch: false                   # true: fetch unmapped URLs at their locked commits
  max_source_bytes: 536870912
  max_source_entries: 100000
  visibility: private            # default; public exposes ids in reports/compare/Harbor export
  tasks: [django__django-11099]  # one member: a single trial; more: a suite
endpoint_profiles:
  m: { urls: ["http://host:8000/v1"], model: org/model, streaming: true }
agent:
  kind: native
  preset: aiperf-shell-v1               # or aiperf-shell-editor-v1
  limits: { model_calls: 250, wall_time_seconds: 3000 }
  sampling: { temperature: 0.7, max_output_tokens: 4096 }
sandbox:
  verify: fresh                  # verifier_egress: authored (the default)
  image_ledger: images.jsonl     # written by `aiperf eval images`
```

Relative `lock`, `repositories` and `image_ledger` paths resolve against the
configuration file's directory. The lock is re-acquired and re-verified exactly as
`aiperf eval dataset acquire` re-verifies it (every locked commit, every
source and package digest); `eval run` never resolves a new lock.

Each trial runs **provision → agent → freeze → verify → teardown**:

- The task image is the member's image from `sandbox.image_ledger` (prepared
  by `aiperf eval images`, below), re-verified against the daemon at every
  trial's Provision — the same immutable image ID — and the trial's containers (the
  fresh verifier's included) are created from that verified ID. A missing
  or changed image is refused with a message naming `aiperf eval images`.
  With no ledger, use the root `docker_image` selector when authored, otherwise
  build from the member's `environment/` directory alone, then pin by image ID.
  Prebuilt images are pulled only after a bounded lookup proves local absence;
  lookup failures refuse. Commands use the authored workdir, otherwise the exact
  image's `WORKDIR` (`/` when unset). Prebuilt environment assets without a
  Dockerfile or Compose definition are uploaded there before baseline capture and
  inherited-image fresh-verifier baseline reproduction. `tests/` and `solution/` never enter the
  ordinary agent's container.
  Literal `[environment]`/`[agent]` environment bindings reach agent commands
  and `[verifier]` ones reach `test.sh`; a secret binding in any phase is
  refused.
- **Networks follow the task's authored Harbor policy.** The agent's
  container runs the task's agent-phase policy and the verifier the
  verifier-phase policy, with Harbor's inheritance (a phase without its own
  `network_mode` takes its environment's; an environment without one is
  `public`). `public` is a plain routable Docker bridge: no proxy variables,
  no trust-store override and no pids limit of its own, so a verifier reaches PyPI and
  the test-time internet directly, as under Harbor. `no-network` is
  `--network none`. A task authoring an `allowlist` phase, or a phase whose
  network differs from its environment's (for example `[agent] network_mode =
  "no-network"` under a public environment), is refused: both need a network
  switch inside one container, which `eval run` does not do, and it neither
  widens nor narrows them. The actual phase networks are recorded as
  `agent_network` / `verifier_network` (`public` or `no-network`) in the
  `sandbox` labels.
- The wall limit is `limits.wall_time_seconds`, else the task's
  `[agent].timeout_sec`; with neither, the trial has no wall deadline.
  Native commands are never deadline-killed
  (as in Harbor): a `bash` call's observation window is
  the model's own `duration` in seconds, absent meaning Harbor's parser default
  of one second, bounded by `limits.command_timeout_seconds` (default 60 s) and
  by a 60 s ceiling — Harbor's `min(parsed_cmd.duration, 60)`
  (`terminus_2.py`). Every other tool takes the session window. A window
  that expires is a non-fatal `running` observation — the command keeps running
  and `bash_poll` observes it. A command still in flight at the wall stop is
  quiesced by the freeze's command settlement (a bounded proven termination;
  the container is kept for the diff). The terminal launcher is the
  exception: an external agent's command and the oracle's `solve.sh` request
  their window the termination reserve (15 s) before the wall or budget
  stop, so a long run ends in a proven exit 124 with the container kept and
  the trial still freezes and verifies.
- Every stop that needs verification (submission, a limit — including the
  wall limit — context overflow, format errors) settles commands and freezes
  its grading inputs. Authored shared/separate grading does not require Git.
  Only explicit Fresh patch comparison freezes a Git diff:
  `git add -A && git diff --cached --binary <base_tree>`, where `base_tree`
  is the work tree as the image provisioned it (snapshotted before the agent
  runs, untracked image files included). Only the agent's change is frozen; a
  no-op is an empty patch. There is no size gate: a patch over
  4 MiB is labelled `oversized` in `trial.json` and verified like any
  other; only the 64 MiB artifact-payload envelope bounds the freeze's
  archive read, failing as infrastructure, never a score.
- `sandbox.verify: authored` is the default. A shared task runs the verifier
  in the agent's container against live state. A task with an authored separate
  verifier runs it in a fresh environment receiving only declared artifacts,
  with its own image/workdir/resource settings. Neither mode requires Git.
  For a task without an authored separate verifier, explicit
  `sandbox.verify: fresh` uses a new container from the same image and requires
  its staged work tree to reproduce `base_tree`; a mismatch is a `verify`
  infrastructure failure. The patch is applied with `git apply --index`,
  falling back to `--3way`, `--reject`, then `patch --batch --fuzz=5 -p1` +
  `git add -A`, each fallback starting from `base_tree`. A patch that cannot be
  applied scores 0. This override is labelled `fresh_verify`, not Harbor harness parity.
  Explicit `sandbox.verify: in_place` uses live agent state (label `in_place`)
  and conflicts with an authored separate verifier. The verifier receives the
  task's tests at verification time and its reward is read from
  `/logs/verifier/reward.json` (else `reward.txt`). No mode by itself establishes
  whole-run/leaderboard comparability.
- `sandbox.verifier_egress` defaults to `authored` (the task's verifier-phase
  policy, above). `none` narrows the verifier to no network (a verifier that
  fetches dependencies then fails: SWE-bench Verified's, which fetch grader
  dependencies from PyPI, score 0); `offline_prewarmed` is also
  no network, plus your assertion that the image already holds every
  verifier dependency (recorded as an **unverified** operator assertion).
  Neither narrows the agent. Authored shared verification and explicit
  `verify: in_place` use the agent's container, which never changes network,
  so a differing verifier network is refused before execution (use
  `verify: fresh`).
- **As-published images.** AIPerf does not mutate Git history at
  runtime and offers no opt-in mutation mode. Preparation builds the authored `environment/`
  unchanged and uses that exact image ID; there are no scrub flags, schemes or
  `history_scrubbed` labels. Dataset-level history hygiene remains the task
  publisher's obligation. This is Harbor-matching image policy, not a guarantee
  that published history contains no answers or that the whole harness is equal.

**Independent verifier environments.** Import selects separate
mode from an authored `[verifier.environment]` unless mode is explicit; image
precedence is that environment's `docker_image`, then `tests/Dockerfile`, then
root-image inheritance. The separate verifier keeps its own resources, workdir
and exact prepared image. Ordered file/directory bundles stream into
private payloads and are restored at their original source paths, independently of the
verifier workdir or host collection destination, rather than applying a patch to a
different image. Host-target overlays, links, service routing, root ownership and
metadata limits of declared artifacts are not fully reproduced. Bundled `/tests/test.sh` is
preserved; in-place verification refuses. Import normalizes an omitted verifier
timeout to 600 seconds and admits independent phase timeouts.

The trial directory adds `patch.diff` and `verifier/{stdout,stderr}.txt`
(both **Sensitive**), and `trial.json` adds `sandbox` (the fidelity
labels), `image_id`, `base_commit` (`HEAD` at provision), `base_tree` (the
provisioned work tree's Git tree, untracked image files included; with
`base_tree` present, `patch` is the diff against it, so files the image left
in the work tree appear in it only if the agent changed them; a document
without `base_tree` has a patch relative to `base_commit`), `patch`, `verification`, `reward`,
`teardown_errors` (environment close failures and failed independent Docker
run-label orphan sweeps; a sweep failure leaves resource absence unproven) and `leaked_environments` (environments the reaper reported
leaked). The
summary on stdout adds `reward` and `verification`. Exit codes: `0` when the
trial reached a terminal (scored or not), `2` on a harness fault, `3` when
a trial stage failed on infrastructure (image build, environment, freeze
or verifier); the run directory holds the evidence in every case.

### `dataset.kind: openlab`

Illustrative configuration; the overlay must contain a runnable plain Harbor
live task with matching verifier binding and `cache_isolation = "disabled"`:

```yaml
schema: aiperf.eval/1
dataset: { kind: openlab, overlay: ./overlay, tasks: [live-agent] }
endpoint_profiles:
  m: { urls: ["http://host:8000/v1"], model: org/model, streaming: true }
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: { model_calls: 100, wall_time_seconds: 240, command_timeout_seconds: 10 }
  sampling: { temperature: 0, max_output_tokens: 4096 }
sandbox: { verify: fresh }
```

`overlay` resolves against the configuration directory; `tasks` names exact
live task ids in authored order. A recording is retained source provenance,
never a command or assistant-response source for the live ToolLoop. The selected
verifier id/path must be `<harbor_package>/tests/test.sh` and its digest must
match the imported verifier. The environment, agent, verifier environment and
verifier phase must all be no-network. Only native `aiperf-shell-v1`, without
delegation, is admitted; `aiperf-shell-editor-v1`, echo and external agents refuse.

The shared eval run scheduler owns journal, trials, retries, resume and regrade.
With no `run:` section, retry `max_trials` defaults to the overlay's
`measurement.maximum_attempts`; an explicit `run:` retains its normal defaults
and its retry ceiling may not exceed the overlay limit. Model-call, command
and history ceilings take the minimum of task controls and configured limits.
An empty action-capability list removes `bash`, leaving submission only. An
admitted shell capability adds `x-aiperf-max-utf8-bytes` to the tool catalog;
the catalog/extension enter the agent digest. The session-open tool validator
checks decoded UTF-8 bytes before dispatch and refuses malformed ceilings before
model effects. Catalogs without the annotation keep their existing validation
behavior. The ordinary preset `maxLength` character ceiling is preserved or narrowed,
never widened; this is distinct from the separate preset/editor size sweep.

Open Lab binding refuses selected replay tasks,
authored `[tasks.live].action_encoder`, `on_budget_exhaustion = "fail"`,
`cache_isolation: fixed_shape_first_message` (use `disabled`) and retry limits
above the immutable overlay cap. Canonical limit stops freeze and verify rather
than declining verification. Unknown descriptor fields and invalid source or
verifier bindings refuse before model/Docker effects.

Both canonical Harbor and Open Lab bindings explicitly refuse `verifier.collect`
hooks (the canonical trial lifecycle does not execute them), and root or separate-verifier
`environment.healthcheck` declarations rather than silently skipping them.
The workdir honors the task's authored path, otherwise the pinned image's
`WORKDIR` (`/` when unset). Image inspection failures refuse rather than assuming
a SWE-specific directory.

Open Lab admits only a single non-Compose package: binding explicitly
refuses task or separate-verifier Compose definitions before registry or ledger
attachment and before Docker, model, or other external effects; the descriptor
pin never flattens a Compose topology into one container.

The descriptor's `environment.image_reference` and `image_digest` jointly select
the agent's exact `repository@digest` image. The reference must include an
explicit registry host and repository path (for example `docker.io/library/alpine`);
short names such as `alpine` refuse before task import and on replay, resume, and
regrade. This deliberate narrowing preserves deterministic identity comparison;
ordinary Harbor retains Docker's familiar-name behavior. The retained Harbor
Dockerfile or prebuilt selector cannot replace the pin. A Separate verifier
without its own environment definition inherits that pin; an independently
defined verifier environment retains its own recipe. For Docker, run
`aiperf eval run` directly:
online acquisition resolves that prebuilt pin with its authored deadline, while
`sandbox.offline_images: true` requires a confirmed daemon-local hit and never
pulls or builds a substitute. Do **not** run `aiperf eval images` for Open Lab;
its Docker ledger cannot prove the descriptor pin, and both ledger preparation
and standalone publication refuse before producing artifacts.

Open Lab currently supports the Docker journey above only. `aiperf.eval/2`
static validation rejects `dataset.kind: openlab` with
`sandbox.backend: kubernetes`; there is no supported Open Lab
`sandbox.kubernetes.prepared_images` or registry-execution journey. Ordinary
Harbor supports both standalone and lazy image publication.

Trial evidence uses the shared Sensitive trajectory, blobs, patch and verifier
layout above. Use `eval inspect` to view it.

### `aiperf eval images` and `aiperf eval eligibility`

```text
aiperf eval images <eval.yaml> [--concurrency N] [--min-free-bytes N] # defaults 4 / 20 GiB
aiperf eval images <eval.yaml> --publish-repository REPO --registry-credentials FILE \
    [--prepared-images prepared-images.json]
aiperf eval eligibility <eval.yaml> [-o eligibility.json]
```

The preparation form and `eval eligibility` read the `eval run` configuration,
re-acquire and re-verify its lock and bind the same members. Both refuse an
explicit Kubernetes placement. `eval images` accepts Harbor configurations only;
Open Lab has no image-preparation, publication, or registry-manifest execution
journey.

The publication form is the one `eval images` invocation that admits a
Kubernetes config. It acquires each selected task image locally, pushes it under
the platform-qualified reference
`REPO:pkg-<first 32 hex of normalized_package_digest>-<os>-<arch>`, and reads the
registry's own platform manifest and config back into the prepared-registry
manifest named by `--prepared-images` (default `prepared-images.json`, resolved
against the config's directory). It is resumable — an already-published
reference is read back rather than re-pushed — and writes the manifest
atomically, only from entries it actually retained. `--registry-credentials`
names a Docker `auths` document; the value is read from the path and never
becomes an argument.

A run can instead publish lazily by authoring
`sandbox.kubernetes.image_publication: {repository, credentials}`, which covers
only the selected tasks the manifest lacks, before the run reads it.

`eval images` prepares the selected members with `--concurrency` independently
owned workers (default 4) in lockstep batches: one straggler can leave other
slots idle until the batch drains; rolling admission is not supported. Colliding
task tags run in separate batches rather than racing or refusing the selection.
Concurrency is explicit and bounded by the selected members, capped at 64
workers as an engineering bound; each admitted worker owns an OS thread,
runtime and Docker CLI processes.
One writer appends/fsyncs strict
`aiperf.eval.image/2` rows in selection order to `sandbox.image_ledger`
(**Protected**: image IDs and private task ids); build completion order is not
ledger order. Reuse re-verifies the immutable image ID against that daemon. A torn final line is repaired under the exclusive writer lock;
other readers refuse it. A second writer waits at most 60 seconds, then refuses
if still busy. Successful rows remain reusable after later failure. Per member:

1. Resolve the task's root `docker_image` when authored, otherwise build its
   `environment/` unchanged; pin the resulting image by ID.
2. Record that same ID as both built and run image, along with OS/architecture,
   uv executable/version/provenance and image size. No Git-history probe,
   excision, committed scrub layer or scrub assertion runs. The strict `/2`
   ledger refuses scrub-provenance records; prepare a new ledger rather
   than reusing an incompatible ledger. Shortcut preparation uses the
   lock-bound `as-published-v1.jsonl` cache.

Before the first task build, a digest-pinned, unprivileged no-network helper
observes the daemon image-store filesystem, server version and storage driver;
this is not CLI-host free space. The same helper then reads a nonce through a
read-only bind of a fresh directory under the trial material root
(`AIPERF_EVAL_MATERIAL_ROOT` or TMPDIR). A daemon that cannot see it, such as
colima's default home-only share or a remote daemon, refuses with
`E-MATERIAL` before any build. A run whose images are all reused skips both
probes, and an invisible root then fails at its first trial. Containerd `overlayfs`/`native` and traditional
overlay/vfs layouts are admitted. Other drivers measure the helper root with a
WARN that the image-store layout is unverified; no host `df` is substituted and
no physical capacity guarantee is claimed. Helper/daemon uname and OCI architecture
aliases (`aarch64`/`arm64`, `x86_64`/`amd64`) compare in one vocabulary.
SWE-bench Verified/x86_64-authored bases build for `linux/amd64`. A Linux amd64
daemon runs them natively. A Linux arm64 daemon (Apple silicon Docker Desktop,
OrbStack or colima, or a Linux arm64 host such as Ampere or Grace) runs them
under its emulation, as Harbor does: the build
passes an explicit `--platform linux/amd64` (never a native-labelled amd64
image), a WARN names the emulated count, and each ledger row records
`emulation: amd64_on_arm64`, which the run plan's environment disclosure (a
single-task plan's `sandbox.emulation`), the summary's `environment` label and
the report's `environment:` caveat repeat; timing is not comparable with native
runs. Reuse refuses a prepared image whose recorded emulation differs from what
the current daemon would do, and the image is prepared again. An arm64 daemon
with no amd64 binfmt handler fails preparation with `exec format error`, and
the failure names how to enable emulation. Any other daemon
refuses with `E-ARCH`. An image override (`sandbox.image`) is resolved as is:
whatever its platform, it runs however Docker can run it, labelled
`amd64_on_arm64` or `<os>/<architecture>_on_<os>/<architecture>` (for
example `linux/386_on_linux/amd64`) whenever its platform differs from the
daemon's, with a WARN; only Docker's own failure to run it fails preparation. Other task packages retain
daemon-native platform admission.
Verified reuse-only preparation needs no storage helper, including offline use.
Preflight observations are reverified before reuse; each cold worker launch probes
actual free space with Docker info/inspection/helper calls. That per-member overhead
is deliberate capacity/race hygiene and should be budgeted by pipeline consumers,
not treated as free or as a throughput claim.

Sizing prefers inspected local bases: a base whose every FROM reference
inspects locally is already resident on the daemon, so only wrapper
allowances plus per-worker scratch count as new allocation (the shared bytes
are never counted against free space). Then labelled caller hints, then an
uncalibrated 7 GiB/member fallback. It adds a 64 MB wrapper allowance plus the 20 GiB watermark. A calibrated sharing hint must bind
the exact unprepared package-digest set. Complete inspected local or caller sizing
is also usable admission evidence. Without complete sizing evidence, standalone
preparation does **not** hard-refuse on a strict no-sharing estimate alone:
when it exceeds free space, emit a labelled WARN and proceed with per-launch actual
space checks. Upfront refusal needs usable sizing evidence that exceeds capacity,
or actual free space below the watermark. This avoids requiring cold selections
of 500 members to be manually split solely because the uncalibrated no-sharing
sum is pessimistic; it can still stop later with E-DISK and retain durable rows.
A fitting calibrated sharing estimate likewise permits strict-bound overruns
with WARN. Neither estimate is measured physical bytes, a quota or a fit guarantee. The default scratch reserve
per active worker is the largest selected unprepared base estimate. Actual
daemon space is rechecked before every worker launch; a fall below watermark
plus in-flight scratch stops admission, drains admitted workers, and preserves
successful ledger rows. E-DISK exits `3` with available space, the launch threshold,
the explicitly batch-scoped no-sharing estimate, and the remaining count after
draining; no fit forecast is claimed. Free daemon storage or reduce `dataset.tasks`
in the eval configuration. No daemon-wide prune runs.

Classified registry 429s use one owner-controlled bounded backoff (three total
executions/member, 120-second cumulative wait). Numeric Retry-After is honored
when exposed by the Docker CLI; real CLI header exposure has not been observed,
so the normal path uses 4/8-second exponential delays. A valid hint that exceeds
the remaining wait budget refuses rather than retrying early. An unparseable
exposed hint (for example an HTTP-date) is treated as exceeding the wait budget
and refuses immediately. No new worker
starts during backoff. Exhaustion exits `3`, preserving successes for reuse and
suggesting registry login/mirror or a smaller selection; auth/unknown failures
are not silently retried as rate limits. Daemon-unreachable/platform/unsupported
probe errors exit `1`. Refusals emit stderr; if settled failures exist, the stdout
summary retains their task names, stages and reasons alongside settled successes
instead of discarding earlier batches. A refusal before any failure emits no
stdout summary. A completed pool emits `aiperf.eval.images/2` with `prepared`, `reused` and
`failed` outcomes and `uv_unproven` counts (reuse included), exit `3` on failure
or `0` otherwise. `skipped` remains in the summary schema for readers but this
pool does not emit it. A `failed` outcome whose classified non-rate-limit build
failure retained provider evidence also carries `diagnostic_file`, the leaf name
of a `<ledger>.failure-diagnostic-<task-digest>.txt` beside the ledger. The file
is staged and synced before a no-replace hard-link publish; on Unix it is
created owner-only (`0600`) and no-follow, and retained-file validation checks
those permissions. Other platforms reject a direct symlink before opening the
retained file, but do not claim an atomic no-follow or owner-only permission
guarantee. The file holds the bounded redacted stderr tail; the evidence content
never enters the shared log or the summary. A write fault on a fresh artifact
omits the name and attempts to remove the pending sibling; any cleanup failure
is reported, and partial bytes are never published as retained evidence. The
ledger is resumable and a failed task is retried on the next run:
the first attempt's retained evidence is never replaced, and a repeat failure
names that same file after verifying it is a nonempty, regular, bounded
no-follow file. The eval-prepare console line names the same leaf
(`aiperf: image preparation evidence: task=…, file=…`) and never its content.

Operator shutdown (SIGINT/SIGTERM/SIGHUP) is owned: the first signal stops new
worker launches, cancels in-flight bounded Docker waits (builds,
storage helper and in-container probes stop their CLI clients promptly rather
than waiting out their stage deadlines), then drains every admitted worker,
whose close removes its containers and sweeps its run label — cleanup itself
is never cancelled. Interrupted members are left unsettled, never recorded as
failures; completed ledger rows stand and a rerun resumes them. The command
exits `3` with E-STOP on stderr; the stdout partial summary appears only when
a settled failure exists (it then also lists settled successes) — a shutdown
with only settled successes emits no summary and loses nothing durable. A
repeated signal is held by the registered handlers while cleanup runs; SIGKILL
remains the force path. On non-unix platforms no cancellation source is
installed and the pool runs to completion.

Protected `*.provenance-<entry-digest>.json` receipts record observed local base
IDs/RepoDigests after build from bounded best-effort literal FROM parsing
(heredocs/continuations and stage aliases are handled; dynamic references are not
inferred). They are not build-input attestations: authored
`:latest` bases remain mutable. Receipts precede ledger append and can be
orphaned after an append failure; consumers join them by ledger digest, never
infer admission from directory presence. Preparation preserves the published task environment; it is not a solution-leak audit. The standalone
`eval images` command has no offline switch.

Task images run as published, including their repository tags and history.
Harbor's dataset review owns solution/history hygiene; AIPerf does not mutate
images to enforce it at runtime. Image pinning and digest-bound preparation
receipts do not certify absence of leaked solutions. Mutable base tags, copies
of source elsewhere in the image, public upstream fixes and model memorization
remain residual risks.

`eval eligibility` runs each member's reference solution once (k = 1) in
place of an agent: the trial's Provision (the ledger image), then
`solution/` installed at `/solution` (as root, made executable) and
`solve.sh` run through the environment's non-catalogued terminal launcher
(`bash_terminal`) as the task user in the workdir — executed as a command
through `bash` when the image provides one (pinned-corpus `solve.sh` files
carry the canary comment on line 1, so their line-2 `#!/bin/bash` is dead;
executing as a command honors a valid shebang and its options through
`execve` and falls back to Bash interpretation on ENOEXEC, while minimal
sh-only images retain POSIX execution), bounded by the Agent
budget less the termination reserve (a timed-out `solve.sh` ends in a
proven exit 124 with the container kept), with its output kept out of the
patch and every record; then the same Freeze and Verify an agent trial
takes. A non-zero or timed-out `solve.sh` is still verified. A member is
`eligible`
when the verifier reports reward 1, `excluded` (`oracle_failed`,
`patch_apply_failed`, `no_solution`; cached documents may also carry
`patch_too_large`, which current execution does not emit) otherwise, or
`infrastructure_failed` when a stage failed on infrastructure (its eligibility
is unknown and the document is incomplete). The task's `[solution].env` is not
applied (binding refuses secrets; literal solution environment is not
carried).

`eligibility.json` (`aiperf.eval.eligibility/3`, **Protected**, key domain
`aiperf:eval-eligibility-key-v3`) is keyed by
the lock digest, the image ledger digest over the members' entries, the
verify mode, the verifier egress, the verifier
path version (`aiperf.eval.verify/1`) and the oracle wall-budget policy.
`oracle_budget` is `"task_authored"` for locked task timeouts or an `override`
object carrying canonical whole `seconds` and fractional `nanoseconds`.
Changed budgets refuse same-output reuse. `/1` and `/2` caches
refuse with guidance to recompute eligibility into a new output path,
preserving existing files; no schema conversion or additional execution
limit is inferred. Cache keys do not certify oracle execution correctness:
matching-key non-infrastructure verdicts are reused even if they contain
false `excluded/oracle_failed` results for canary-prefixed `solve.sh` tasks.
Recompute suspect results with a fresh `-o` path or cache directory; pre-1.0
caches carry no compatibility guarantee. Without a ledger (images built per trial) the key does not bind the
image bytes. A
rerun with the same key reuses every non-infrastructure verdict (its
known-issue label recomputed from the pinned list); a document under another
key is never overwritten. The document is rewritten (private staging file,
then rename) after every judged member; until the last member, `pending`
lists the members not yet judged and `complete` is `false`. A document is
`complete` only when nothing is pending and no member is
`infrastructure_failed`. For the `swebench-verified` dataset, exclusions
are split by the pinned known-issues list
(the `swebench-verified-known-issues` data, from Harbor
`adapters/swebench/README.md` at `bf991e49`, versioned with its producer):
six deterministic oracle failures and one timeout-dependent task (either
verdict accepted); every other exclusion is listed as unexplained. Members
whose image holds an unreviewed uv version are listed (from the attached
ledger images). Stdout is an `aiperf.eval.eligibility.summary/1` summary
(the key digest, counts, `uv_unproven`, `pending`, `complete`); exit `3` when
the document is
incomplete, `0` otherwise. Eligibility verdicts do not narrow the members
`eval run` executes.

### `agent.kind: external`

| Provider shortcut | Default | Contract |
| --- | --- | --- |
| `-a claude-code` / `-a codex` / `-a pi` | native preset or oracle | Installed CLI, one endpoint profile, `fresh` verification by default; no native capture/request flags. |
| `--agent-version VERSION` | reuse a usable installed CLI, otherwise upstream default | Provider-only release pin or channel; channels including `latest` reinstall each trial. |
| `--agent-wall-time-seconds SECONDS` | task agent budget | Agent execution only; setup has its separate fixed 360-second budget. |

**Installed CLI providers.** Set `agent.provider: claude-code|codex|pi` instead of
`command` / `model_binding`, or use `-a claude-code|codex|pi` on the dataset
shortcut. Providers run through the eval run scheduler, require one endpoint
profile, and verify fresh. Unlike the custom-command forms below, providers
accept the profile's explicit credential environment reference and deliver it
to the CLI. Provider shortcuts refuse
`--capture-raw`, `--no-capture-raw` and `--endpoint-path` rather than silently
ignoring native-client options. The CLI itself owns request paths.
**Installed providers have no AIPerf model metrics.** The CLI's model calls
never pass through AIPerf, so a provider trial writes an empty `records.jsonl`
and no `trajectory.jsonl`, and its `trial.json` carries no `model_metrics` or
`capture` member at all — absent, never zero. There is no request latency,
time-to-first-token or inter-token metric to report, and none is reported as
zero. The `capture: missing` / `model_metrics: absent` / `counters: null`
labels belong to the flat custom-command route — both its `trial.json` and its
single-trial summary document, described below — not to a provider
`trial.json`.
`--ae` / `--ve` / `--env-file` task-environment overrides are implemented;
`--ak` / `--agent-kwarg` is admitted only for the native aiperf-shell presets
(above) and stays refused for providers, whose installed CLI builds its own
requests. This does not mean provider credentials stay outside containers.
Use `--agent-version`, not Harbor's `--ak version=…`; use `--api-key-env` or
`--bearer-token-env` for credential variable names.
Configuration documents also refuse provider profile `path` and multiple
`urls`; the installed CLI accepts one base URL. Documents may explicitly state
`capture.raw: false`; shortcut capture switches are refused as inapplicable.

Before the agent runs, setup checks the CLI version, installs missing system
dependencies as root, and installs the CLI as the task's agent user (or image
USER). Claude Code uses npm on apk images and the official bootstrap elsewhere;
Codex uses npm on musl/Alpine and nvm v0.40.2 / Node 22 plus npm on glibc.
`agent.version` (shortcut `--agent-version`) optionally pins a release or selects
a channel, matching Harbor's `version` naming. Without a pin, an existing CLI
with a successful release-shaped version probe is reused; otherwise Harbor's
default installer version is selected. Channels, including explicit `latest`,
run the installer on every trial; only a matching release pin or an unpinned
usable CLI can be reused. Every invocation restores the install PATH
(`~/.local/bin` for Claude, nvm for Codex). Codex writes the endpoint as
`openai_base_url` in a fresh private `$CODEX_HOME/config.toml`; newer CLIs do
not honor `OPENAI_BASE_URL` for that setting. The API-key carrier matches Harbor:
`OPENAI_API_KEY` plus a secrets file containing `{"OPENAI_API_KEY":…}`,
symlinked into `$CODEX_HOME/auth.json`. AIPerf additionally uses an agent-owned
unique mode-0700 directory, a mode-0600 file and host-side JSON escaping;
Harbor uses a fixed directory, default permissions and an unescaped heredoc.
API-key and OAuth modes are mutually exclusive; OAuth supplies its whole
authored `auth.json` instead.
Image-authored Codex config/auth is not overwritten; native config overlays
are not supported. The effective config starts empty, as Harbor's default
does, with the explicit endpoint applied last.
Claude suppresses nonessential traffic and uses a private `CLAUDE_CONFIG_DIR`
with session directories and copied image-authored skills. Generated config
homes disappear with the task container. Output uses the existing bounded,
redacted host transcript rather than a second container `tee` log; native CLI
sessions and resume are not retained. Config initialization failure is
infrastructure, before CLI invocation.

Pi (as in Harbor's `pi.py`) installs with curl plus Harbor's nvm
snippet into `npm install -g --ignore-scripts @earendil-works/pi-coding-agent`
(release pins below 0.74.0 install the `@mariozechner/pi-coding-agent` package), and runs
`pi --print --mode json` against the custom `harbor-endpoint` provider written
to `models.json` in a private agent-owned config directory (`PI_CODING_AGENT_DIR`,
directory 0700, file 0600): the document carries the endpoint's `baseUrl`, the profile's wire
dialect as `api` (`chat` → `openai-completions`, `responses` →
`openai-responses`, `messages` → `anthropic-messages`), the served model id
(Harbor's LiteLLM provider parse splits a recognized `provider/` prefix
through the first `/`; unrecognized prefixes and bare served ids pass
through unchanged), and the credential as the `$OPENAI_API_KEY` *reference*
the CLI resolves — the value enters the container only through the
secret-environment seam. Only `api_key_env` carries it: Pi's custom provider
has no bearer/OAuth carrier (a token would reach the wire as `x-api-key`),
so a profile without `api_key_env` is refused (Pi custom endpoints require
an API-key environment-variable reference). The retained transcript is the
`--mode json` stream filtered of per-token `message_update` deltas, as Harbor
shapes it — buffered through the config directory so the CLI's own exit
status terminates the command; a hard-killed trial keeps no filtered
stdout. Pi writes its session logs to a private `--session-dir`. Task-declared
MCP servers enable the `pi-mcp-adapter` extension, and image-authored skills are
copied into the agent's skills directory when present.

Setup has a separate 360-second budget and runs on the task's authored agent
network, **never** an implicit public installation network. Offline tasks need
an already usable CLI or installation fails. `trial.json.provider_setup`
records the requested and observed `installed_version`, ordered setup commands,
exec users, network lease, bounded output tails (8 KiB per stream per command,
with an explicit truncation flag), runtime/cleanup error categories, duration
and failure. The image remains the as-published base; CLI/dependency installs
mutate only the agent container.
Floating installer releases are not pinned artifacts or a comparability claim.
Observed versions remain per-trial provenance, not an automatic cross-trial
comparability check. Infrastructure retries start fresh containers, so setup
may repeat; `--agent-wall-time-seconds` does not extend setup's fixed budget.

For a first run, allow minutes for package installation and ensure the task's
authored network can reach the package hosts. Stock-image install/probe smokes
measured about 3.1–3.5 minutes on Debian/glibc and about 8–16 seconds on Alpine,
with a 313-second Debian Claude observation; slow mirrors can approach
the fixed 360-second budget. These smoke walls include Docker lifecycle, not
full SWE-bench/Ubuntu trial setup.
This non-executing example uses an illustrative model/URL; replace them and
choose a real credential variable before dropping `--print-config`:

```sh
aiperf eval run -d swebench-verified -a codex -m example/model \
  --url http://model.example/v1 --api-key-env MODEL_API_KEY \
  --agent-version 0.118.0 --print-config
```

For Claude Code, use `-a claude-code` and a Claude release pin instead. No live
SWE-bench image/model run is implied by this configuration example.

Failed setup, a missing/unprobeable CLI after installation, and a command exit
127 are retryable **infrastructure**, with no selected reward, no scored zero,
and no frozen patch. The eval run's normal infrastructure retry policy applies.
Exit 126 (not executable) is also infrastructure. This provider-only policy
uses the exit code, not an error-message heuristic: it also classifies a CLI's
own exit 126/127 as infrastructure because launcher and internal failures
cannot be distinguished. Other nonzero exits retain ordinary verification
behavior; custom authored commands keep their existing exit policy.

A single local, Git or Harbor trial can run an external command instead of a
native preset. Without `model_binding`, it is command-only and requires **no
endpoint profiles** (above). With a binding (for example Inspect's
`terminal_v1` driver), the model endpoint must be **genuinely keyless**:
AIPerf never gives the agent a credential. The following rules describe this
keyless-bound form; omitting the command uses the installed package command.

```yaml
schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: swe.lock.json
  max_source_bytes: 536870912
  max_source_entries: 100000
  tasks: [django__django-11099]          # exactly one member
endpoint_profiles:
  keyless: { urls: ["http://keyless-model.example/v1"], model: org/model, streaming: true }
agent:
  kind: external
  command: ["python3", "/opt/agent/run.py"]   # one argv, run inside the task container
  model_binding: keyless.toml                 # the versioned keyless binding file
  limits: { wall_time_seconds: 3000 }         # else the task's [agent].timeout_sec
sandbox: { verify: fresh, image_ledger: images.jsonl }  # the verifier keeps the task's authored network
```

`keyless.toml` is the versioned binding file (the URL is illustrative):

```toml
version = 1
[external_driver_binding]
base_url = "http://keyless-model.example/v1"
```

Rules, each refused before Docker:

- **No keys.** A profile naming `api_key_env` is refused at validation,
  before the variable is read; the message names the profile only.
- The binding file (relative to the configuration file) must be a keyless
  `[external_driver_binding]` of version 1 with an HTTP(S) URL free of
  userinfo, query and fragment, and the profile's single URL must equal its
  `base_url`. A binding-level `sidecar_image` field is unknown and refused at
  parse.
- The member must declare public environment and agent networks and must not
  author `OPENAI_BASE_URL` or `OPENAI_API_KEY`.
- The profile's `model` is the operator's label for the arm, recorded in
  `plan.json` and neither passed to nor enforced on the agent; its `extra`
  and `concurrency` are refused (the agent builds its own requests).
- For `dataset.kind: harbor`, external and native agents use the same
  as-published prepared-image identity. With no ledger the image is built per
  trial; local/Git sources refuse `image_ledger` rather than inventing lock
  provenance. Runtime history mutation has no configuration surface.
- `command` holds 1..=256 non-empty arguments, at most 64 KiB once encoded
  as the shell command it runs as (each argument single-quoted). The native
  runner's fields (`preset`, `sampling`, `delegation`,
  `limits.model_calls`/`command_timeout_seconds`/`context_tokens`) are
  refused, as is a suite (more than one member or profile, or `run:`).
  Verification follows the task's authored shared/separate topology by default,
  including third-party provider agents. Shared grading inherits agent state;
  it is not an independent verifier.

The trial runs the same provision → agent → freeze → verify lifecycle. The
command runs once in the agent container, in the task workdir as the task's
agent user, on the task's authored agent network (which the binding requires
to be public) with `OPENAI_BASE_URL` set to the
binding's URL. AIPerf adds no credential or host variable (only the fixed
non-interactive command variables `PAGER`, `MANPAGER`, `PIP_PROGRESS_BAR`
and `TQDM_DISABLE`). Command-only runs add no model URL and do not impose the
keyless binding's public-network admission; they follow the task's authored
networks. Their verifier follows authored shared/separate policy by default,
with explicit `in_place` or `fresh` overrides as labelled above. The Docker CLI does copy any `proxies` from the
operator's Docker client configuration (`~/.docker/config.json`) into every
container it creates, so do not configure credential-bearing Docker client
proxies on a host that runs external agents. Custom-command exits are verified
(the exit code is recorded); installed-provider exit 126 or 127 is
infrastructure, never graded. Reaching the wall limit is a verified wall stop.
The command's output is discarded. For the
keyless-bound form, an independent verifier does not receive `OPENAI_BASE_URL`;
shared verification inherits the agent environment, as in Harbor. The selected
verifier network must be compatible with that topology; an impossible shared
network change is refused before execution.

AIPerf does not see the agent's model calls: there is no `records.jsonl` or
`trajectory.jsonl`, and `trial.json` and the summary state
`agent_kind: external`, `capture: missing` and `model_metrics: absent` (with
`counters: null` — absent, never zero). The task's declared artifacts (for
example an agent's own score or eval log) are retained as streamed, file-backed
bundles with strict inventories and index-derived payload paths, labelled
`trust: untrusted`. Separate verification consumes sealed artifact data at its original
source paths; shared-image verification consumes the frozen patch. In either
case, only the verifier authors the reward. Links, service routing and
host-target overlay behavior of declared artifacts are not fully reproduced. The
keyless-bound agent's network is public: it can reach any host the Docker
network reaches, with no egress allowlist or request attribution.

### Live progress and the dashboard

`aiperf eval run`, `aiperf eval resume`, and `aiperf eval regrade` accept
`--ui dashboard|simple|none` (alias `--ui-type`, the same spellings as
`aiperf profile`) and `-q/--quiet` (the same as `--ui none`), in CONFIG and
shortcut modes alike. Without either flag the dashboard is used when stdout is
a terminal and `simple` otherwise. `simple` redraws one stderr status line on a
terminal and prints periodic lines elsewhere; `none` prints only the final
summary. None of them changes what runs, what is journaled, the stdout run-summary
JSON, or the exit status. For shortcut runs the selected UI starts before
dataset resolution and source acquisition — the Resolve/Sources phases and
per-package acquisition counts (a bounded 16-way package fetch) render live
instead of a silent download — and `eval resume` presents its source
re-verification the same way.

`--ui dashboard` shows an eval run on a full-screen live view: preparation
steps and image progress, every executing trial with its stage, time in
stage, wall-budget use, model calls and tokens, a repetition map of the whole
run, outcome, reward and stop-reason distributions, completions over time,
finished trials, per-profile pass rates for A/B runs, and the logs. Keys: `1` overview,
`2`–`7` maximize a panel, `l` hide logs, `c` copy logs, `ctrl+s` save an SVG
screenshot to `<run-dir>.screenshots/` (printed on exit), `ctrl+c` cancel. The
first `ctrl+c` cancels like SIGINT (live trials retire their containers and
the run stays resumable); a second stops at once and may leave labelled
containers for the next run's sweep. Without an interactive stdout it falls back
to `simple` (warning when `--ui dashboard` was given). Warnings shown in the log pane are printed again once the
screen closes, followed by the summary and, for an unfinished eval run, the
recovery line: the resume command for a run interrupted before its journal
closed, or — for a run that closed incomplete — the guidance to start a new
run, because `eval resume` only re-assembles and re-reports a closed journal
(more than 100 warnings are counted, not printed). A single-task
(non-suite) run prints its summary only.

### Harbor suites, `aiperf eval resume` and `aiperf eval regrade`

A `dataset.kind: harbor` document with several `tasks`, several
`endpoint_profiles` (the arms of an A/B comparison), or a `run:` section runs
as a **suite**: every (task, profile, repetition) trial, journaled so an
interrupted run resumes where it stopped.

```yaml
dataset:
  kind: harbor
  lock: swe.lock.json
  max_source_bytes: 536870912
  max_source_entries: 100000
  tasks: [django__django-11099, astropy__astropy-12907]   # at least one; no count ceiling
endpoint_profiles:
  bf16: { urls: ["http://host-a:8000/v1"], model: org/model, streaming: true, concurrency: 8 }
  fp8:  { urls: ["http://host-b:8000/v1"], model: org/model, streaming: true }
run:
  repetitions: 3          # positive, default 1
  order: interleaved      # the only order
  seed: 20261002          # seeds the task shuffle, default 0
  retry: { max_trials: 3, model_call_max_attempts: 3 }    # whole trials / physical tries
  concurrency: { trials: auto, verifiers: auto, docker_ops: 8 }
```

`tasks` must name at least one member and has no policy count ceiling. An eval
run's trial count (tasks × profiles × repetitions) is refused only when it is
not representable on the host (a checked-multiplication overflow), before
anything is read or created. A
profile's `concurrency` caps its concurrent agent sessions. Trials run in the
order *(repetition, seeded task shuffle, profile)*, so the arms of a
comparison run task by task. Unlike upstream Harbor's trial-major strict
dataset order, the seeded shuffle decorrelates dataset position from
time-varying endpoint conditions (rate limits, cache warmth) under per-profile
concurrency caps, and stays deterministic across resume. `trials: auto` is
`min(⌊0.75 × cores⌋, 24, ⌊memory / 4 GiB⌋)` concurrent trials (at least 1).
This automatic resource ceiling does not override an explicit fixed trials
setting; `verifiers: auto` matches the resolved trials pool. Each trial runs the same provision → agent →
freeze → verify lifecycle as a single run.

**Same-conversation retries.** Native model calls use
`run.retry.model_call_max_attempts`: a positive u32 number of physical tries,
including the first (default 3). Zero, negative, fractional, null and unknown
values are refused; no unbounded mode exists. Transient 429/5xx and pre-content
transport failures may retry within that finite bound and the task wall; auth,
context, output-length and malformed-output failures do not. Each try retains
its standard record and optional top-level `retry_of` link, without spending
another logical model call or rerunning the trial. Backoff is seeded from
`run.seed` and the task/call, and observes cancellation and Retry-After.

Native `aiperf profile` differs deliberately: a failed agent call fails promptly
unless its Config v2 block explicitly authors
`benchmark.agent.retry: { max_attempts: N }` (positive u32; the same strict
refusals). Absence means one physical try. Profile jitter uses `randomSeed`
(zero when absent).

**Whole-trial retries.** `run.retry.max_trials` is separate (default 3;
positive-only validation, no policy ceiling). A trial that fails on infrastructure (image build,
environment, container loss, verifier fault) is retried while
`retry.max_trials` lasts. A verifier fault with sealed independent artifact
inputs or an explicit Fresh patch reruns **Verify only**. Authored-shared and
explicit `in_place` grades depend on the lost live environment, so transient
recovery reruns the whole trial. Explicit regrade is separate: it consumes
retained declared artifacts rather than recovering that live state.
A transient endpoint failure (unavailable, rate limit exhausted, malformed
response) reruns the trial. An `auth` or `model_not_found` failure before a
profile served any session aborts that profile; its remaining trials are
`not_run`. One failing trial never stops the others. After repeated
infrastructure or transient endpoint failures (5 in 60 s) the eval run pauses new trials — running
ones finish — until the Docker daemon answers and every endpoint accepts a
connection again.

**Run directory.**

```text
DIR/plan.json                Protected  the materialized plan (absolute dataset paths)
DIR/journal.jsonl            Protected  the append-only, fsynced eval run journal
DIR/journal.<n>.jsonl        Protected  regrade generation n
DIR/results.jsonl            Protected  one row per repetition: status, classification, reward, stop, optional environment
DIR/records/<profile>.jsonl  Protected  every finished trial's records, journal order
DIR/logs/aiperf.log          Protected  the run log (owner-only; paths, stage outcomes, fatal error text; levels per `AIPERF_LOG`)
DIR/trials/<profile>/<task>/rep-<r>/trial-<i>/   Sensitive
    trajectory.jsonl blobs/ blobs.idx records.jsonl patch.diff trial.json
    verify-<g>/{verification.json, stdout.txt, stderr.txt, blobs/, blobs.idx}
DIR/report.json  report.md    Shareable   derived by aiperf eval report
```

The command prints one `aiperf.eval.run-summary/1` summary with `scope: "multi_trial"` (run directory,
generation, `complete`, per-classification counts, the `results.jsonl`
SHA-256 and an optional per-task `environment` map) and exits `0` when every
trial reached a non-infrastructure terminal and no session retirement fault was recorded, `3` when any trial
ended on infrastructure or was not run or a session retirement fault was
recorded (`complete: false`), and `2` on a harness fault.

Plans record each task's effective `network`, optional differing
`verifier_network`, and `unenforced_requests` (authored storage MiB and
build/startup timeout seconds). The authored build timeout is the one
recorded request that is also enforced: on a task without
`environment/docker-compose.yaml` it bounds the image build (and prebuilt
image acquisition), defaulting to Harbor's 600 seconds
when unauthored; a Compose task carries it in
its project plan. It is not Harbor's whole environment-start
umbrella: container open and environment upload
keep their own bounded budgets, so the total environment start can exceed
the authored value by at most those separately bounded phases. Each results
row's optional `environment`
contains that task's label. Resume/regrade preserve these labels;
plans without them remain unrecorded. Reports aggregate labels into id-free
environment caveats: recorded-only requests are marked `recorded, not
enforced`, the enforced build deadline says so, and an absent label is
explicitly unrecorded rather than an enforcement claim. Eval run warnings
before provisioning are grouped by
distinct advisory-requesting label with a `task_count`, including on
resume/regrade. Disclosure does not change score or timing comparability keys.

**`aiperf eval resume <DIR>`** continues an interrupted eval run (a crash, a
kill, a lost host). It re-binds the plan's lock and members and refuses when
the plan, the lock, a member package, the preset or the AIPerf version no
longer match the journal. Containers of the interrupted process are swept by
run label (a sweep failure is warned about and may leave labelled
containers; the close-time reaper and the closing sweep are the backstop); finished trials are kept; a trial that had frozen its
patch reruns Verify only; any other in-flight trial reruns as the trial's
next trial. Resuming a closed run changes nothing. A run directory takes
one process at a time: `eval run`, `eval resume` and `eval regrade` each hold
an exclusive lock on it for their whole pass, and a second one is refused
with "another aiperf process holds the run directory" — do not resume a run
whose process is still alive.

Re-binding restores the run's recorded image policies rather than relaxing
them. `sandbox.offline_images: true` — authored directly in the document or
stamped explicitly by a shortcut `--offline` run — is the run's offline image
policy: a fresh run binds it and a resume or regrade restores it, so every
bound member's image acquisition is daemon-local only, and a confirmed miss
is an offline-labeled refusal, never a network attempt. `dataset.fetch` is
the source-acquisition policy and defaults to false, so it never implies an
image policy: a document that authored no `offline_images` runs and resumes
with ordinary online image acquisition. A per-trial run
(whose plan records no `sandbox.image_ledger`) keeps its lazy deferral:
deferred image-default workdirs are observed from each trial's provisioned
image instead of being resolved when the eval run binds — the fresh bind and a
re-bind agree, so a member with no remaining trials does no image work at
all; only the non-deferrable
preparations (a Compose topology's unauthored workdir, an unprepared separate
verifier) are resolved, exactly as the original planning resolved them.
A run with a recorded ledger keeps its eager behavior: the
ledger's prepared images attach and their workdirs resolve up front.

**`aiperf eval regrade <DIR>`** verifies retained declared artifacts or explicit
Fresh patches in new task environments, into a new journal generation, without
rerunning agents or editing earlier generations. Shared/live and `in_place`
runs replay their sealed declared artifacts, not the old agent environment;
the grade can differ. A run must be closed. Patch comparison still requires
its provision-time baseline; artifact grading does not require Git.

### `aiperf eval dataset list|info|download`

Native Hub discovery and explicit download need no local Git checkout:

```text
aiperf eval dataset list
aiperf eval dataset info swebenchpro@1.0
aiperf eval dataset download swebench-verified@1.0 -l 1 -o ./selected-tasks
aiperf eval dataset download cais/swebenchpro@latest -l 1 --offline
```

`info` resolves metadata without fetching task archives. `download` acquires only
the selected members, verifies content and prints the immutable cached lock path.
Use `-i`/`-x` for task-name globs, `-l` for first-N, or `--sample` for deterministic
metadata-derived sampling. `--cache-dir` selects the eval cache root. `--offline`
requires the exact selector's validated metadata and all selected source content
already cached; it never substitutes a built-in release or contacts the registry.
`-o` atomically exports `dataset.lock.json`, ordinal-keyed `tasks/`, and verified
dataset-level `files/` into a new directory without overwriting anything. File-only
datasets can be downloaded; they do not constitute a runnable task selection.

V2 Git downloads hydrate LFS before computing content identities when the pinned
repository's regular root `.gitattributes` enables LFS. Native basic transfers use
no Hub credentials or Git credential/config helpers. Online unavailable or
auth-required objects warn `LFS download incomplete; pointer bytes retained`;
the lock binds actual bytes, not a persisted hydration attestation. Offline reuse
requires hydrated objects unless an existing lock exactly proves the raw pointer
representation; hydrated locks cannot downgrade. Authenticated Hub package
archives are a separate path.

Direct execution uses the same native preparation and eval run pipeline:

```text
aiperf eval run -d swebench-verified@1.0 -l 1 -a oracle
aiperf eval run -d cais/swebenchpro@latest -l 1 -m MODEL --url ENDPOINT
```

Harbor's other selection and agent-option spellings map onto the shortcut:

| Shortcut | Default | Contract |
| --- | --- | --- |
| `-t ORG/NAME[@REF]` / `--task` | none | Sugar for `-d ORG/NAME[@REF] -i ORG/NAME`: the Hub task runs from the dataset of the same coordinate, at `latest` without `@REF`. When the task's org is not a dataset name the mapping does not resolve — the error says so; use `-d DATASET -i NAME` to select from a named dataset. Conflicts with `-d`, `--dataset-lock`, `--registry-path`, `-p`, `-i` and `-x`; `-l`/`--sample` are refused (one exact task takes no selection window). |
| `-p PATH` / `--path` | none | A local task directory (Harbor's `TaskModel.is_valid_dir`: `task.toml`, `environment/`, a parseable manifest, and the instruction layout), or a directory of task directories whose invalid entries are **skipped with a named warning** (Harbor drops them silently). A directory of tasks takes `-i`/`-x`/`-l` over directory names and must narrow to exactly one task: `dataset.kind: local` runs one trial, so suite/pool/retry/seed/multiplier, sampling (`--sample`), preparation (`--prepare-only`, `--eager-images`), `--export`, `--job-name` and oracle (`-a oracle`) controls are refused, as are `--offline`, `--cache-dir` and `--allow-full-tree` — a local task has no Hub acquisition to take offline and no eval cache to relocate. The synthesized document records the absolute task path and runs directly through the single-trial document pipeline (`aiperf eval run <file>` semantics): the run creates a fresh job directory (`-o`, or `jobs/<timestamp>`) and records the synthesized document as its `eval.yaml`. `--print-config` emits the document without running it. |
| `--ak KEY=VALUE` / `--agent-kwarg` | server/agent defaults | Harbor's agent-kwarg carrier, admitted for the native aiperf-shell presets only. Repeatable, last definition wins. Supported keys map onto the typed fields of their dedicated flags: `temperature` (`--temperature`), `max_output_tokens` (`--max-output-tokens`), `model_calls` (`--model-calls`), `command_timeout_seconds` (`--command-timeout-seconds`), `context_tokens` (`--context-tokens`), `enable_summarize` (`--enable-summarize`), `proactive_summarization_threshold` (`--proactive-summarization-threshold`), `max_parallel_tool_calls` (`--max-parallel-tool-calls`). An unknown key (including Harbor's `reasoning_effort`, which has no aiperf.eval field) is refused with the supported list; pairing a key with its dedicated flag conflicts rather than silently winning; no value ever passes through to a container environment or argv. |

Named jobs resume from their persisted lock/configuration before any mutable Hub
lookup. A supplied V2 lock can select only members already acquired into that
lock; filtering produces a new immutable acquired-subset identity. V1 locks keep
their original full-release acquisition and selection identities.

Before any image work, a shortcut model run sends one **non-scored endpoint
preflight** (skipped for `--prepare-only`, resumes, oracle runs and installed
CLI providers): a models listing (Chat Completions only), then one tool-calling
request bounded to 60 s per exchange with a 30 s read-idle stall bound and a
whole-probe backstop, capped at 256 output tokens for Chat and Messages; no
tool is executed and the probe never counts toward the score. Harbor has no
endpoint gate — it runs and lets trials fail — so preflight hard-refuses only
what cannot produce a valid run: credential failures (HTTP 401/403), transport
failures (an unreachable endpoint, a per-request deadline, or a stalled
stream), and the inference probe's own failures (a non-200 inference response,
or a body that cannot be interpreted as the dialect's stream). Checks a gateway
can legitimately weaken are **labelled warnings, not refusals**: a models
listing that errors, is unreadable, or omits the requested model (gateways may
filter or paginate listings), and a streaming response without an SSE content
type whose body still carries a valid stream. Warnings are logged once with
their reasons and recorded in the Protected `preflight.json` beside the plan;
scored execution is unchanged. A hard refusal writes Protected diagnostics to
`<cache>/preflight-failures/<pid>-<ordinal>/`, prints their path on stderr, and creates
no job.

Shortcut image preparation follows Harbor: by default there is no up-front
images phase — each trial builds or pulls its task's image when the trial
starts (bounded by the `--docker-ops` pool, and by the task's
`[environment].build_timeout_sec` as the build/pull deadline — Harbor's
default 600 seconds when unauthored), and the trial pins the daemon
image ID it actually observed in its own record. Workdir resolution is
deferred the same way, Harbor-style (`environments/base.py` observes `pwd` in
the started environment, floored at `/`): the eval run plan claims no workdir for
a task whose workdir is not authored, and each trial observes the exact
provisioned image's configured `WORKDIR` when the image is ready, records that
observation in the trial's evidence, and runs the agent and a shared
verifier in it. Only two preparations still run before the eval run in this mode:
a Compose topology whose workdir is not authored (its images build inside the
admitted task open, so there is no provisioned image to inspect first) and an
unprepared separate verifier (its image must be pinned and its workdir
resolved before the trial admits it). Those images build or pull up front —
concurrently, bounded by `--docker-ops` (`--image-concurrency` for the oracle
reference sweep) — and the trials then reuse the observed image identity
instead of rebuilding. `--eager-images` opts into the up-front bulk phase: the
`eval images` pool (tuned by `--image-concurrency` and `--min-free-bytes`,
which apply only to that phase) prepares every selected image and pins
lock-bound ledger receipts before any scoring. `--prepare-only` always
prepares eagerly — preparation is its whole purpose — and package external
direct execution (`-a external`) does too, because its executors bind recorded
prepared-image identity. A per-trial run authors no `sandbox.image_ledger`,
so its plan and report claim no pinned prepared-image identity; instead the
synthesized document records the effective source-cache root as
`sandbox.source_cache`, and resume/regrade rebind locked sources from that
recorded root rather than the environment default cache. A YAML document that
authors no `sandbox.image_ledger` runs lazily the same way: the fresh bind
defers image-default workdirs to trial time and resolves only the
non-deferrable preparations up front. Resume and regrade
preserve the deferral: rebinding does not resolve
deferred workdirs up front, so members with no remaining trials do no image
work. Conversely, an authored `sandbox.image_ledger` in a YAML document
remains an explicit pinning promise: prepared images are attached, and a
missing or incomplete ledger fails rather than silently rebuilding.

`--offline` binds onto every bound task, so the per-trial path honors it
too: a lazy offline run never reaches the network for images. An authored
prebuilt image resolves only from the local Docker daemon (never a pull), and
a per-trial build never runs — the task's content-addressed tag must already
name a local image of the required platform, which is reused and pinned; a
confirmed miss fails that trial as an offline-labeled infrastructure failure
(retried per `run.retry.max_trials`), never as a network attempt, and the
deferred workdir observation reads that local image's configuration. A
separate verifier's Compose preparation has no daemon-local reuse channel and
is refused offline. Because the pre-planning Compose-workdir/verifier
preparation above needs the same images, an offline run of tasks with
Compose-topology unauthored workdirs or unprepared separate verifiers fails
there, before the job is created, with the same offline-labeled refusal —
prepare those images while online first (an online run or `aiperf eval
images`). With `--eager-images`, `--offline` keeps the pool's stricter
whole-job guarantee: any selected image not already verified in the ledger
refuses the run before the job is created. The recorded
`sandbox.offline_images: true` is the run's saved offline image policy:
`eval resume` and `eval regrade` restore it onto every rebound member, so
resuming an offline run never relaxes image acquisition back online. A YAML
document may also author `sandbox.offline_images: true` directly — a fresh
document run binds the same daemon-local guarantee, so a configuration
printed under `--offline` keeps its offline image posture when run as a
document.

### `aiperf eval dataset lock|acquire|inspect`

Pinned Harbor dataset releases are locked, re-acquired and inspected with
`aiperf eval dataset`. None of these commands provisions a sandbox or runs a
task; locked members run through `aiperf eval run` (`dataset.kind: harbor`).
Each prints one JSON summary on stdout.

```text
aiperf eval dataset lock --harbor-dataset NAME[@VERSION] \
    --registry-repository <local Git registry> --registry-url <provenance URL> \
    --registry-revision <full lowercase commit> \
    (--repository URL=PATH ... | --fetch) [--max-source-bytes N] [--max-source-entries N] \
    -o <new lock>
aiperf eval dataset lock --metadata-only --harbor-dataset NAME[@VERSION] --registry-* -o <new lock>
aiperf eval dataset acquire --lock <lock> (--repository URL=PATH ... | --fetch) \
    [--max-source-bytes N] [--max-source-entries N] [--output <new private directory>]
aiperf eval dataset inspect --lock <lock> [--artifact <staged directory> | --task NAME ... [--sample N]]
```

For a Hub-produced V2 lock, `inspect` reports the stored acquired selection,
not every resolved member; selection previews stay within acquired ordinals.
`acquire --fetch --offline` re-verifies that exact selection from cached immutable
sources without refreshing Hub membership. Its `--output` export retains original
ordinal directories, `dataset.lock.json` and declared dataset files; `inspect
--artifact` revalidates those bytes and normalized receipts without network access.
V1 Git-authored locks and source-only artifacts behave as described below.

- **`lock`** reads `registry.json` at the exact registry commit of a local
  Git checkout (never a branch or tag) and resolves `NAME@VERSION` (a bare
  `NAME` resolves as Harbor does: `head`, else the greatest PEP 440 version).
  It acquires every member at its locked commit — from the exact
  `--repository URL=PATH` mappings, or, only with `--fetch`, over HTTPS into
  private repositories — normalizes each package, and publishes a
  `harbor-dataset-lock-v1` **executable lock** carrying every member's
  source and package digests. `--metadata-only` publishes the
  `harbor-dataset-metadata-lock-v1` release metadata alone and acquires
  nothing. The source budgets cover every member and must be positive; there is
  no policy ceiling (the shortcut default is the host maximum). The output must
  not exist: a lock is never replaced.
- **`acquire`** re-acquires every locked source at its exact commit. For an
  executable lock it re-normalizes each member and refuses any changed source
  or package digest (`eval run` performs the same re-verification). With
  `--output DIR` it instead copies each member's raw source tree into a new
  private directory with a `harbor-dataset-source-receipt-v1` receipt,
  without parsing any task file; staged from an executable lock, each tree
  must reproduce the locked source digest. Nothing is published on failure,
  and an existing directory is never replaced.
- **`inspect`** validates a lock offline, without Git. For an executable
  lock it also prints the selection `--task` (exact names, any order) and
  `--sample` (a lock-seeded sample) would bind, in upstream order (every
  member by default). `--artifact` revalidates a staged source directory
  against the lock.

## `aiperf eval status`

`aiperf eval status <DIR> [--format text|json]` reads an eval run directory's
`plan.json` and journal generations without locking or modifying them. Text is
the default; JSON carries `schema_version: "aiperf.eval.status/1"`, `generation`,
`last_seq`, `ignored_partial_tail`, and `progress`. Progress includes `counts`
(`repetitions`, `scored`, `passed`, `excluded`, `unscored`, `infrastructure_failed`,
`harness_fault`, `not_run`), plus `pending_repetitions`, `active_trials`,
`finished_repetitions`, `retry_trials`, and `complete` (`null` until a durable
close). Every `counts` field is per **trial** (repetition): `passed` counts
scored trials whose binary reward is 1.0, not the per-task `passed` count
`aiperf eval report` prints, so the two commands report different numbers for
one run and neither is wrong. Retained outcomes from earlier regrade generations are included in
`counts`; `retry_trials` counts only durable retry decisions
in the displayed generation and resets when a new regrade generation opens.

Pending trials are not infrastructure failures. If an interruption falls between
a terminal infrastructure failure and its retry decision, status shows that
terminal (`infrastructure_failed`, not `pending`) until resume journals the
retry. Status does not infer an unjournaled future decision. Active means a journaled start
without a terminal, not proof that a trial or process is still running; it
may be interrupted. No reward values, task or endpoint-profile identifiers,
model names, endpoint URLs, credentials, dollar cost, report denominators, or
request-timing metrics are shown. This command never acquires task sources,
contacts Docker or a model, writes reports/results, repairs a journal, or resumes
a trial. A partial final line in the latest generation is ignored and
labelled; malformed complete records refuse. Reads are bounded to 1 GiB per
journal file and 64 KiB per record. A generation still opening may require a
retry. Success/help exit `0`, usage errors `2`, and unreadable or invalid status
`1`.

For live progress while an eval run is in progress, `eval run`, `eval resume`, and
`eval regrade` show the dashboard on a terminal and periodic stderr progress
elsewhere by default; see
[Live progress](#live-progress-and-the-dashboard). This status command reads the
journal only.

## `aiperf eval report`

`aiperf eval report <DIR>` reads an eval run directory and writes its
**Shareable** `report.json` (`aiperf.eval.report/2`) and `report.md` into it,
replacing a previous report atomically; re-running prints the same document,
including the private-id hashes. Per endpoint profile the report carries the
"N passed / M eligible, k excluded, v unscored, u infrastructure-failed, h
harness-faulted" counts with id and reason lists, pass@1 ± SE, unbiased
pass@k and pass^k at the configured repetitions, breakdowns by repository,
the stop-reason and turns-to-submit histograms, and the
format-error and limit-hit rates. The histograms and rates cover every
recorded repetition of every task, eligible or not — an ineligible task still
made model calls and still hit limits — while `pass@1`/`pass@k`/`pass^k` stay
over eligible tasks only; the rates and the pass estimators deliberately do
not share a population. The format-error rate's denominator is only the model
calls of repetitions that recorded counters, so a repetition whose counters
are unknown contributes to neither the numerator nor the denominator and the
report carries no count of them. An estimator with no contributing task
prints `no scored coverage` (`null` in `report.json`), never `0.0000`; a
pass@1 standard error needs at least two contributing tasks and prints
`n/a` otherwise. `complete` is false when any task ended
infrastructure-failed or harness-faulted or the eval run journal closed
incomplete. Completeness is an explicit three-state: `report.json` also
carries `completion` as `complete`, `incomplete`, or `unknown`, and a run
whose completeness is genuinely unknown — no record establishes either
outcome — prints `complete: false (completion unknown)` and never reads
complete. An imported archival run has no AIPerf journal or lifecycle record
*by construction*, so its completeness is inapplicable rather than unknown
and it reads `complete: true` — unless a journal is present, which then
decides first (an incomplete `Closed`, no `Closed`, or a torn tail reads
incomplete), or any task ended infrastructure-failed or harness-faulted,
which still forces `complete: false`; a current-Harbor suite with no journal
is incomplete, never archival. The seed/single-trial route derives its state
from `trial.json`: a recorded `completed` closes it complete, while an
explicit interruption (including cancellation during native singleton
verification) reports `complete: false`. Multi-step programs use their parent
evidence reference; `program_interrupted: true` establishes cancellation,
not completion. For seed documents without a completion disposition,
settled verification (`verified`, `patch_apply_failed`, `patch_too_large`, or
`no_reward`) still proves completion because an operator cancellation
rewrites it to `not_run`; a recorded cancellation stop of any source —
`operator` or an agent-internal `phase_end` / `stop_condition` — is instead
read as an affirmative incomplete close, matching the trial classifier.
A settled `sandbox_lost` or `harness_fault` stop keeps its own fault
attribution instead of `excluded/cancelled`. A persisted delegated child fault
likewise keeps its own attribution: a harness or storage fault, or
`excluded/invalid_measurement` for a provider failure. The run stays incomplete
either way.
Markerless `not_run`, missing verification, and identity-only records remain
`unknown`. The reader treats two shapes as affirmatively incomplete rather
than unknown: a seed run directory with no recorded trial at all, and a
direct-terminal closure carrying no completion record. A markerless cancelled
seed run reads an affirmative `complete: false` because its recorded
cancellation stop establishes incompleteness. Recorded trial classifications and scores are preserved.

The three-state field uses report schema v2. A v2 profile must carry
`completion`; one that lost the field is refused rather than normalized, so a
trimmed or hand-edited current report cannot read as a state it never
recorded. The report decoder accepts **v1** reports
without `completion`, deriving that state from their recorded `complete`
boolean and normalizing to v2 on serialization; it does not reclassify or
rewrite existing v1 files. Consumers that read only v1 need v2 support.

The N/M/k/v/u/h summary counts are **per task** (a task with at least one scored
repetition is one scored task). `aiperf eval status` reports the same words
per **trial** (repetition), so the two commands legitimately disagree on one
run — see [`aiperf eval status`](#aiperf-eval-status).

Share-safety: Harbor documents accept strict `dataset.visibility: public|private`,
with `private` as the default. Public task ids print verbatim; private ids
render as `HMAC-SHA256(report_hash_key, task_id)` truncated to 16 hex digits
(the key lives only in the Protected `plan.json`). Public is persisted in
both eval run and single-trial plans; private is omitted from the plan. Visibility does not change score comparability.
Across two runs, compare prints raw task ids only when both plans mark them
public; otherwise it uses DIR_A's keyed hashes. Repository cluster keys,
used only for the bootstrap and never printed, follow the same rule.
Public Harbor export accepts public identities and refuses private identities
before writing. Per-task visibility overrides remain reader-only archive
support, not fields admitted by the strict eval document. No endpoint URL,
model name or `*_env` variable name or value enters the report. Endpoint profile ids are user-chosen labels and are
printed: do not put secrets or hostnames in a profile id.

## `aiperf eval compare`

`aiperf eval compare <DIR_A> [DIR_B] [--endpoint-profile-a A]
[--endpoint-profile-b B] [--tolerance D] [--allow-diff F]... [--format
text|json]` compares two endpoint-profile arms — two profiles of one run
(the two flags) or of two runs (each run's single profile by default) — and
prints the comparison: the paired difference (arm B minus arm A), the
verdict against the tolerance, the resolution, the significance test, the
power table and `repetitions_needed`, per-task flips, and the
asymmetrically covered tasks.

- Verdict and exit codes: `within` exits `0`, `outside` exits `3`,
  `inconclusive` exits `4`. Comparability and execution errors exit `1`;
  usage errors exit `2`. A failure the run directory itself decides — an
  unknown `--endpoint-profile`, an unknown `--allow-diff` field, an arm that
  holds no tasks — is an input error and exits `1`, not `2`; only a rejected
  option combination decided from argv exits `2`.
- An interrupted arm contributes no evidence. An interrupted trial classifies
  `excluded/cancelled` — unless a settled `sandbox_lost` or `harness_fault`
  stop or a persisted delegated child fault keeps its own attribution instead —
  so comparing two runs whose
  arms hold only those labels is `inconclusive` and exits `4`, not the
  degenerate `within`/`0`: the degenerate rule holds only for
  valid-but-unscorable evidence, and an interruption is an affirmative
  exclusion or a retained fault, never unscored evidence.
- The tolerance defaults to d0 = 0.03 absolute pass rate
  (`tolerance_source: default`). `--tolerance D` evaluates one comparison
  against D instead, records `tolerance_source: cli`, and still prints d0.
- The primary interval is the seeded wild-cluster bootstrap by repository
  (deterministic for fixed inputs); the CR1 interval is secondary. The
  significance test is exact McNemar at one repetition per task, else the
  seeded sign-flip permutation.
- Two runs compare only when their comparability matches; a mismatch
  refuses, names the differing fields and prints no verdict. When both plans
  record a comparability key (every eval run) the recorded
  keys must also be equal — the key is versioned by meaning, so a run from
  before a semantic change never silently compares as matched (a mismatch is
  named `comparability_key`); a plan without a recorded key (single-task
  seed runs or archives without that field) is decided by the field-wise preimage diff
  alone. `--allow-diff F` waives a named field, `comparability_key`
  included. When exactly one run's task images carry an emulation label (such
  as `amd64_on_arm64`), the refusal also names emulation as the cause of the
  differing image ledger.
- Scores are relative A/B evidence under the aiperf-shell-v1 prompt, not
  leaderboard-comparable. The fidelity line in the caveats block is derived
  from each run's recorded verification posture (absence stays
  unrecorded, and arms differing under `--allow-diff` are both named).
  As-published task images match Harbor's image policy; verification topology
  alone does not establish whole-harness parity. Read the caveats block of every comparison before gating
  on it.

## `aiperf eval inspect`

`aiperf eval inspect <DIR> [--trial PROFILE/TASK[/ord-N]/rep-N[/trial-M]] [--format text|json|html] [--redact]`
validates and renders one trial's `aiperf.trajectory/1` trajectory to
stdout. `DIR` is an eval run directory (one trial is auto-selected; with
several, `--trial` selects, and the trial index defaults to `trial-0`)
or a bare trial directory holding `trajectory.jsonl`. Nothing is ever
written; output goes to stdout only.

Validation always runs first and fails closed: strict canonical record decode,
the dense sink-assigned sequence, the whole-log and per-record byte bounds,
every referenced payload's length and SHA-256 against `blobs.idx`, refusal of
blob-store entries no index row names (including a subdirectory or symlink
wearing a digest's name), refusal of a log that mixes stored and elided
payload references (no honest sensitivity label exists for a mix), and
no-follow on the inspected tree: the target itself is never followed through
a symlink (the given path is normalized first, so the trailing-slash form a
shell's tab-completion produces refuses identically), and no component from
the run directory's `trials/` downward may be one. When `trial.json` carries the trajectory seal — at its top level
(`trajectory`) for a single-trial run, or under the agent outcome
(`agent.trajectory`) for an eval run's `aiperf.eval.trial/1` document — the
seal's digest and record count verify against the exact log bytes. Any failure exits `2`
with the reason on stderr naming `eval inspect` and nothing on stdout; a
malformed bundle can never be partially rendered. (`--help` exits `0`; a
usage error exits `2`, clap's conventions.) The seal is an unkeyed accident
guard (a SHA-256, not a signature): it catches torn or mismatched artifacts,
not a forger. An absent `trial.json` renders `sealed: unsealed` (a bare
trial, or a run still in flight); a flat document's null seal arm with a
present log is inconsistent and exits `2`; an eval run document claiming the
agent ran but carrying no seal exits `2`; an eval run document with no agent arm
(the agent never ran) renders unsealed.

Formats: `text` (default) prints the summary header and the full timeline
with payloads inline — control and bidi/zero-width format characters in
payload text and labels render as their escaped forms, so a hostile
trajectory cannot forge timeline rows or smuggle terminal control sequences
(error diagnostics sanitize untrusted names the same way); `json` is the view
model's canonical serialization, tagged `format: "aiperf.eval.inspect/1"` so
consumers can detect a format change; `html` is one self-contained page (no
external fetch, a `default-src 'none'` content policy, and every supplied
string escaped as text). The seal line reads `sealed: yes (unkeyed)` when the
seal verifies — the digest is an accident guard, not a signature.

The view's `model_call_timing` identifies each call by delegation path and call
index, retains tool-call IDs, and exposes checked `event_settlement_ns` (planned
to completed record). It is a trajectory-clock settlement interval, **not**
transport request latency. The runner writes its first-token marker only after
settlement (the instant is known only from the settled outcome), but the record's
timestamp is the client-observed arrival on the run's clock timeline. Inspect
emits no derived `ttft_ns`. The log format does not distinguish arrival-stamped
from write-time-stamped first-token markers, so an archived marker alone
cannot establish its timing semantics. For actual TTFT/ITL/latency, use the
native `records.jsonl` values with their units and token source. An archived
inspect `ttft_ns` marker-write interval must not be interpreted as TTFT.

An optional trial `client_capture` block renders separately with the raw-capture
lane's artifact state and counts. Under `--redact`, only fixed numeric/boolean
facts and closed labels survive; arbitrary strings, keys and paths do not.
Missing observations remain missing rather than zero.
The view does not open the referenced records/summary files to synthesize metrics.

The output of a full or summary trajectory is **Sensitive** (raw prompts,
model outputs, tool I/O) and the header says `sensitivity: sensitive`.
`--redact` renders the Protected projection instead — every payload shown as
elided with its byte length, and every user-derived label (session id, tool
names, provider-minted tool-call ids, and the trial identity's task
segment — a possibly private task id) pseudonymized as keyed `hmac-sha256:`
tags under the run's Protected `plan.json` report hash key. A bare trial
directory holds no run key: redaction then runs under a per-invocation
ephemeral key (pseudonyms hold within one render only; nothing is ever
printed raw or omitted). Over a run directory, `--redact` fails closed when
`plan.json` is missing, unreadable, or malformed rather than silently
degrading the redaction. A trajectory whose producer already elided its
payloads also reports `redacted` without the flag, and the redactor applies
automatically in that case — the header never claims `redacted` over raw
labels. Counts, timings, token usage, lengths, enum kinds and digests are
kept in every form, so the redacted view still answers what happened, when,
and how big. A full-mode trial whose payload store was deleted renders
every reference as not-retained rather than failing — the format records no
mode marker, so the honest rendering is the detection.

## `aiperf eval export`

`aiperf eval export <DIR> --format atif [-o <FILE>]` writes the lossy,
labelled ATIF v1.8 projection of an eval run's trajectory, where `<DIR>` is
a run directory written by `aiperf eval run`. The ATIF format
exports a **single-trial** run; a run directory holding more than one
trial is refused, as is one whose plan has a missing or unknown agent
preset (the observation policy is the preset's).

The projection writes one ATIF step per completed model call with the
provider's `tool_call_id`s and each call's tool observations correlated by
`source_call_id`, the seed messages as leading `system`/`user` steps, the
per-call token usage as `metrics`, and the first call's tool catalog as
`agent.tool_definitions` (re-serialized: equal as JSON, not byte-for-byte).
Before anything is written, the export proves the
projection is the exact inverse of the ATIF importer: the reconstructed
request windows must equal the trajectory's recorded ones, or the command
fails without writing. Timings, the full stop reason, record linkage,
format-error and provider-failed calls, a call whose plan has no settlement
record (in flight when the log ended, or a stop that records none, such as
context overflow or cancellation), and delegated child sessions are **not**
representable in ATIF;
the countable omissions are counted under
`extra.aiperf_export.omitted`, and every loss is covered by the
`projection: "lossy"` marker the raw bytes
always carry. The fixed `extra.aiperf_export.omitted_timing` inventory names each
omitted timing fact, its native artifact/field locators and measurement semantics:
trajectory anchors and tool/wait/ledger facts; listener raw chunk/connection stamps,
clock uncertainties, bounds and health; all time-unit metric families and summary
windows/statistics. A locator does not claim that its optional measurement exists.
The settlement-written first-token marker's stamp is the client-observed
arrival, not a TTFT by itself;
pass-through TLS application-record stamps can be handshake flights, not response
TTFT/TTFB. No conditional ISO timestamps are fabricated. Native artifacts and
records-plane metrics remain the timing authority, not this lossy export.
The importer's aggregate acceptance budgets (step count,
document bytes, cumulative replay bytes, nesting depth, model-name length)
are labels, not refusals: `extra.aiperf_export.exceeds_import_budgets` is
always present and names each exceeded budget, so an oversized but honest run
still yields its evidence document — which the ATIF replay importer then
refuses on its own terms. `aiperf.trajectory/1` remains the source of truth; the
trajectory replay import (`dataset.graph.source_format: aiperf_trajectory`) replays the trajectory, not this export.

The output is **Sensitive by default**: it projects raw prompts, model
outputs, and tool output. Without `-o` the file is written to
`DIR/exports/atif.json` inside the protected run directory and nothing is
written to the working directory; the command prints the Sensitive label on
stderr. Every write is create-new and no-follow: a second export to the same
path, a symlinked `-o` target, or a symlinked `exports/` directory fails
without writing. On success the command prints one `aiperf.eval.export/1`
JSON summary on stdout (format, output path, step/call/byte counts, and
`exceeds_import_budgets` echoing the document's label).

`aiperf eval export <DIR> --format harbor [-o <OUT_DIR>]` writes the
**public** Harbor-format projection of the run's report rows: one pinned
Harbor job directory per endpoint profile under `<DIR>/exports/harbor/` by
default (or the directory `<OUT_DIR>` names), each holding a `result.json`
job document plus one `<task>__rep-<n>/result.json` per executed trial, in
Harbor's own layout. A planned repetition the suite never ran has no
`TrialResult` and writes no trial directory; it is reported as pending in the
job's `n_pending_trials` and in the stdout summary's `pending_trials`. The
summary's `trials` is the planned trial set, `completed_trials` the executed
trials written, and `errored_trials` the executed trials whose outcome is not
scored; a run with zero completed trials also prints a warning on stderr.
The projection is an allowlist over the pinned Harbor DTOs: it
carries public task identities, verified rewards only (absent when
unverified, never a fabricated 0), stable classification codes in
`exception_info` (with empty diagnostics), the per-trial token usage and
the job's token totals; every protected field is dropped or emptied (task
paths, `env` maps, plugin kwargs, artifact selectors, instruction text),
with a fixed placeholder in the two required URI fields (`trial_uri`,
`trials_dir`); `agent/trajectory.json` is never written. The recorded
verifier environment mode (`shared`/`separate`) is a topology label
restating the run's recorded verify posture, never a Harbor-harness parity
claim. A run holding a private
task identity is refused whole — before anything is written — with exit code
`5`, the refusal naming only the count. Both format arms share the
remaining codes: ordinary errors exit `1`; usage errors exit `2`, clap's
convention, and `--help` prints to stdout with exit `0`.
The document is a projection, never an authority: it is not runnable or
resumable, and Harbor consumers read it as derived evidence. Required
timestamp fields carry the Unix epoch, meaning "unrecorded" (report rows
hold no wall-clock evidence).

## `aiperf eval upload`

`aiperf eval upload <DIR>` publishes one Harbor job directory to the Harbor
Hub; it is the native counterpart of Harbor's `harbor upload` command, for trees produced by
`eval export --format harbor` (or by Harbor itself). The sweep is the
Hub's own idempotent protocol: it reserves each trial row before writing
its archive (the storage policy joins the object path to an existing row),
streams archives over TUS with `.tus-url` resume sidecars, publishes the
artifact paths last, and finalizes the job only when no trial failed with
a missing required `lock.json`. Re-running always converges: a finalized
trial is skipped, an interrupted reservation resumes, and an
already-finalized job is left untouched. Authentication is the same
personal API key Harbor uses (`HARBOR_API_KEY` or the
`~/.harbor/credentials.json` written by `harbor auth login`); a rejected
file-sourced login is retained and reported with the re-login remedy,
never deleted.

Before any mutating call the sweep compares the full Hub-visible record of
every existing remote row against the local tree — job metadata, trial
records, `trial_model` token/cost fields, and membership. Any
evidenceable change **refuses the whole upload with zero server-side
effects**: a regrade exported over an existing job id is never silently
skipped or overwritten (the remedy is a new run's tree; there is no
`--force`). The comparison's coverage is labeled `"hub-record"` in the
stdout document: the Hub schema stores no object content digest, so token
counters and archive-only members are outside it unless
`--verify-archives` is passed, which re-downloads every finalized archive
and compares member-wise (cost: the job's full byte-volume per
re-upload).

Flags: `--public`/`--private` (tri-state; absent keeps the server value on
re-upload), `--org NAME` (owner org, name or display name), `--concurrency/-c N`
(per-trial uploads, default 10), and `--verify-archives`. Per-trial
progress prints to stderr; the terminal `aiperf.eval.upload/1` document on
stdout carries the job id, visibility, owner, counts, viewer URL, the
coverage label with its named uncovered set, and — on a changed-content
verdict — the refusal kind and the trials it names. Exit codes: `0`
complete; `1` any trial failed, a refusal, or an auth/transport failure;
`2` usage.

`aiperf eval run --upload` composes the same sweep at end of run: the
Harbor projection is implied, the auth/ownership preflight runs before any
trial (a definitive login or ownership failure stops the run), and each
exported profile is swept at completion. An end-of-run upload failure
warns with the `eval upload` retry hint and does not change the eval run's
exit code. `--upload-org`, `--upload-public`, and `--upload-private` carry
the same meanings as the upload flags.

`--export`, `--upload` and `--web` are refused with `--prepare-only` and
`--print-config` (usage error, exit 2). Neither mode reaches the report or
attaches the live viewer, so the Harbor projection, the Hub upload and the
viewer would otherwise be silently skipped — and the `--upload` pre-run
auth/ownership preflight must never fail a run that would upload nothing.
Drop the output flag, or run without the no-execution mode.

## Eval subcommand exit codes

`run`, `resume`, `regrade`, `cleanup`, `dataset`, `images`, `eligibility`, `report`,
`status`, `view`, `compare`, `export`, `upload`, `inspect`, `replay` and `replay-compare` use
Clap's exit codes: help goes to stdout with exit code 0; usage errors go to
stderr with exit code 2.

`eval run`, `eval resume` and `eval regrade` map an operator shutdown signal to
the shell status of the signal that fired: `130` for `SIGINT`, `143` for
`SIGTERM` and `129` for `SIGHUP`. On non-Unix platforms these commands own no
shutdown signal and the process uses the platform's default termination
behavior. A completed result the engine child still
delivers after the signal (a retained verification pass or an interrupted
multi-trial result) keeps the child's own exit code and output. The mapping is
not shared by every eval command that owns a shutdown signal.
`eval images` exits `3` when the image pool is stopped. `eval eligibility`
drains on shutdown and then propagates the cancellation as an ordinary error
(`1`). `eval cleanup` drains on shutdown and completes its recovery rather than
mapping the signal. `eval view` owns no run resources and treats an interrupt as
a clean `0`.
