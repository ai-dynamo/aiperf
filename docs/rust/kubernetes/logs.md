---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Logs
---

# Logs

`aiperf kube logs` fetches or streams container logs from a specific
AIPerfJob. It targets the native controller and worker-group containers plus
the controller pod's results sidecar. Use it for post-mortem triage of a finished run, for live
streaming during an active benchmark, or for bulk-dumping every pod's
log to disk.

Unlike `aiperf kube debug`, which is a one-shot diagnostic snapshot
across an entire namespace, `logs` targets a single AIPerfJob and
operates at container granularity.

---

## CLI reference

```bash
aiperf kube logs [JOB_ID] [OPTIONS]
```

| Flag / argument | Type | Default | Description |
|---|---|---|---|
| `JOB_ID` (positional) or `--job-id` | `str` | last-deployed job | AIPerfJob ID — or an `AIPerfSweep` name, when combined with `-v` — to pull logs from. If omitted, falls back to the job ID stored on disk by the most recent `aiperf kube profile` / `aiperf kube sweep` invocation. |
| `--pod` | `str` | *(every pod of the job)* | Restrict to a single pod name. |
| `--container` | `str` | *(all containers on every pod)* | Restrict to a single container name. See the [container catalog](#container-catalog) below. |
| `-f`, `--follow` | flag | `false` | Stream logs in real time. Only one target can be followed at a time; see [follow semantics](#follow-semantics). |
| `--tail` | `int` | *(full log)* | Return only the last N lines. Combine with `-f` to start a stream at the tail. |
| `--previous` | flag | `false` | Read the previous (terminated) container instance. |
| `--timestamps` | flag | `false` | Ask the API server to prefix each line with its timestamp. |
| `--prefix` | flag | `false` | Prefix each line with `[<pod>/<container>] `. |
| `-o`, `--output` | `Path` | *(stdout)* | Write logs to a directory instead of printing; cannot be combined with `--follow`. See [bulk dump](#bulk-dump-to-disk). |
| `-v`, `--variation` | `int` | unset | When explicit `JOB_ID` names an `AIPerfSweep`, select its admitted child by variation index (`0`..`199`). If multiple trials match, also specify `--trial`. |
| `-t`, `--trial` | `int` | unset | Trial index (`0`..`9`) within the selected sweep variation. Requires `-v`. Selection uses child coordinate labels bound to the current sweep UID, not a synthesized child name. |
| `--ignore-not-found` | flag | `false` | Exit `0` instead of `1` when the target benchmark does not exist. Mirrors `kubectl`'s flag of the same name. See [exit codes](#exit-codes). |
| `-n`, `--namespace` | `str` | cached last-benchmark namespace, else the kubeconfig context namespace | Namespace that holds the AIPerfJob. |
| `--kubeconfig` | `str` | `$KUBECONFIG` / `~/.kube/config` | kubeconfig file to use. |
| `--kube-context` | `str` | current context | kubeconfig context to use. |

Each boolean flag has a `--no-` form (for example `--no-follow`).

Job resolution works exactly like every other `aiperf kube` subcommand:
if you omit `JOB_ID`, the CLI reads the last-benchmark cache
(`~/.aiperf/last_kube_benchmark.json`) written by `aiperf kube profile`
/ `aiperf kube sweep` and reuses that ID and namespace. `aiperf kube
generate` does **not** write this cache — it never contacts the
cluster. Supplying `--namespace` on the command line always overrides
the cached namespace.

---

## Sweep child selection

Native static sweep children use names such as `sweep-0007` for variation 7;
repeated trials append a trial suffix, such as `sweep-0007-t1` for trial 1.
Child labels bound to the admitted sweep UID are the selection authority.
Use the coordinates instead of guessing a name:

```bash
aiperf kube logs sweep --variation 7 --trial 1 -n benchmark
```

An absent child produces a diagnostic naming the requested coordinates;
`--ignore-not-found` suppresses that absence, but never an ambiguous match.
An explicit child `JOB_ID` needs no variation or trial selector.

## Container catalog

AIPerf benchmark pods use three container names. Feed any of them to
`--container` verbatim.

### Controller pod

The controller pod always contains two containers:

| Container | Purpose |
|---|---|
| `controller` | Native distributed controller, including orchestration, scheduling, metrics, telemetry, API, and export ownership. |
| `results-sidecar` | Native artifact server that remains available for operator retrieval after the controller exits. |

### Worker pod

Each worker pod contains one native container:

| Container | Purpose |
|---|---|
| `worker-group` | Native distributed worker group. Internal workers are tasks within this process, not Kubernetes containers. |

---

## Default behaviour (no `--container`)

When `--container` is omitted, `aiperf kube logs` enumerates every pod
matching `aiperf.nvidia.com/job-id=<JOB_ID>`
and prints the logs of **every container on every pod**, in the order
the API returns them. For a JobSet with `worker_replicas=N`, this covers two
controller-pod containers plus `N` worker-group containers.

---

## Follow semantics

```bash
aiperf kube logs -f --container controller
```

The `-f/--follow` flag streams logs over a long-lived Kubernetes pod-log
connection and writes bytes to stdout as they arrive. Key properties:

- **Single-target streaming.** Only one container is followed. If you
  pass `-f` and the resolved target list has more than one entry, the CLI
  prints a single-line warning to stderr of the form:

  ```text
  warning: following first target controller-0/controller of 3 matches; use --pod and --container to select explicitly
  ```

  and only the first target is followed.

- **No auto-reattach.** When the underlying pod is deleted, restarted,
  or evicted, the stream ends and the command returns. AIPerf does
  not transparently reconnect; re-run the command.

- **Tail-at-start is supported.** `-f --tail 200` begins the stream at
  the last 200 buffered lines, then follows live.

- **Ctrl+C** terminates the stream and closes the connection; the
  command exits `130`.

---

## Output format

The command writes log bytes directly, without added timestamp or level
columns. A snapshot with
multiple pod/container targets and no `--prefix` introduces each target with:

```text
==> controller-0/controller <==
<log line 1>
<log line 2>
```

A single-target snapshot and an unprefixed follow stream emit only the raw
log bytes, with no target header. With `--prefix`, both snapshot and follow
output prepend `[<pod>/<container>] ` to each line instead of adding headers.
The command does not interpret markup, wrap lines or replace invalid UTF-8 bytes.

---

## Bulk dump to disk

```bash
aiperf kube logs <JOB_ID> -o ./triage-2026-04-22
```

With `-o <DIR>`:

- The CLI creates `<DIR>/logs/` only once a target begins streaming; nothing is
  created when the job matches no pods.
- It pins `<DIR>/logs/` as a no-follow directory and opens every
  `<POD_NAME>.log` relative to that retained handle instead of re-resolving the
  pathname. A leaf symlink, Windows junction or other reparse point is refused,
  and only a verified regular file is truncated. Replacing `<DIR>/logs/` after
  acquisition cannot redirect the writes.
- Every line is prefixed `[<pod>/<container>] `, so a single file that holds
  several containers can be split afterwards.
- Before it creates the directory or opens any file, it validates every selected
  pod's filename. A pod name longer than 251 ASCII bytes pushes `<POD_NAME>.log`
  past the 255-byte filename component limit, and the whole batch is refused
  before any existing file is touched, with a line such as:

  ```text
  pod log filename for <POD> is 257 bytes including .log, exceeding the supported
  255-byte filename component limit; the whole output batch was refused before
  writing any pod logs; stream the job's selected pods to stdout with kube logs
  without --output
  ```

  The suggested fallback streams the job's whole selection, not that long pod
  alone, because the explicit `--pod` filter stays limited to a 63-byte DNS
  label.
- The closing line reports what actually reached disk:

  ```text
  Saved logs for 7 of 8 pod(s) to ./triage-2026-04-22/logs/
  ```

  When no pod produced a file at all, the closing line is a warning
  (`No logs written to ...`), never a success.

Notes on the bulk dump path specifically:

- It writes **one file per pod**, not per container, and captures every
  container on that pod into that single file.
- It reads through the Kubernetes pod-log API with the same credentials and
  `--kubeconfig` / `--kube-context` selection as the rest of `aiperf kube`. No
  local `kubectl` binary is required.
- `--follow` cannot be combined with `--output`; combining them is a usage
  error. `--container`, `--tail` and `--previous` still narrow the dump.

---

## Exit codes

`logs` follows the [target-addressing exit-code
convention](workflow.md):
it narrates what it found rather than gating on it, with one exception — a
target that cannot be addressed at all is an error.

| Scenario | Exit code |
|---|---|
| Logs printed or written | `0` |
| Pods matched but a container produced no output | `0` |
| Job exists, but its pods have been garbage-collected | `0` |
| `--container` matched no container on any pod | `0` |
| `--pod` matched no pod of the job | `0` |
| No AIPerfJob, AIPerfSweep or JobSet with that name exists | `1` |
| No `JOB_ID` given and no last-benchmark record on disk | `1` |
| Any of the above two, with `--ignore-not-found` | `0` |
| Sweep selectors resolve one admitted child and logs are retrieved | `0` |
| No admitted child matches the selected variation/trial | `1` (`0` with `--ignore-not-found`) |
| Multiple admitted children match the selected variation/trial | `1`, even with `--ignore-not-found` |
| Selector target is not an admitted AIPerfSweep, including a name belonging only to an AIPerfJob | `1` (`0` with `--ignore-not-found`, since the requested sweep is absent) |

This makes `aiperf kube logs <ID> >/dev/null` usable as a CI existence check,
while a completed job whose pods have aged out still succeeds.

---

## Troubleshooting

### `No pods found for <JOB_ID>. Its pods may already have been garbage-collected.`

The job label selector
(`aiperf.nvidia.com/job-id=<JOB_ID>`) matched nothing, but the
benchmark itself still exists, so the command exits `0`. Almost always the
JobSet has been garbage-collected by TTL: once the pods are gone, their logs
are gone from the API server too. Check the CR phase with
`aiperf kube list --watch`, and pull the run's captured output with
`aiperf kube results` instead.

### `No AIPerf job found with ID: <JOB_ID>`

Nothing named `<JOB_ID>` exists in the resolved namespace — no AIPerfJob, no
AIPerfSweep, and no bare JobSet — so the command exits `1`. Usually one of:

- The job ID is wrong (typo, stale cache). Run `aiperf kube list` to
  see live jobs.
- The CR was deleted (`aiperf kube delete`, or namespace teardown).
- `--namespace` points at the wrong namespace. Without it, the namespace
  comes from the cached last benchmark or your kubeconfig context.

### `No matching containers found`

Pods exist for the job but none of them have a container named
`--container <NAME>`. Re-check the spelling against the
[container catalog](#container-catalog). Common mistakes:

- `control-plane` — use `controller`.
- `worker`, `worker-manager`, `worker-<N>` or `record-processor-<N>` — use
  `worker-group`; workers and record processing run inside that one container.

### `No matching pods found`

Pods exist for the job but none of them is named `--pod <NAME>`. The pod
filter applies before the container filter, so this is reported even when
`--container` names a real container. Like the container case it exits `0`,
with or without `--ignore-not-found`. List the job's pod names with
`kubectl get pods -l aiperf.nvidia.com/job-id=<JOB_ID> -n <NS>`.

### Pod-log request rejected (`400` or `404`)

Reported when the API server rejects the pod-log request. Typical causes:

- The container has not started yet (status `ContainerCreating`,
  `PodInitializing`, or stuck on image pull). Use
  `aiperf kube debug --job-id <JOB_ID>` to see pod phases and events.
- The pod was deleted between the list and the read call (race
  between `follow` reconnects and TTL cleanup).
- The container restarted — re-run with `--previous` to read the
  terminated instance.

### RBAC denials

Log reads require `pods/log` access in the target namespace. If the
API server answers `403`, confirm your kubeconfig user
or ServiceAccount has the verb; see
[rbac-security.md](rbac-security.md) for the roles the operator
itself uses and a minimal user-side role for log access.

### Empty output

A container can legitimately produce zero log lines — for example, a
short-lived worker that failed its startup probe before any handler
ran. In follow mode the stream simply stays silent until the container
writes or exits; in snapshot mode nothing is printed for that target.
Cross-check with `aiperf kube debug` and with container status
(`Waiting` reason / exit code) to rule out a crashed pod versus a
quiet one.

---

## Related commands

- [`aiperf kube debug`](debug-command.md) — one-shot namespace-wide
  snapshot including pod phases, events, and recent log tails.
- [`aiperf kube attach`](attach.md) — stream live benchmark progress
  over the controller's WebSocket instead of container logs.
- [`aiperf kube list`](workflow.md) — list live AIPerfJobs to
  discover the ID you want to pass here.
