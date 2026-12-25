---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Results Server API Reference
---

# Results Server API

The AIPerf operator ships a standalone HTTP server (the **results server**) as a sidecar inside the operator pod. It exposes a catalog of `/api/v1/...` endpoints for listing jobs, downloading raw result files, querying the SQLite-backed runs index for analytics, and introspecting live AIPerfJob state.

This reference documents the primary endpoints served by that process; it is not exhaustive. The results server also mounts a **sweeps** router (`/api/v1/sweeps/...` — list, create, detail, cells, children, epochs, config, events, logs, artifacts), a **config** router (`/api/v1/config/retention`, `/api/v1/config/features`), a **validate** router (`POST /api/v1/validate`), additional per-job routes (`/api/v1/jobs/{ns}/{name}/epochs|events|logs`, zip and per-epoch result downloads), and an admin `/admin/index/run/{ns}/{job_id}` index-row route. These routes are served by the native `--kube-results-server` role of the `aiperf` binary.

---

## How to reach the API

The results server listens on `resultsServer.port` (default **`8081`**) inside the operator pod. Helm injects this as `AIPERF_RESULTS_SERVER_PORT`, which the server validates as an integer from 1 through 65535. It is fronted by the operator's Service, not exposed externally by default. Two common access patterns:

### Port-forward via the CLI

```bash
aiperf kube dashboard
```

This opens the browser UI and port-forwards the results server to an ephemeral local port. Pass `--no-browser` to just print the URL, or `--port 8081` to pin a specific local port. The port-forward stays open until Ctrl+C.

### Direct `kubectl port-forward`

```bash
kubectl -n aiperf-system port-forward svc/aiperf-operator 8081:8081
```

The base URL is then `http://localhost:8081`, and all endpoints below are reachable at `http://localhost:8081/api/v1/...`.

### Connection limits and ingress settings

The native results server, direct results server, and dashboard each admit 1,024
simultaneous client connections, including WebSockets. This counts connections,
not jobs. At capacity, a separate 32-connection reserve answers `/healthz` and
`/health` and returns a closing `503` for other requests; if that reserve is also
full, new sockets close without an HTTP response. A saturated reserve can still
prevent probes, so these guards do not replace ingress/network access controls.

Headers must finish within 60 seconds. Idle keep-alive connections also close
after 60 seconds: configure upstream pools/ingresses to retire idle connections
sooner to reduce reuse races. A handler taking more than 30 minutes returns a
closing `408`. Socket writes blocked without progress for 60 seconds close the
connection. Log follows, progressing downloads, and upgraded WebSockets have no
total session-age cutoff; silence while waiting for a new log/message is not a
blocked write. Job WebSocket controller resolution and upstream handshake after
frontend `101` share a separate 30-minute establishment deadline; expiry closes
with `4502` where possible and releases the slot. A browser disconnected during
that setup may retain capacity until this deadline (plus a blocked close write's
60-second deadline). Early subscription frames are preserved; cancellation during
setup is bounded, not immediate. These limits are fixed, not Helm or environment
settings.

Connection-cap warnings are sampled (first saturation and every 1,000 saturated
accepts); debug logs identify handler, connection/header, and blocked-write
failures. After a refused connection, release unused clients or reconnect when
capacity is available; retry mutations only after reconciling their outcome.

### Request topology

```mermaid
flowchart LR
    client[CI / browser / script] -->|HTTP :8081| svc[Service<br/>aiperf-operator]
    svc --> sidecar[results-server<br/>container]
    sidecar --> pvc[(Results PVC)]
    sidecar --> idx[(runs index<br/>SQLite)]
    sidecar -->|kube client| kubeapi[Kubernetes API]
    idx --> pvc
```

The sidecar reads result files from the shared PVC and queries the Kubernetes API (via in-cluster RBAC) for live job/cluster state. Read-only routes have no per-request authentication layer; mutating routes are disabled by default and require explicit bearer-token configuration when enabled. See [Auth / security](#auth--security).

---

## Endpoint reference

| Method | Path | Router | Purpose |
|--------|------|--------|---------|
| GET | `/healthz` | root | Liveness probe |
| GET | `/api/v1/jobs` | jobs | List jobs (live CRs + archived PVC runs) |
| POST | `/api/v1/jobs` | jobs | Create an AIPerfJob CR, `201` on success (mutating route; bearer token required when enabled) |
| GET | `/api/v1/jobs/{namespace}/{name}` | jobs | Single CR + pods + raw status |
| POST | `/api/v1/jobs/{namespace}/{name}/cancel` | jobs | Set `spec.cancel=true` (mutating route; bearer token required when enabled) |
| WS  | `/api/v1/jobs/{namespace}/{name}/ws` | jobs-ws | Live realtime feed (proxied to controller pod) |
| GET | `/api/v1/cluster` | jobs | Node count, GPU accounting, K8s version |
| POST | `/api/v1/validate` | validate | Dry-run validation of an AIPerfJob / AIPerfSweep manifest |
| GET | `/api/v1/results` | results-files | List every stored job |
| GET | `/api/v1/results/{namespace}/{job_id}` | results-files | **Rejection alias** — returns `409` telling the caller to pin a run epoch |
| GET | `/api/v1/results/{namespace}/{job_id}/{filename}` | results-files | **Rejection alias** — returns `409`; use the epoch-pinned download |
| GET | `/api/v1/results/{namespace}/{job_id}.zip` | results-files | **Rejection alias** — returns `409`; use the epoch-pinned bundle |
| GET | `/api/v1/results/{namespace}/{job_id}/runs` | results-files | List every stored run epoch for one job |
| GET | `/api/v1/results/{namespace}/{job_id}/runs/{epoch}` | results-files | List files for one run epoch |
| GET | `/api/v1/results/{namespace}/{job_id}/runs/{epoch}/profile_export` | results-files | Run summary JSON quick-export alias (`?format=json`) |
| GET | `/api/v1/results/{namespace}/{job_id}/runs/{epoch}/{filename}` | results-files | Download one file from a run epoch |
| GET | `/api/v1/results/{namespace}/{job_id}/runs/{epoch}.zip` | results-files | Download the whole run epoch as a zip bundle |
| GET | `/api/v1/jobs/{namespace}/{name}/epochs` | jobs | List historical run epochs for a job |
| GET | `/api/v1/jobs/{namespace}/{name}/events` | jobs | Recent Kubernetes events for the job |
| GET | `/api/v1/jobs/{namespace}/{name}/logs` | jobs | Pod logs (`?pod=` required, `?container=`, `?tail_lines=`, `?follow=`) |
| GET | `/api/v1/analytics/leaderboard` | results-analytics | Rank runs by metric |
| GET | `/api/v1/analytics/history` | results-analytics | Metric values over time |
| GET | `/api/v1/analytics/scatter` | results-analytics | All four dashboard scatter metrics for every indexed run, in one query |
| GET | `/api/v1/analytics/compare` | results-analytics | Side-by-side job compare |
| GET | `/api/v1/analytics/summary/{namespace}/{job_id}` | results-analytics | Full aggregated summary |
| GET | `/api/v1/index` | results-analytics | Fast job index |
| GET | `/admin/index/stats` | admin | Runs-index row counts, DB size, last-bootstrap epoch, and schema version |
| POST | `/admin/index/rebuild` | admin | Rebuild the runs index from disk — **disabled on the results-server**: behind the bearer-token gate it returns `503`; the index rebuilds automatically at operator startup |
| GET | `/admin/index/run/{namespace}/{job_id}` | admin | Narrow-column projection of the latest runs-index row (audit suite) |
| GET | `/api/v1/config/{namespace}/{job_id}` | results-analytics | Original CR spec/config |
| GET | `/api/v1/config/retention` | config | Current `AIPERF_RESULTS_RETAIN_RUNS` / `_RETAIN_DAYS` policy |
| GET | `/api/v1/config/features` | config | Boot-time feature flags (`dashboard_enabled`) used to gate SPA nav entries |
| GET | `/dashboard/{path}` | dashboard-proxy | native reverse-proxy to the optional dashboard sidecar (returns `503` when the sidecar is disabled or unreachable) |

Final artifacts are **run-scoped, not job-scoped**: the three job-scoped
`/api/v1/results/{namespace}/{job_id}[.zip|/{filename}]` routes exist only to
reject with `409` and point the caller at `/runs/<epoch>/...`. This keeps a
caller from pairing a live job status with whichever run `latest.txt` happened
to point at mid-request.

The per-run file-list response includes `summaryFilename`, `consoleFilename`,
`per_record_filename`, and `server_metrics_filename` when those artifacts are
present. Clients should use these fields rather than assuming the default
filenames: `artifacts.prefix` changes the summary and console names for that
particular run. A
client that instead matched `profile_export` as a substring would request a
name the run never wrote — `--summary-only` on a prefixed run downloads nothing.
`--summary-only` therefore selects exactly the names the listing reports (plus
`metrics.json`, which is never prefix-renamed).

The native results role opens `.aiperf_index.sqlite` with SQLite read-only flags
and never creates, migrates, rebuilds, or writes the database. The operator
remains the sole index writer and WAL/bootstrap owner. `GET /api/v1/index`,
`/api/v1/analytics/*`, `/api/v1/config/{namespace}/{job_id}`, and
`/admin/index/{stats,run/...}` consume indexed rows when the database is
available and degrade to the PVC archive for catalog reads when it is absent or
temporarily unreadable. All archive paths remain no-follow and bounded.

`GET /api/v1/jobs` and `GET /api/v1/jobs/{namespace}/{name}` are served through
an ETag helper: they set `ETag` plus `Cache-Control: no-cache` and answer a
matching `If-None-Match` with `304 Not Modified`, so a polling client pays only
the hash on an unchanged job list.

---

## Meta

### `GET /healthz`

Liveness probe. Always returns `200 OK`.

```bash
curl http://localhost:8081/healthz
```

```json
{"status": "ok"}
```

### `POST /api/v1/validate`

Dry-run validation of an AIPerfJob or AIPerfSweep manifest. Nothing is created and no cluster access is required, so this route is not behind the mutating-route token.

**Request body**

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `manifest` | object | required | Full AIPerfJob or AIPerfSweep manifest dict |
| `strict` | bool | `false` | Treat unknown spec fields as errors rather than warnings |

Unknown top-level body fields are rejected with `422`.

```bash
curl -X POST http://localhost:8081/api/v1/validate \
  -H 'Content-Type: application/json' \
  -d '{"manifest": {"apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob", "spec": {}}}'
```

```json
{
  "passed": false,
  "errors": ["spec.benchmark: field required"],
  "warnings": []
}
```

Because the route is unauthenticated and exists purely to convert a bad manifest
into a structured verdict, a well-formed request body always answers `200 OK`
with this shape — never `500`. The native route applies the CRD's omitted
`spec.schemaVersion: "2.0"` default and runs the webhook's job validator in a
bounded child process, not on an async worker. Up to four validations run at once;
excess requests receive a failed verdict and can retry. Child failure, timeout,
or malformed output becomes `passed: false` with a fixed error, not raw stderr
or authored values. Config-v2 body failures always appear in `errors`; `strict`
controls only unknown fields in the typed CR envelope. Only a malformed *request
body* (bad JSON, a non-object body, missing or non-object `manifest`,
non-boolean `strict`, or an unknown top-level field) produces `422`; the existing
oversized-body limit also remains in effect.

A bare Config-v2 document without `apiVersion`/`kind` is hoisted into the
corresponding job or sweep contract and carries a warning naming that contract.
Non-strict unknown top-level spec fields are removed before typed decoding so
all remaining validation still runs; their warnings do not affect `passed`.
Strict mode reports those fields as errors. The bare-shape warning remains a
warning in either mode, and every other validation error still fails the verdict.

For sweeps, only the typed envelope and base benchmark admission/credential-marker
check run; every sweep verdict warns that per-child credential transport and
sweep planning were not checked. A base that cannot materialize fails closed.
Literal credentials remain accepted by admission; unresolved credential markers
require their Secret-backed injection. A passing base is not full sweep admission
proof.

---

## Jobs

Live state read directly from the Kubernetes API. Every endpoint in this section returns `503 Service Unavailable` if the results server could not initialize its Kubernetes client at startup (e.g. no kubeconfig and not running in-cluster).

The one exception is `GET /api/v1/jobs/{namespace}/{name}/epochs`, which takes the API client as *optional*: without a cluster connection it still serves the PVC-derived epoch list, just with `status` left at `"unknown"` for epochs the runs index has not ingested.

### `GET /api/v1/jobs`

List every known AIPerfJob across all namespaces.

**The response is a union**, not just live CRs: the server merges live AIPerfJob CRs (`source: "live"`), PVC-only historical runs whose CRs were garbage-collected (`source: "archived"`), and runs present in both (`source: "both"`). Entries are keyed by `(namespace, name)`; overlaps prefer CR values on live fields and backfill historical fields from the PVC.

```bash
curl http://localhost:8081/api/v1/jobs
```

```json
{
  "jobs": [
    {
      "name": "aiperf-bench-7f2a",
      "namespace": "my-benchmarks",
      "phase": "Running",
      "jobId": "aiperf-bench-7f2a",
      "created": "2026-04-22T14:08:11Z",
      "source": "live"
    }
  ]
}
```

`AIPerfJobInfo` is a camelCase wire shape, so live
metric fields serialize as `throughputRps`, `latencyP99Ms`, `ttftMs`,
`outputTokenThroughputTps`, `interTokenLatencyMs`, `progressPercent`,
`totalRequests`, `errorRate`, and the sweep-child fields as `sweepName`,
`variationIndex`, `variationLabel`, `variationValues`, `trialIndex`. All are
optional and serialize as `null` when the CR status has not reported them.

**Status codes**

- `200` — success (possibly empty list)
- `304` — `If-None-Match` matched the current ETag
- `401` / `403` — surfaced verbatim if the sidecar's ServiceAccount lacks RBAC to list `aiperfjobs.aiperf.nvidia.com`
- `503` — Kubernetes client unavailable

### `GET /api/v1/jobs/{namespace}/{name}`

Fetch a single AIPerfJob CR plus its pod roster. Accepts an optional `?epoch=` query parameter to pin the archived half to a specific historical run directory instead of following `latest.txt`.

Archived (PVC-only) jobs have no cluster CR, so `job` is the same 28-key `AIPerfJobInfo` row the list serves (projected from the run's persisted summary, with the runs-index terminal phase overlaid and `created` falling back to the summary file's mtime) and `status` is synthesized from that summary plus any `conditions.json` on the run directory — `status.summary` is a curated `MetricsSummary` projection of the run's `profile_export_aiperf.json`, not the raw payload. `pods` is empty. A malformed `?epoch=` is `400`.

**Path parameters**

| Name | Type | Description |
|------|------|-------------|
| `namespace` | string | Kubernetes namespace of the AIPerfJob CR |
| `name` | string | AIPerfJob CR name |

```bash
curl http://localhost:8081/api/v1/jobs/my-benchmarks/aiperf-bench-7f2a
```

```json
{
  "job": {
    "name": "aiperf-bench-7f2a",
    "namespace": "my-benchmarks",
    "phase": "Running"
  },
  "status": {
    "phase": "Running",
    "conditions": [],
    "liveMetrics": {"metrics": {"request_throughput": {"avg": 1842.3, "unit": "req/s"}}},
    "liveSummary": {"request_throughput": {"avg": 1842.3, "unit": "req/s"}}
  },
  "pods": [
    {"name": "aiperf-bench-7f2a-controller-0", "phase": "Running", "ready": true, "restarts": 0, "containers": ["controller"]},
    {"name": "aiperf-bench-7f2a-worker-0",     "phase": "Running", "ready": true, "restarts": 0, "containers": ["worker"]}
  ]
}
```

For non-terminal jobs, the native operator samples the controller at monitor
cadence. `liveMetrics` retains the metrics envelope with flat per-tag statistics;
`liveSummary` is the curated, rounded projection, not another full metrics map.
They may be absent before the first successful sample and remain stale during
controller outages. Sampling failures do not fail the job. Completion owns the
terminal `results` and `summary`; live snapshots are not authoritative reports.
A native pre-terminal envelope has `snapshot_kind: "live"`: its newest observed
cut can contain all-phase counters/timing sketches rather than final profiling
statistics. Completion caches only an envelope without `snapshot_kind` as final
report metrics.

Pods are filtered by the label selector `aiperf.nvidia.com/job-id=<name>`. Each entry's `containers` list is the pod spec's container names in spec order — those are exactly the accepted values for `?container=` on the logs endpoint.

**Status codes**

- `200` — success
- `304` — `If-None-Match` matched the current ETag
- `400` — `namespace` or `name` is not a valid RFC 1123 name (rejected before any path join), or `?epoch=` does not match the epoch allowlist
- `404` — no AIPerfJob with that name in that namespace and no archived run on the PVC
- `401` / `403` — RBAC denial
- `503` — Kubernetes client unavailable

### `POST /api/v1/jobs`

Create an AIPerfJob CR from a manifest dict shaped exactly like `kubectl apply -f` input. Mutating route — see [Auth / security](#auth--security).

**Request body**

| Field | Type | Description |
|-------|------|-------------|
| `manifest` | object | Full AIPerfJob manifest. `apiVersion` and `kind` are filled in when omitted; `metadata.namespace` defaults to `default`. |

```bash
curl -X POST \
  -H "Authorization: Bearer ${AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d @- http://localhost:8081/api/v1/jobs <<'EOF'
{"manifest": {"metadata": {"name": "aiperf-bench-7f2a", "namespace": "my-benchmarks"}, "spec": {}}}
EOF
```

```json
{
  "namespace": "my-benchmarks",
  "name": "aiperf-bench-7f2a",
  "uid": "9c1e6f3a-1c2b-4f4e-9a0f-7bb4a3d21b55"
}
```

**Status codes**

- `201` — CR created
- `400` — manifest is not an object, `metadata` is not an object, or `metadata.name` is missing
- `401` / `403` — mutating-route gate or RBAC denial
- `409` — a CR with that name already exists in that namespace
- `422` — apiserver rejected the manifest against the CRD schema
- `503` — Kubernetes client unavailable

### `POST /api/v1/jobs/{namespace}/{name}/cancel`

Request cancellation of a running benchmark by patching the CR's `spec.cancel` to `true`.

**This endpoint is asynchronous.** It returns immediately after the patch; the operator observes the change and drives workers to a stopped state over the next several seconds. Poll `GET /api/v1/jobs/{namespace}/{name}` and wait for `status.phase` to become `Cancelled`, `Failed`, or `Succeeded` if you need to confirm termination.

```bash
curl -X POST \
  -H "Authorization: Bearer ${AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN}" \
  http://localhost:8081/api/v1/jobs/my-benchmarks/aiperf-bench-7f2a/cancel
```

```json
{"cancelled": true}
```

**Status codes**

- `200` — patch submitted
- `400` — the job is archived-only (PVC results exist but the CR is gone, so there is nothing to patch)
- `404` — neither a live CR nor a PVC directory exists for that `namespace/name`
- `401` / `403` — RBAC denial
- `409` — concurrent-modification conflict (retry)
- `503` — Kubernetes client unavailable

### `GET /api/v1/cluster`

Best-effort cluster-wide totals for the dashboard header.

```bash
curl http://localhost:8081/api/v1/cluster
```

```json
{
  "nodes": 12,
  "gpus": 96,
  "gpus_used": 40,
  "gpus_free": 56,
  "utilization_percent": 41.7,
  "gpu_nodes": 8,
  "nodes_free": 4,
  "nodes_partial": 3,
  "nodes_full": 1,
  "kubernetes_version": "v1.29.4",
  "cluster_name": "dgx-prod"
}
```

`ClusterResponse` carries the full GPU
accounting (`gpus_used`/`gpus_free`/`utilization_percent`), GPU-node breakdown
(`gpu_nodes`, `nodes_free`/`nodes_partial`/`nodes_full`), and an optional
`cluster_name` in addition to the basic `nodes`/`gpus`/`kubernetes_version`.
Both the node list and version query are best-effort: if RBAC is insufficient or the call fails, `kubernetes_version` is reported as `"unknown"` and counts fall back to `0`. The endpoint does not surface errors for these sub-queries.

### `WS /api/v1/jobs/{namespace}/{name}/ws`

Per-job WebSocket proxy. The browser dashboard's per-job detail page uses this to subscribe to the same realtime message stream the controller pod publishes (e.g. `realtime_metrics`, `credit_phase_progress`, `worker_group_stats`), so KPI tiles update at the controller's emit cadence (~1Hz) instead of the page's REST poll interval.

The proxy is transparent: it does not subscribe on the client's behalf. After the WS opens, the browser sends the controller's standard subscribe frame:

```json
{"type": "subscribe", "message_types": ["realtime_metrics"]}
```

…and from then on receives upstream frames verbatim.

**Topology**

```mermaid
flowchart LR
    browser[browser<br/>job-detail page] -->|WS /api/v1/jobs/{ns}/{name}/ws| op[operator<br/>results-server]
    op -->|reads CR status.jobSetName| api[Kubernetes API]
    op -->|WS controller-svc:API_SERVICE/ws| ctl[controller pod]
```

The results server looks up the AIPerfJob CR's `status.jobSetName`, derives the controller pod's headless-service DNS name, and opens a WebSocket to `ws://<controller-dns>:<API_SERVICE>/ws`. Two async pumps then bridge frames in both directions until either side closes.

**Refusal close codes**

The proxy refuses connections with private-use (`4xxx`) WebSocket close codes so the browser can distinguish causes:

| Code | Meaning |
|---:|---|
| `4503` | Operator's Kubernetes API client is not yet initialized (lifespan startup race). Retrying after a moment is correct. |
| `4404` | The CR has no `status.jobSetName` yet — either the job is still being created or it doesn't exist. The dashboard only opens this WS when `phase === 'running'`, so this should be rare. |
| `4502` | Upstream WS to the controller pod failed (DNS, connection refused, timeout). Typically means the controller pod isn't running. |
| `1000` | Normal close (either side hung up). |


---

## Results (file serving)

All file-serving endpoints read from the shared results PVC mounted at `AIPERF_RESULTS_DIR` (default `/data`). Files are laid out as `<namespace>/<job_id>/<epoch>/<filename>`, where `<epoch>` is a decimal-seconds run directory and a sibling `latest.txt` names the newest one.

### `GET /api/v1/results`

List every namespace/job directory with at least one stored file.

```bash
curl http://localhost:8081/api/v1/results
```

```json
{
  "jobs": [
    {
      "namespace": "my-benchmarks",
      "job_id": "aiperf-bench-7f2a",
      "file_count": 8,
      "total_size_bytes": 24837211,
      "model": "meta-llama/Llama-3.1-70B",
      "endpoint": "http://llama:8000/v1/chat/completions"
    }
  ]
}
```

`model` and `endpoint` are lifted from the run's persisted `job_spec.json` and are `null` when that file is missing or unreadable. Returns an empty `jobs` list (not a 404) if the PVC base directory doesn't exist yet.

`file_count` and `total_size_bytes` count the latest run directory's own files only — the readiness marker excluded, dotfiles included, and no subdirectory descended. A job whose latest run holds only `checkpoints/` files is therefore not listed, and one whose run directory cannot be scanned is skipped rather than failing the listing.

### `GET /api/v1/results/{namespace}/{job_id}/runs`

List every stored run epoch for one job, newest first, with `latest_epoch` naming the current `latest.txt` target (`null` when the job has no runs yet).

```bash
curl http://localhost:8081/api/v1/results/my-benchmarks/aiperf-bench-7f2a/runs
```

### `GET /api/v1/results/{namespace}/{job_id}/runs/{epoch}`

List all result files for one run epoch.

```bash
curl http://localhost:8081/api/v1/results/my-benchmarks/aiperf-bench-7f2a/runs/1777472025
```

```json
{
  "namespace": "my-benchmarks",
  "job_id": "aiperf-bench-7f2a",
  "ready": true,
  "summary_available": true,
  "summaryFilename": "profile_export_aiperf.json",
  "consoleFilename": "profile_export_console.txt",
  "per_record_filename": "profile_export.jsonl",
  "server_metrics_filename": "server_metrics_export.json",
  "files": [
    {
      "name": "profile_export_aiperf.csv",
      "stored_name": "profile_export_aiperf.csv.zst",
      "size_bytes": 381220,
      "compressed": true,
      "mtime_epoch": 1777472025
    },
    {
      "name": "inputs.json",
      "stored_name": "inputs.json",
      "size_bytes": 4812,
      "compressed": false,
      "mtime_epoch": 1777472025
    }
  ]
}
```

The `name` field is the **display name** (zstd suffix stripped); use it as the `{filename}` path parameter on the download endpoint. `stored_name` is the actual file on disk. `ready` reflects the sidecar's readiness marker; `summary_available` says whether the `profile_export` quick-export alias will resolve for this run.

The file-listing fields above are snake_case; `summaryFilename` and `consoleFilename` are camelCase.

The listing covers the run directory's own files plus the `checkpoints/` and `logs/` subtrees; no other subdirectory is enumerated. The readiness marker is never listed. Before the marker exists, only the `checkpoints/` subtree is listed, so a caller can follow a run's checkpoints while it is still processing.

During a Kubernetes run with a positive checkpoint interval, the controller publishes `checkpoints/profile_export_partial.json` independently of per-request export enablement; with per-request export enabled it additionally exposes `checkpoints/<prefix>.jsonl`. The `checkpoints/` subtree is reserved: `artifacts.records_path` may not be `checkpoints` or any path beneath it, and a custom `artifacts.prefix` changes only the live JSONL basename. One `AIPERF_RECORD_CHECKPOINT_INTERVAL` parser controls worker partial-chunk, live request, and compact partial-checkpoint writes (default 30 seconds, finite, nonnegative, and at most 3600; zero disables and a negative value is rejected). Complete JSON lines are recoverable before readiness; an incomplete trailing line is not. The controller owns the live merged file and a hard link to it; worker groups deliver canonical rows after the same metadata join used by final export, over the authenticated, acknowledged checkpoint stream. The stream does not turn an interrupted benchmark into a completed one or reconstruct its aggregate report. Checkpoint queue or transport failures mark the checkpoint degraded with a warning and a `request_checkpoint_incomplete` report error while canonical inference export continues. The first rejected row makes degradation sticky and suppresses a valid closing receipt; only the complete-line prefix remains recoverable. Checkpoint-only failure does not by itself make final readiness partial. Empty runs remove the alias, and every successful readiness commit retires only the live per-request alias so completed downloads do not include it, including after saturated or failed writer close; the compact partial snapshot remains available alongside the top-level export. A retirement failure makes the run fail instead of reporting success; failed publication leaves the live checkpoint available for recovery. The compact partial snapshot carries `partial`, `written_ns`, run-wide record counters, optional `start_ns`/`end_ns`, and per-phase counter rows, not a partial metrics export. Its first generation publishes even before records arrive; later generations replace atomically only when the total count changes, preserving file and mtime on idle polls. Publication failure is advisory and does not fail the benchmark. Checkpoint downloads are streamed without `Content-Length` so live growth remains valid; the results listing and download routes impose no additional checkpoint-size cap.

The native logger writes the run's captured output to `logs/aiperf.log`; listing `logs/` lets a user whose pods were TTL-reaped pull that output with `aiperf kube results` (see [`logs.md`](logs.md)).

**Status codes**

- `200` — success
- `400` — `namespace` / `job_id` failed RFC 1123 path-parameter validation (this is how encoded traversal attempts are rejected)
- `404` — no run directory `<namespace>/<job_id>/<epoch>/` exists
- `422` — `{epoch}` does not match the epoch allowlist

### `GET /api/v1/results/{namespace}/{job_id}/runs/{epoch}/{filename}`

Download a single result file. The server handles content negotiation automatically based on `Accept-Encoding`.

The lookup tries `<filename>.zst` first, then `<filename>` as-is. `namespace` and `job_id` are validated as RFC 1123 names before any path join (`400` on failure), and the resolved file path must stay under the run directory. Final artifacts are gated on the readiness marker: requesting one before the sidecar has written that marker returns `404` with a "results archive entry is unavailable" message. Checkpoint artifacts are exempt from the gate, and the marker file itself is not downloadable.

`{filename}` is a path-style parameter, so files inside the run's allowlisted subdirectories (e.g. checkpoints) are addressable with their relative path — exactly the `name` the listing endpoint returned.

**Content negotiation for stored `.zst` files**

| Client `Accept-Encoding` | Response `Content-Encoding` | Server action |
|--------------------------|-----------------------------|---------------|
| `zstd` or a wildcard that allows it | `zstd` | Stream raw bytes unmodified |
| `gzip` or a wildcard that allows it, when zstd is not accepted | `gzip` | Decompress zstd, recompress as gzip on the fly |
| identity allowed, or header absent | absent | Decompress zstd to identity |
| all available encodings refused | n/a | Return `406 Not Acceptable` |

**Content negotiation for stored raw files**

The native results server selects the best encoding the client accepts (identity by default). An `Accept-Encoding: *` wildcard accepts both zstd and gzip, with explicit encoding values taking precedence (for example, `*;q=1, zstd;q=0` selects gzip). `Content-Encoding` is set only if the server is recompressing; otherwise it's omitted.

If every available encoding is rejected, the server returns `406 Not Acceptable`. This includes `*;q=0`, which also rejects identity unless explicitly allowed (for example, `*;q=0, identity;q=1`). An absent header keeps the default identity response. These rules also apply to the sanitized `job_spec.json` response.

**Response headers (both paths)**

- `Content-Disposition: attachment; filename="<display-name>"` (switched to the RFC 5987 `filename*=UTF-8''…` form for non-ASCII names)
- `X-Filename: <display-name>`
- `Cache-Control: no-store` and `Pragma: no-cache`
- `Content-Type` derived from the display name's suffix: `text/csv`, `application/json`, `application/x-ndjson`, `application/vnd.apache.parquet`, `image/png`, else `application/octet-stream`

```bash
# Native zstd — smallest over the wire
curl -H "Accept-Encoding: zstd" \
  http://localhost:8081/api/v1/results/my-benchmarks/aiperf-bench-7f2a/runs/1777472025/profile_export_aiperf.csv \
  --output profile.csv.zst

# Let curl transparently decompress gzip
curl --compressed \
  http://localhost:8081/api/v1/results/my-benchmarks/aiperf-bench-7f2a/runs/1777472025/profile_export_aiperf.csv \
  -o profile.csv
```

**Status codes**

- `200` — stream begins (note: errors mid-stream surface as truncated bodies, not HTTP errors)
- `400` — invalid `namespace` / `job_id` path parameter
- `404` — run directory missing, results not yet marked ready, or neither `<filename>` nor `<filename>.zst` found
- `406` — the `Accept-Encoding` header refuses every available encoding (for example `*;q=0` without an explicit identity allowance); no file body and no `Content-Encoding` are returned
- `422` — `{epoch}` does not match the epoch allowlist

### `GET /api/v1/results/{namespace}/{job_id}/runs/{epoch}.zip`

Stream the whole run epoch as a ZIP64 bundle, `Content-Disposition`-named after the run. Also gated on the readiness marker (`404` before it exists). Result and sweep artifact ZIPs have no total payload-size ceiling: bounded source reads and a bounded pipe apply backpressure when the client stops reading. Raw/zstd companions produce exactly one display-named member. Files are snapshots of their open-time length; truncation, corrupt compression, or a missing source aborts the response body instead of finalizing a partial archive. Clients must require a complete central directory before accepting a bundle. Disconnecting cancels the producer.

ZIP payload memory does not scale with file size; entry names and central-directory metadata still scale with file count. Zstd decoder windows remain bounded to 128 MiB. The credential-bearing `job_spec.json` document retains a 4 MiB stored/decoded redaction bound; an oversized spec aborts the bundle rather than exposing unredacted bytes. These ZIP rules do not remove the separate limits on individual download or JSON-query routes.

### `GET /api/v1/results/{namespace}/{job_id}/runs/{epoch}/profile_export`

Quick-export alias for that run's summary JSON, so a caller does not need to know whether the artifact prefix changed the filename. Takes one query parameter, `format`, constrained to `json` (it exists so csv/parquet shortcuts can be added without a new route).

---

## Analytics (runs-index backed)

All analytics endpoints return `503` with message `"Analytics engine not initialized"` if the results-server lifespan hook has not yet populated the DB handle. The exception is `/analytics/scatter`, which checks `runs_index.is_open()` itself and returns an empty `entries` list rather than an error, so a cold dashboard renders an empty chart instead of a failure banner.

Analytics leaderboard and history queries support the six indexed comparison metrics (`request_throughput`, `request_latency`, `time_to_first_token`, `output_token_throughput`, `output_token_throughput_per_user`, and `inter_token_latency`) and `avg`, `p50`, or `p99` statistics. Unsupported metric/stat combinations return an empty response without scanning artifact summaries.

`/analytics/leaderboard`, `/history`, `/compare`, and `/summary` are backed by the `runs_index` SQLite store (`.aiperf_index.sqlite`) — flat-column SELECTs against indexed rows, with a zstd-compressed `metrics_json` blob for full-summary access. The cold-start cost (one PVC walk) moves to the operator's startup bootstrap; subsequent supported queries use the index and retain disk fallback + lazy backfill when the index is stale.

### `GET /api/v1/analytics/leaderboard`

Rank every run by a metric.

**Query parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `metric` | string | `request_throughput` | Metric to rank by (e.g. `request_throughput`, `request_latency`) |
| `stat` | string | `avg` | Statistic: `avg`, `p50`, or `p99` |
| `order` | string | `desc` | Sort order (`asc` or `desc`) |
| `limit` | int | `20` | Max results, `[1, 1000]` |
| `epoch` | string? | `None` | Restrict to one run epoch; `None` = latest per `(namespace, job)` |

```bash
curl "http://localhost:8081/api/v1/analytics/leaderboard?metric=request_throughput&stat=avg&limit=5"
```

```json
{
  "metric": "request_throughput",
  "stat": "avg",
  "order": "desc",
  "entries": [
    {
      "namespace": "my-benchmarks",
      "job_id": "aiperf-bench-7f2a",
      "epoch": "1777472025",
      "value": 1842.3,
      "unit": "requests/sec",
      "start_time": "2026-04-22T14:08:11Z",
      "end_time":   "2026-04-22T14:13:45Z",
      "model": "meta-llama/Llama-3.1-70B",
      "endpoint": "http://llama:8000/v1/chat/completions"
    }
  ]
}
```

Every entry field except `namespace` and `job_id` is nullable. The dashboard's leaderboard page requests `limit=1000` and filters client-side, so a caller that relies on the `20` default will see a shorter list than the UI does.

### `GET /api/v1/analytics/history`

Return metric values over time, optionally filtered by model or endpoint.

**Query parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `metric` | string | `request_throughput` | Metric to track |
| `stat` | string | `avg` | Statistic: `avg`, `p50`, or `p99` |
| `model` | string? | `None` | Filter by model name (substring match) |
| `endpoint` | string? | `None` | Filter by endpoint URL (substring match) |
| `namespace` | string? | `None` | Filter by Kubernetes namespace |
| `limit` | int | `100` | Max results, `[1, 10000]` |
| `epoch` | string? | `None` | Restrict to one run epoch; `None` = latest per `(namespace, job)` |

```bash
curl "http://localhost:8081/api/v1/analytics/history?metric=request_latency&stat=p99&model=Llama&limit=50"
```

```json
{
  "metric": "request_latency",
  "stat": "p99",
  "entries": [
    {
      "namespace": "my-benchmarks",
      "job_id": "aiperf-bench-7f2a",
      "epoch": "1777472025",
      "value": 412.7,
      "unit": "ms",
      "start_time": "2026-04-22T14:08:11Z",
      "model": "meta-llama/Llama-3.1-70B",
      "endpoint": "http://llama:8000/v1/chat/completions"
    }
  ]
}
```

`HistoryEntry` carries no `end_time` — that field exists only on the leaderboard rows.

### `GET /api/v1/analytics/scatter`

Return all four dashboard scatter metrics for every indexed run in a single SQLite query. Takes no parameters.

```bash
curl http://localhost:8081/api/v1/analytics/scatter
```

```json
{
  "entries": [
    {
      "namespace": "my-benchmarks",
      "job_id": "aiperf-bench-7f2a",
      "epoch": "1777472025",
      "model": "meta-llama/Llama-3.1-70B",
      "request_throughput_avg": 1842.3,
      "request_latency_p99": 412.7,
      "time_to_first_token_avg": 38.1,
      "output_token_throughput_avg": 21504.6
    }
  ]
}
```

Entries are ordered newest epoch first. Every metric field is nullable. If the runs index is closed or the query raises, the endpoint returns `{"entries": []}` with `200` rather than an error.

### `GET /api/v1/analytics/compare`

Pull a side-by-side comparison of named jobs across a set of metrics. The response pivots the runs-index rows into `(metric, stat, unit, values={namespace/job_id: value})` entries for the UI.

**Query parameters**

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `jobs` | list[string] | required | Repeat the parameter once per job ID |
| `metrics` | list[string]? | `DEFAULT_COMPARE_METRICS` | Repeat the parameter; defaults to key performance metrics |
| `epoch` | string? | `None` | Restrict every job to one run epoch; `None` = latest per job |

```bash
curl "http://localhost:8081/api/v1/analytics/compare?jobs=aiperf-bench-7f2a&jobs=aiperf-bench-9d4c&metrics=request_throughput&metrics=request_latency"
```

```json
{
  "job_ids": ["aiperf-bench-7f2a", "aiperf-bench-9d4c"],
  "metrics": ["request_throughput", "request_latency"],
  "entries": [
    {
      "metric": "request_throughput",
      "stat": "avg",
      "unit": "requests/sec",
      "values": {
        "my-benchmarks/aiperf-bench-7f2a": 1842.3,
        "my-benchmarks/aiperf-bench-9d4c": 1790.8
      }
    }
  ]
}
```

For each metric, the server emits one entry per stat (`avg`, `p50`, `p99`), plus a `meta` block alongside `entries`. Entries where no job has a value are omitted. Value keys are `namespace/job_id` when a namespace is known, otherwise just the job ID.

Passing a bare job name that matches runs in more than one namespace returns `409` with the ambiguous candidates listed; re-request using `namespace/job` syntax.

### `GET /api/v1/analytics/summary/{namespace}/{job_id}`

Return the full aggregated summary for one job (as a raw JSON object; the shape is driven by the run's metrics). Accepts an optional `?epoch=` query parameter; omitted, it follows `latest.txt`. Endpoint and dataset credentials in the embedded input config are redacted before the body is returned.

```bash
curl http://localhost:8081/api/v1/analytics/summary/my-benchmarks/aiperf-bench-7f2a
```

**Status codes**

- `200` — summary found
- `400` — `namespace` / `job_id` failed RFC 1123 path-parameter validation
- `404` — no summary data for that `namespace/job_id`

### `GET /api/v1/index`

Return the full job index used for fast lookups, keyed by `<namespace>/<job_id>`. It is backed by the runs-index SQLite store. The shape is a dict of index rows consumed by the dashboard.

```bash
curl http://localhost:8081/api/v1/index
```

### `GET /api/v1/config/{namespace}/{job_id}`

Return the original CR spec/config used to run a job. The server tries four sources in order (first hit wins) and records which one it used:

1. **Index** (`source: "index"`) — fast path, served from the runs-index SQLite cache.
2. **Standalone spec file** (`source: "file"`) — `<base>/<namespace>/<job_id>/job_spec.json` on the PVC.
3. **Summary extraction** (`source: "summary"`) — pulls `input_config` out of the aggregated summary if the spec wasn't persisted separately.
4. **Live CR** (`source: "cr"`) — fetches `spec` from the apiserver, covering running jobs whose artifacts haven't been persisted yet. Skipped entirely when `?epoch=` is set, since a pinned historical epoch must not be answered with the current CR.

Specs from all four sources have endpoint credentials redacted before being returned.

Accepts an optional `?epoch=` query param (default: follow latest).

```bash
curl http://localhost:8081/api/v1/config/my-benchmarks/aiperf-bench-7f2a
```

```json
{
  "source": "file",
  "spec": {
    "benchmark": {
      "model": ["meta-llama/Llama-3.1-70B"],
      "endpoint": {"url": "http://llama:8000/v1/chat/completions"}
    }
  }
}
```

**Status codes**

- `200` — config found via one of the four sources
- `400` — `namespace` / `job_id` failed RFC 1123 path-parameter validation
- `404` — none of the sources had data for that `namespace/job_id`

---

## Auth / security

Read-only results-server routes do not authenticate individual HTTP requests. Mutating routes are disabled by default and require an explicit bearer token when enabled.

- **Mutating-route gate.** `POST /api/v1/jobs`, `POST /api/v1/jobs/{namespace}/{name}/cancel`, and `POST /api/v1/sweeps` return `403` unless `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED=true` is set on the results-server. When enabled, `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN` must also be set — an enabled-but-tokenless server also returns `403` — and callers must send `Authorization: Bearer <token>`; a missing, non-bearer, or mismatched credential returns `401`. The token comparison is constant-time. `POST /api/v1/validate` is not gated. Note that `POST /admin/index/rebuild` is separately **disabled** on the results-server: it applies the same token gate and then returns `503` — the index is rebuilt automatically at operator startup.
- **Env var aliases.** The results server parses these settings at process startup. `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED` and `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN` are the preferred, higher-precedence aliases; `AIPERF_MUTATING_ROUTES_ENABLED` and `AIPERF_MUTATING_ROUTES_TOKEN` remain compatibility aliases. An invalid configuration never grants mutation authority.
- **Helm configuration.** The bundled chart does **not** template these variables — there is no `resultsServer.mutatingRoutes` value and no token-secret projection. Set `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED` and `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN` directly on the `results-server` container (e.g. via a deployment patch or a customized chart template).
- **First-party callers.** Clients must send the configured token as `Authorization: Bearer <token>` on protected POST requests. Note the rebuild route always returns `503` on the results-server once past the token gate; only a fresh bootstrap in the operator's writer process rebuilds the index, so restart the operator pod instead. The browser dashboard *does* expose create/cancel controls: it prompts for the bearer token, holds it in `sessionStorage` for the tab's lifetime, and sends it on those POSTs (the dashboard's `mutatingFetch` and token modal). A `401` clears the stored token and re-prompts. `aiperf kube` and `kubectl` remain the token-free paths, since they talk to the apiserver directly rather than through the results-server.
- **In-cluster RBAC.** The sidecar uses its ServiceAccount token to call the Kubernetes API. Every `/api/v1/jobs/*` and `/api/v1/cluster` call runs with those permissions, so `list aiperfjobs`, `get pods`, `patch aiperfjobs/spec`, and `list nodes` must be granted in the operator's ClusterRole. RBAC failures surface as `401` / `403` propagated from the Kubernetes API client.
- **Network isolation.** The Service is typically `ClusterIP` only. External access is expected to come via `kubectl port-forward` (trusted user), `aiperf kube dashboard` (trusted user), or an ingress controller. Add a `NetworkPolicy` if your cluster requires stricter pod-to-pod controls.
- **Path traversal.** File-serving endpoints resolve every `{namespace}/{job_id}/{filename}` under the results directory and reject resolved paths that escape the base (`404`). Callers cannot read files outside the PVC.

Do **not** expose the results server directly to the public internet without a proxy that enforces authentication in front of the read-only routes too.
