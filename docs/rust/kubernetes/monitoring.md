---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Monitoring and Troubleshooting
---

# Monitoring and Troubleshooting

AIPerf provides several tools for monitoring running benchmarks, diagnosing problems, and retrieving logs. This guide covers how to use each one.

---

## Results-server connection failures

For dashboard/API resets or `503` responses during heavy client use, check the
results-server logs for connection-cap warnings. With debug logging enabled,
handler deadlines and socket/header failures are also reported. The
[results API connection limits](results-api.md#connection-limits-and-ingress-settings)
explain admission, probe headroom, ingress idle settings, and safe reconnection.
These limits belong to the results/dashboard listeners, not the benchmark
controller's own progress listener.

## Attaching to a Benchmark

The `attach` command connects to a running benchmark via port-forward and streams live progress updates via WebSocket:

```bash
aiperf kube attach
```

`aiperf kube profile` follows the run automatically after deploying unless you
pass `--detach`, but in operator mode (the default) it polls the AIPerfJob CR
rather than port-forwarding. Use `attach` to get the WebSocket progress stream,
to reconnect after detaching, or to watch from a different terminal.

Attach to a specific job:

```bash
aiperf kube attach my-benchmark
```

Press **Ctrl+C** to detach. This only closes your local stream; the benchmark
keeps running in the cluster. To stop the benchmark, run `aiperf kube cancel
<job>`, which patches `spec.cancel: true` so the operator tears down the JobSet
and stamps `status.phase=Cancelled`.

---

## CR snapshots and polling

The native operator samples `/api/metrics` and `/api/progress` on non-terminal
monitor ticks. REST/dashboard polling can read `status.liveMetrics.metrics`
(flat per-tag statistics) and `status.liveSummary` (curated, rounded summary).
Progress populates `currentPhase`, live `phases`, and the top-level
`requestsCompleted`, `requestsTotal`, and `requestsPerSecond` fields from the
most recently started phase. `requestsPerSecond` is the phase's completion rate
(all non-cancelled returns, errored ones included) and feeds progress/ETA, not
throughput. The `QPS` printer column projects
`status.summary.request_throughput.avg`, which is the report's
success-denominated `request_throughput` (`request_count / benchmark_duration`);
`ErrRate` projects `status.summary.error_rate`. Read `QPS` and `ErrRate` together: a
run whose completions are mostly errors shows a high `ErrRate` and a `QPS` that
counts only successful work. Snapshots can be absent during startup or stale
during a controller outage; a fetch failure does not fail the benchmark.
Completion owns terminal results and stops live publication.

The native operator mirrors the controller's `system_state` onto live
`status.subPhase` on non-terminal ticks. It does not publish live
`status.serverMetrics` or the `aiperf.nvidia.com/controller-heartbeat`
annotation, so `status.serverMetrics` stays
absent on every job the native control plane creates and the dashboard's
non-WebSocket fallback panel renders nothing for a running benchmark. No native
surface publishes live server metrics either — the controller API has no
server-metrics route — so read server-side metrics from the run's
`server_metrics_export.json` once the benchmark completes.

The controller API's route table is closed: `POST /api/shutdown`, `GET
/healthz`, `GET /readyz`, `GET /api/status`, `GET /live-view`, `GET /api/metrics`,
`GET /api/progress` and `GET /metrics` (Prometheus text exposition), and nothing
else. The WebSocket upgrade at `GET /ws` is handled before that table is
consulted: `aiperf.live.view.v1` selects the versioned projection; no subprotocol
selects filtered lifecycle/KPI messages. The latter explicitly refuses live
server-metric subscriptions.

`/healthz` backs the controller container's startup and liveness
probes; the operator mirrors progress annotations (`aiperf.nvidia.com/progress-*`
and `system-state`) onto the JobSet and AIPerfJob. The native controller does
not serve Python AIPerf's `GET /api/debug/pod-states` or
`GET /api/debug/worker-startup-states` routes.

The native controller reports no pod-state census: `/api/progress` emits the
nine `workers` keys as zeros because the native event stream carries group
health rather than a per-worker census, and the operator withholds an all-zero census so it cannot erase the declared count.
`status.workers` therefore carries the operator's bootstrap `{ready, total}`
estimate derived from JobSet pod readiness. Read it with
`kubectl get aiperfjob -o json`. Those counts are aggregate, not per-worker
entries; per-worker detail lives in the live-view worker table and in the
worker pods' logs.

## CLI-side watchdog while following a job

A foreground `aiperf kube profile` runs a watchdog alongside the follow. It
polls the submitted job's Pods, the namespace's Events, the cluster's Nodes, and
the cluster's Namespaces, and reports structured findings on stderr as they
appear, so a startup blocker is visible while the run is still in progress
instead of only after it fails. `aiperf kube debug` remains the one-shot
evidence snapshot; the watchdog is the continuous monitor.

Findings are presentation only: they never change the run's outcome or exit
code, which the operator's CR verdict still owns. A failed Pod or Event read is
never fatal — the watchdog treats missing data as "not available yet" and
retries on the next poll. The node-capacity and stale-namespace checks run once
each; when the API refuses cluster-scope access the watchdog says so once on
stderr and keeps the rest of the monitor running.

Reported conditions:

- **Pod phase transitions** — each change with the time spent in the previous
  phase.
- **Pods stuck Pending** — a warning after
  `AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS` (default 30s) and a critical
  finding after `AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS`
  (default 90s).
- **Crash loops** — a restart-count increase, and a critical finding once the
  count reaches `AIPERF_K8S_WATCHDOG_CRASHLOOP_RESTART_THRESHOLD` (default 2).
- **Container states** — `CrashLoopBackOff`, `ImagePullBackOff`, `ErrImagePull`,
  `ErrImageNeverPull`, `CreateContainerConfigError`, `InvalidImageName`,
  `OOMKilled`, exit 137 (SIGKILL), and other non-zero exits.
- **Events** — `FailedScheduling` (critical when the message reports
  insufficient resources), `FailedMount`, `FailedAttachVolume`, `BackOff`,
  `Evicted`, and `Killing`.
- **Node capacity** — the cluster's allocatable NVIDIA GPU total, once per run
  (reported only when GPUs are present).
- **Stale namespaces** — a warning when more than two leftover `aiperf-*`
  namespaces exist. A namespace counts as stale only when it carries the
  `aiperf-` prefix, is neither the monitored namespace nor `aiperf-system`,
  publishes a creation timestamp, and is at least an hour old, so a benchmark
  that is starting right now is never reported as leftover. The finding names
  the exact namespaces with their UIDs; confirm the identity before acting on
  one. `aiperf kube cleanup` deletes the finished benchmark workloads *inside*
  the namespace — it does not delete the namespace itself — so use
  `kubectl delete namespace` only when the namespace should go too:

  ```bash
  kubectl get ns aiperf-bench-old -o jsonpath='{.metadata.uid}'   # expect the reported UID
  aiperf kube cleanup --namespace aiperf-bench-old --force         # remove its finished workloads
  kubectl delete namespace aiperf-bench-old                        # or remove the namespace itself
  ```

Each finding is emitted once per condition; a periodic status line follows
`AIPERF_K8S_WATCHDOG_STATUS_INTERVAL_SECONDS` (default 10s), and the poll cadence
is `AIPERF_K8S_WATCHDOG_POLL_INTERVAL_SECONDS` (default 5s). Event checks run
every `AIPERF_K8S_WATCHDOG_EVENT_CHECK_INTERVAL_TICKS` polls (default 3).

The pending, pending-critical, and crash-loop variables are the same ones the
operator reads from its own container (`AIPERF_K8S_WATCHDOG_*` in
[Environment Variables](../../environment-variables.md)); exporting one in
your shell tunes the CLI-side watchdog only, and setting it on the operator
Deployment tunes the operator only. The poll, status, and event-check intervals
are CLI-side only — the operator's `WatchdogSettings` reads none of them.

## Listing Jobs

See all benchmark jobs and their status:

```bash
aiperf kube list
```

```
my-benchmarks	AIPerfJob	qwen3-benchmark	Running
my-benchmarks	AIPerfJob	llama-throughput	Completed
my-benchmarks	AIPerfSweep	isl-sweep	Running
```

Each line is tab-separated `NAMESPACE`, `KIND`, `NAME` and `PHASE`, with no
header row. Jobs, sweeps and direct-mode JobSets are listed. When nothing
matches, the command prints `No AIPerf jobs found` (naming the phase filter, if
any). Use `--json` for the full redacted resources.

### Filter by Status

```bash
aiperf kube list --running
aiperf kube list --completed
aiperf kube list --failed
```

Only one filter may be given at a time. Each flag matches only its exactly named phase. `Cancelled` is terminal but
matches none of the three flags, so use unfiltered `aiperf kube list` to see a
cancelled run.

### Wide Output

Append the model name, redacted endpoint URL, and error message columns:

```bash
aiperf kube list --wide
```

### Live Refresh

Watch the list with automatic updates:

```bash
aiperf kube list --watch
aiperf kube list --watch --interval 10
```

The watch starts by listing the existing inventory, so benchmarks that were
already running or finished before the watch opened are reported. The baseline
is framed by three barrier record types, which carry no object:

| Record | Meaning |
| --- | --- |
| `{"type":"INITIAL"}` | The initial inventory baseline follows. |
| `{"type":"RESYNC"}` | The watch fell behind and is re-baselining; discard previous state. |
| `{"type":"SYNCED"}` | The baseline finished; every object that existed at each collection's snapshot **and matches the active namespace, job ID, and phase selectors** has been reported. Operator-owned JobSets are excluded. |

Each listed object in the selected view is printed as an `ADDED` record between
the opening barrier and `SYNCED`; operator-owned JobSets are never printed. The
watch then resumes from the listing's snapshot, so nothing
created between the listing and the watch is missed. A large inventory is paged
through the API server rather than refused. A continuation-page failure,
including 404 or an expired-token 410, aborts the baseline before `SYNCED` and
does not open a watch from partial state. Only an initial LIST 404 has the
baseline-absence meaning; if every collection is absent that way, the watch
fails without `SYNCED`. A watch-open or streamed 404 ends only that collection
for the current window. Later windows re-probe absent collections, and a CRD
first installed after the baseline emits ordinary live `ADDED` records under
the live budget, not a new baseline or barrier.

#### Barrier records and `RESYNC`

`INITIAL` and `RESYNC` are **full invalidation barriers**, not objects. A
consumer that tracks state must discard its entire previous inventory when it
sees one, then rebuild from the `ADDED` records that follow, and only trust the
result once `SYNCED` arrives — without `SYNCED` the baseline is partial.

A watch that falls behind the API server's retained history (an expired
`resourceVersion`, HTTP 410) cannot resume without a gap. Instead of silently
skipping the gap, the watch prints `RESYNC` and re-lists every collection:

- Objects you already saw are printed again, so duplicate `ADDED` records are
  normal and must be treated as upserts.
- Objects deleted while the watch was disconnected are **not** reported with
  `DELETED`. The barrier is what removes them: anything not re-added between
  `RESYNC` and `SYNCED` no longer exists in the selected view (the
  `--running`, `--completed` and `--failed` filters narrow what is re-added).
- The three collections (jobs, sweeps, and direct JobSets) are re-listed
  independently, so their snapshots are not cross-collection consistent. Treat
  each `ADDED` as authoritative for its own object.

The phase filters also apply to live events. With `--running`, `--completed`,
or `--failed`, an object that changes out of the selected phase produces no
matching live record, so a stateful consumer can retain its previous row
indefinitely; only a `RESYNC`, if one occurs, clears it. Use an unfiltered watch
when maintaining lifecycle state.

In the default text output the barriers print as `#` comment lines; object
records keep the `TYPE\tNS\tKIND\tNAME\tPHASE` shape. Use `--json` when you need
to inspect the envelopes directly.

---

## Reading Logs

Get logs from all pods associated with a benchmark:

```bash
aiperf kube logs
```

### Specific Job

```bash
aiperf kube logs my-benchmark
```

### Specific Container

The controller pod runs the native `controller` plus the native
`results-sidecar`. Each worker pod runs one native `worker-group`. To see logs
from a specific container:

```bash
aiperf kube logs --container controller
```

### Follow Logs in Real-Time

```bash
aiperf kube logs -f
```

### Last N Lines

```bash
aiperf kube logs --tail 100
```

### Save Logs to Files

Save all pod logs to a directory (one file per pod):

```bash
aiperf kube logs --output ./my-logs
```

The closing line counts what actually reached disk (`Saved logs for 7 of 8
pod(s) to ./my-logs/logs/`). When nothing was written the closing line is a
warning, not a success.

### Exit Codes in Scripts

`attach` and `logs` exit `1` when the benchmark you named does not exist, so
they work as CI existence checks. A benchmark that exists but has no pods left
(TTL-collected) still exits `0`. Pass `--ignore-not-found` — same spelling and
meaning as `kubectl`'s — to force exit `0` for a missing benchmark in teardown
scripts. The other addressing commands (`cancel`, `delete`, `shutdown`, `debug`,
`list`) always exit `0`; see the [exit-code
convention](workflow.md).

---

## Debugging Failed Benchmarks

The `debug` command takes a one-shot diagnostic snapshot of your deployment:

```bash
aiperf kube debug -n my-benchmarks
```

It collects:

- **AIPerf resources** -- Each matching AIPerfJob, AIPerfSweep, and direct-mode JobSet with its phase and a `classification` (`active`, `completed`, `failed`, or `unknown`)
- **Pods, events, and nodes** -- Pod failure classification (including indeterminate readiness), recent events, and node pressure, with tail logs from the job's pods
- **Benchmark diagnostics** -- When `--job-id` targets a specific job, runs the metric detectors in the kube operator's results-flags module over `status.liveMetrics`: high error rate, high tail latency (p99 above a multiple of the average), and a stalled job (Pending too long, or Running with neither throughput nor completed requests). Findings print as `finding <id> [<severity>]: <detail>` under the job and ride the JSON evidence item as `findings`; `status.error` and a `DatasetReady=False` condition are also reported. Thresholds are the `AIPERF_K8S_DIAGNOSIS_*` environment variables (a malformed override fails by name before any cluster read). Nothing is printed when nothing tripped.
- **Status detail** -- With `--verbose`, each resource also carries its `status` and `conditions` (visible with `-o json`)

### Debug a Specific Job

```bash
aiperf kube debug --job-id my-benchmark
```

### JSON Output

Emit the collected resources and evidence for machine consumption:

```bash
aiperf kube debug --job-id my-benchmark --verbose -o json
```

### All Namespaces

Scan every namespace that has AIPerf deployments:

```bash
aiperf kube debug --all-namespaces
```

### Sample Output

```
diagnostics: pods=2 events=3 nodes=2
diagnostics: jobsets=1 logs=2 classified_failures=0 indeterminate=0
AIPerfJob my-benchmark phase=Running classification=active
  finding <id> [<severity>]: <detail>
```

See [Debug Command](debug-command.md) for the collection limits.

---

## Pre-Flight Checks

Before deploying, validate that the cluster is ready:

```bash
aiperf kube preflight
```

It runs these checks in order, and stops early only if cluster connectivity
fails:

- Cluster connectivity and Kubernetes version
- Namespace exists (AIPerf never creates it)
- RBAC permissions in the target namespace
- JobSet CRD installed and JobSet controller running
- Resource quotas and node resources
- Referenced secrets and image-pull access
- Network policies and DNS resolution
- Endpoint connectivity (when `--endpoint-url` is given)

### With Specific Parameters

```bash
aiperf kube preflight \
  --image nvcr.io/nvidia/aiperf:latest \
  --endpoint-url http://my-server:8000 \
  --workers 20 \
  --namespace my-benchmarks
```

### JSON Output

For CI/CD pipelines:

```bash
aiperf kube preflight -o json
```

Returns a structured JSON object with pass/fail/warn status for each check, suitable for automated gating.

---

## Retrieving Results

After a benchmark completes, get the results:

```bash
aiperf kube results
```

By default this downloads the full results package from the operator's PVC storage (use `--from-pods` to pull from the benchmark pods instead). The results include:

- `profile_export_aiperf.json` -- Summary metrics
- `profile_export.jsonl` -- Per-request timing data
- Server metrics and other exported files

### From the Operator Storage

Even after pods are deleted, results are stored on the operator's PVC. This is the default:

```bash
aiperf kube results my-benchmark
```

### Summary Only

Download only the summary results (faster):

```bash
aiperf kube results --summary-only
```

### Direct From Pods

If you want to fetch results directly from the benchmark's controller pod instead of the operator storage:

```bash
aiperf kube results --from-pods
```

The pod-backed path reads through the Kubernetes API with your kubeconfig
credentials; no local `kubectl` binary is required. Combine it with
`--summary-only` to copy only the summary exports.

### Shut Down After Download

Free up cluster resources by shutting down the native controller after
downloading (only takes effect with `--from-pods`):

```bash
aiperf kube results --from-pods --shutdown
```

### Save to Custom Directory

```bash
aiperf kube results --output ./my-results
```

---

## Common Issues and Solutions

### Expired Local Kubernetes Login

When an interactive `aiperf kube` command receives HTTP 401 or a recognized
`kubectl` logged-out response, it pauses and reloads the selected kubeconfig
until your normal credential provider works again. Complete the usual login
(for example, your OIDC, cloud, or access-proxy login) in another terminal.
AIPerf does not launch the provider or request credentials itself. Press
**Ctrl+C** to stop waiting.

This behavior is limited to terminals with interactive input and output.
Operator pods, in-cluster service accounts, redirected output, and CI fail
immediately so unattended work cannot hang. HTTP 403 is also returned
immediately because it means the authenticated identity lacks RBAC permission,
not that the login expired. Missing credential-provider executables, malformed
plugins, TLS failures, and unreachable API servers remain ordinary errors.

### Pods Stuck in Pending

**Symptom:** `aiperf kube list` shows `Pending` and pods never start.

**Diagnosis:**
```bash
aiperf kube debug --job-id my-benchmark
```

**Common causes:**
- Insufficient resources (CPU, memory, GPU) -- check node capacity in the debug output
- Missing node selectors or tolerations -- pods may be targeting nodes that don't exist
- Kueue quota exhausted -- check your ClusterQueue capacity

In operator mode, inspect the durable startup diagnosis directly:

```bash
kubectl get aiperfjob my-benchmark \
  -o jsonpath='{.status.startupIssue}{"\n"}{.status.conditions[?(@.type=="WorkersReady")]}{"\n"}'
```

Temporary capacity shortages, pending PVC binding, Kueue admission, and unknown
scheduler reasons remain retryable even when `timeoutSeconds: 0`. Stable image,
container-configuration, crash-loop, node-selector, untolerated-taint, and
volume-affinity blockers fail only after the critical startup grace period.
Tune warning and critical thresholds with
`AIPERF_K8S_WATCHDOG_PENDING_THRESHOLD_SECONDS` and
`AIPERF_K8S_WATCHDOG_PENDING_CRITICAL_THRESHOLD_SECONDS` on the operator
container.

### ImagePullBackOff

**Symptom:** Pods fail with `ImagePullBackOff`.

**Fix:** Verify the image exists and pull secrets are configured:
```bash
# Check preflight
aiperf kube preflight --image your-image:tag

# Add pull secrets
aiperf kube profile ... --image-pull-secrets my-registry-secret
```

### OOMKilled

**Symptom:** Worker pods restart with `OOMKilled` status.

**Fix:** Reduce concurrency per worker pod so each pod uses less memory:
```yaml
spec:
  connectionsPerWorker: 50    # reduce from default 100
```

`spec.connectionsPerWorker` is immutable after creation, so changing it means
creating a new AIPerfJob.

The per-pod memory budget is resolved by the process that renders the JobSet, so
it is set on the operator container rather than in the CR. The chart has no
values key for it; patch the Deployment directly:

```bash
kubectl set env -n aiperf-system deploy/aiperf-operator \
  AIPERF_K8S_WORKER_POD_MEMORY=8Gi
```

Per job, `spec.resourceMode` selects the QoS shape: `burstable` (the default)
sets requests without limits so containers are not cgroup-OOM-killed for
exceeding their request, `guaranteed` sets `requests == limits`, and `none`
omits both. It is also immutable after creation.

### Benchmark Timeout

**Symptom:** Job transitions to `Failed` with timeout error.

**Fix:** Increase or disable the timeout:
```yaml
spec:
  timeoutSeconds: 3600    # 1 hour
  # or
  timeoutSeconds: 0       # no timeout
```

### Endpoint Unreachable

**Symptom:** Operator reports endpoint health check failure.

**Diagnosis:** Verify the Dynamo frontend is reachable from inside the cluster:
```bash
kubectl run curl-test --rm -it --image=curlimages/curl -- \
  curl -s http://dynamo-agg-frontend.dynamo-server.svc:8000/v1/models
```

**Fix:** Ensure the Dynamo deployment is healthy (`kubectl get pods -n dynamo-server`), and the URL in your config uses the correct frontend service DNS name: `http://{deploy-name}-frontend.{namespace}.svc:8000/v1`.

### Stale Namespaces

Use `aiperf kube cleanup` for leftover `aiperf-*` namespaces, or delete the
namespace outright:

```bash
aiperf kube cleanup --namespace aiperf-bench-old --force
kubectl delete namespace aiperf-bench-old
```

---

## Web Dashboard

The AIPerf operator includes a built-in web dashboard for comprehensive monitoring and analysis of your benchmarks.

Access it by port-forwarding to the operator:

```bash
kubectl port-forward -n aiperf-system deploy/aiperf-operator 8081:8081
```

Then open [http://localhost:8081](http://localhost:8081) in your browser.

### Dashboard Features

- **Dashboard Tab** -- Overview with KPI cards, active jobs count, and throughput trends across all jobs
- **Jobs Tab** -- Sortable table of all benchmark jobs with phase filters (Running, Completed, Failed, Cancelled)
- **Job Detail Page** -- Live metrics, charts, phase progress bar, and pod status for a single job
- **Sweeps Tab** -- Table of AIPerfSweeps with per-sweep drill-down (variation curves, Pareto, children)
- **Leaderboard Tab** -- Rank benchmark runs by any metric (throughput, latency percentiles, etc.)
- **Compare Tab** -- Side-by-side comparison of multiple jobs to identify performance differences
- **History Tab** -- Time-series charts showing how metrics evolve across all your benchmark runs

See [Web Dashboard](dashboard-ui.md) for the full page-by-page reference.

### Quick Navigation

Use **Ctrl+K** to open the command palette and quickly jump to any job or page. Search by job name or view recent benchmarks.

---

## Operator Prometheus Metrics

The operator container exposes a Prometheus `/metrics` endpoint from an
in-process server in the kube operator's HTTP metrics module. The port is
`AIPERF_METRICS_PORT` (`OperatorConfig.metrics_port`, default **9090**; set
to `0` to disable). This is separate from the results-server on 8081.

```bash
kubectl port-forward -n aiperf-system deploy/aiperf-operator 9090:9090
curl http://localhost:9090/metrics
```

Exposed series:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `aiperf_operator_handler_duration_seconds` | Histogram | `handler` | Wall-clock duration of each instrumented reconcile handler. |
| `aiperf_operator_handler_total` | Counter | `handler`, `outcome` | Reconcile-handler invocations by outcome. |
| `aiperf_operator_completion_claim_races_total` | Counter | — | Lost `try_claim_completion` races (concurrent ticks contending for the completion claim). |

`outcome` is one of four values: `success` (returned normally), `retry` (the
handler asked for a retry, so the engine re-dispatches), `fatal` (the handler
failed permanently, so the engine stops retrying and the CR is stuck), and
`error` (anything else, including cancellation). `retry` and `fatal` are
separated so you can alert on stuck CRs
without false positives from transient apiserver hiccups.

Only reconcile handlers are instrumented; helper functions are not.

### Benchmark Metrics from the Controller Pod

Separately from the operator's own reconcile metrics, each benchmark's
controller serves its live benchmark metrics in Prometheus text exposition
format at `GET /metrics` on its API port (default 9090). The controller pod is
annotated with `prometheus.io/scrape: "true"`, `prometheus.io/port`, and
`prometheus.io/path: /metrics`, so an annotation-based Prometheus scrape config
picks it up. The same metrics are available as JSON from `/api/metrics`, which
the operator samples on each non-terminal monitor tick.

Set `serviceMonitor.enabled=true` in the chart to have a Prometheus Operator
`ServiceMonitor` scrape the Service's `metrics` port at `/metrics`. It is off by
default, and is skipped when `operator.metrics.port` is `0` or when the
`monitoring.coreos.com/v1` CRDs are absent. The repository ships no Grafana
dashboards or `PrometheusRule` alerts.

---

## Related Documentation

- [Getting Started](../../kubernetes/getting-started.md) -- First benchmark walkthrough
- [Kubernetes Configuration](configuration.md) -- All CRD fields and deployment options
- [Production Deployments](production.md) -- CI/CD, Kueue, and GitOps workflows
