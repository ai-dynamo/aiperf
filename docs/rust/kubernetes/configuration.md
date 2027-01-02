---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Kubernetes Configuration
---

# Kubernetes Configuration Reference

This guide covers all the ways to configure AIPerf benchmarks on Kubernetes -- from the AIPerfJob custom resource fields to CLI flags and Helm chart settings.

---

## AIPerfJob Custom Resource

An `AIPerfJob` is a Kubernetes custom resource that tells the operator what benchmark to run. Here is the full structure:

```yaml
apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata:
  name: my-benchmark
  namespace: my-benchmarks  # optional; kubectl uses your current context's namespace when omitted
spec:
  # Benchmark configuration (what to measure)
  benchmark:
    models: ["Qwen/Qwen3-0.6B"]
    endpoint:
      urls: ["http://dynamo-agg-frontend.dynamo-server.svc:8000/v1"]
      streaming: true
    datasets:
      - name: main
        type: synthetic
        entries: 1000
        prompts:
          isl: { mean: 512, stddev: 0 }
          osl: { mean: 128, stddev: 0 }
    phases:
      - name: profiling
        type: concurrency
        concurrency: 50
        requests: 500
    artifacts:
      autoPlot: true
      plotRequired: false

  # Config-v2 envelope field (a sibling of benchmark, not nested inside it)
  plot:
    visualization:
      single_run_defaults: [ttft_over_time]
      single_run_plots:
        ttft_over_time:
          type: scatter
          x: request_number
          y: time_to_first_token
          title: TTFT over time

  # Container image (defaults to the chart/AIPerf image when omitted)
  image: "nvcr.io/nvidia/aiperf:latest"

  # Pod resource mode
  resourceMode: burstable        # "burstable" (default), "guaranteed", or "none"

  # Worker scaling
  connectionsPerWorker: 100       # max concurrent connections per worker process

  # Lifecycle
  ttlSecondsAfterFinished: 300    # seconds to keep pods after completion
  timeoutSeconds: 0               # benchmark timeout (0 = no timeout)

  # Cancel a running benchmark
  cancel: false                   # set to true to cancel

  # Pod customization
  podTemplate:
    nodeSelector:
      nvidia.com/gpu.product: "A100"
    tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
    imagePullSecrets:
      - {name: my-registry-secret}
    env:
      - name: AIPERF_HTTP_CONNECTION_LIMIT
        value: "200"
    volumes:
      - name: model-cache
        persistentVolumeClaim:
          claimName: model-cache
    volumeMounts:
      - name: model-cache
        mountPath: /root/.cache/huggingface

  # Kueue scheduling
  scheduling:
    queueName: my-queue
    priorityClass: high-priority
```

---

## Spec Fields Reference

### Benchmark Configuration (`spec.benchmark`)

The `benchmark` section mirrors the standard AIPerf YAML config. Any field you use in a local `aiperf profile` run works here.

| Field | Type | Description |
|-------|------|-------------|
| `models` | list[string] | Model name(s) served by the endpoint |
| `endpoint.urls` | list[string] | Inference server URLs |
| `endpoint.streaming` | bool | Enable streaming responses |
| `endpoint.type` | string | Endpoint type. The CRD deliberately carries **no** `default:` here so an omitted `type` stays absent and `endpoint.template` can infer `type: template`; native materialization resolves an otherwise-omitted `type` to `chat` |
| `datasets` | list | Named dataset configurations (each entry has a `name`) |
| `phases` | list | Ordered load phases (warmup, profiling, etc.), each with a `name` |

See the [YAML Config Reference](../../tutorials/yaml-config.md) for the complete set of benchmark fields.

> **Shorthand siblings.** The apiserver also accepts the singular shortcuts
> from AIPerf CLI YAML — `model:` (string/list/object), `dataset:` (single
> dict), and top-level `warmup:` / `profiling:` (phase dicts) — and the
> native materializer normalizes them into the canonical
> `models`/`datasets`/`phases` shapes during reconcile. Mixing the canonical
> and shorthand form for the same slot (e.g. both `datasets:` and `dataset:`)
> is rejected on reconcile (`status.phase=Failed`), not at `kubectl apply`.
> Full rule catalog: [CRD Validation Rules](crd-validation.md).

`datasets` and `phases` are lists, not maps. Kubernetes alphabetizes the keys
of object-typed CRD fields at storage time, so phase ordering is only
preserved because it is expressed as a list.

### Plot envelope (`spec.plot`)

Kubernetes preserves the Config-v2 `plot:` envelope field and runs it after
the benchmark's exporters have finished, before the results-sidecar ready
marker is written. The resolved envelope is saved as
`.aiperf-plot-config.yaml` beside the run artifacts, so a later
`aiperf plot <run-directory>` uses the same visualization configuration.

Setting `plot:` implies `spec.benchmark.artifacts.autoPlot: true` unless
`autoPlot: false` was explicitly authored. With the default
`plotRequired: false`, rendering failures produce a warning and the exported
benchmark artifacts still become ready. With `plotRequired: true`, rendering
is part of the completion transaction: a failure leaves results unready and
the controller exits non-zero. Inline plot mappings are the portable form for
hand-authored CRs; `aiperf kube generate -f config.yaml` resolves a file-backed
`plot: ./plots/config.yaml` into the inline form when it emits the CR.

### Load Phases (`spec.benchmark.phases`)

Each phase defines a load pattern:

```yaml
phases:
  - name: warmup
    kind: warmup
    type: concurrency
    concurrency: 10
    requests: 10
  - name: profiling
    kind: profiling
    type: concurrency
    concurrency: 50
    requests: 500
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `name` | string | required | Unique phase identity used in status and artifact paths. Must match `^[A-Za-z_][A-Za-z0-9_-]*$` and be unique case-insensitively |
| `kind` | string | inferred for canonical names | Semantic role: `warmup` or `profiling`; warmup metrics are kept phase-scoped and excluded from profiling aggregates |
| `type` | string | required | Load type: `concurrency`, `constant`, `poisson`, `gamma`, `user_centric`, or `fixed_schedule` |
| `concurrency` | int | - | Number of concurrent requests (>= 1) |
| `requests` | int | - | Total requests to send (>= 1) |
| `duration` | float \| string | - | Phase duration, alternative to `requests`. Seconds, or a suffixed string (`300`, `'5m'`, `'2h'`) |
| `sessions` | int \| "all" | - | Stop after this many sessions complete (>= 1), or run one full dataset pass with `"all"` |

### Deployment Options (spec top level)

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `image` | string | Installed chart image (operator) or `nvcr.io/nvidia/aiperf:<version>` for a release build (direct mode; development builds require an explicit image) | AIPerf container image |
| `imagePullPolicy` | string | - | `Always`, `IfNotPresent`, or `Never`, matched case-insensitively (Helm default: `IfNotPresent`) |
| `resourceMode` | string | `burstable` | Pod CPU/memory mode. `burstable` (default) sets requests only, no limits (Burstable QoS) so the controller can grow during aggregation without being OOM-killed by cgroup; `guaranteed` keeps requests==limits (Guaranteed QoS); `none` omits CPU/memory requests and limits for both controller and worker pods. |
| `connectionsPerWorker` | int | 100 | Max concurrent connections per worker process |
| `ttlSecondsAfterFinished` | int | 300 | Seconds to keep pods after completion |
| `timeoutSeconds` | int | 0 | Benchmark timeout in seconds (0 = no timeout) |
| `cancel` | bool | `false` | Set to `true` to cancel a running benchmark |
| `keepFailedPods` | bool | `false` | Preserve pods on failure for debugging (overrides `ttlSecondsAfterFinished`) |
| `resultsTtlDays` | int | - | Override operator-level `AIPERF_RESULTS_TTL_DAYS` for this job or sweep archive (1-365) |
| `skipEndpointCheck` | bool | `false` | Skip the operator-side endpoint reachability probe before deploying |
| `failurePolicy.onChildFailure` | string | `continue` | AIPerfSweep only: `continue` records a failed child and advances; `abort` terminates the sweep. AIPerfJob does not advertise `failurePolicy`; strict validation and native decoding reject it, while a Kubernetes request that permits unknown-field pruning can drop it before decoding |
| `failurePolicy.maxFailures` | int | 0 | Hard failure budget for the whole sweep; `0` = unbounded. When >0 the sweep stops scheduling children once `failedRuns >= maxFailures` and ends `Failed`. Cancelled children never count as failures. Static sweeps submit children concurrently. Once either field is exhausted, children that have not started benchmark traffic (`Pending`, `Queued`, `Initializing`, or not yet submitted) are cancelled or never submitted and reported under `runStates.notScheduled` / `status.notScheduledChildren`; `Running` children finish and count normally, and the terminal phase is resolved once none remain |
| `schemaVersion` | string | `2.0` | Config-v2 schema version; `2.0` is the only accepted value |

The native operator rejects `spec.failurePolicy` on an `AIPerfJob` under
strict field validation; set it only on `AIPerfSweep`.

`spec` also carries the remaining Config-v2 envelope fields as siblings of
`benchmark`: `plot` (below), plus `sweep`, `multiRun`, `variables`,
`randomSeed`, and `noSweepTable`. `sweep` and multi-run orchestration
(`multiRun.numRuns > 1` or `multiRun.convergence`) are rejected on `AIPerfJob`
and required/allowed on `AIPerfSweep` — see
[CRD Validation Rules](crd-validation.md). `AIPerfSweep` additionally accepts
`childMetadata` (labels/annotations stamped onto every child `AIPerfJob`).

Static Kubernetes sweeps honor `multiRun.numRuns`, but submit all children
concurrently, including repeated trials of one variation against the same
endpoint. `cooldownSeconds` and `sweep.iterationOrder` do not space or order
them; `confidenceLevel` applies to the per-cell cross-trial confidence
aggregate the sweep controller publishes when it completes. `kube sweep` emits a
warning when repetitions or these policies are requested. Allow capacity
for up to 200 variations × 10 trials, not just one child.

### Prepared-corpus delivery (automatic on eligible jobs)

On an eligible job the operator enables prepared-corpus delivery
**automatically**, which opens a network listener you did not explicitly
configure. If that listener is not acceptable, opt out as shown below.

An eligible job is one whose benchmark is a scheduled workload or uses a
`weka_trace` dataset, and whose transport is native (not a
plugin). For such a job, leaving `runtime.preparedCorpusBaseUrl` unset makes the
operator:

- inject the controller service URL into the run's resolved configuration, and
- set `AIPERF_DISTRIBUTED_HUB_HTTP_BIND=0.0.0.0:9700` **on the controller pod
  only**, never on worker pods.

The controller then prepares the corpus once and each worker group pulls it over
HTTP instead of rebuilding it.

**Confidentiality.** The hub is plain, unauthenticated HTTP on the cluster
network. Anyone who can reach the controller's port can read the corpus bytes.
Digest verification proves the transfer is intact and matches the announced
identity; it does not prove who published it. Restrict network access to the
cluster, or avoid confidential benchmark input, if that exposure is not
acceptable.

**To opt out**, author a literal `null` — one placement only:

```yaml
spec:
  benchmark:
    runtime:
      preparedCorpusBaseUrl: null
```

or at the envelope:

```yaml
spec:
  runtime:
    preparedCorpusBaseUrl: null
```

Config v2 accepts `runtime` at exactly one level, so authoring both is refused.
The `null` must be literal: the field is declared nullable in the CRD, so it
survives admission instead of being pruned, and the operator then injects
neither the URL nor the bind.

**To point delivery at your own service instead**, author an
`http://HOST:PORT/dataset` URL. It is preserved and no bind is generated for it.

The controller then checks that the URL's authority can be served by its own
listener:

- the port must equal the resolved bind port;
- an IP authority must match the bind address, or the bind must be a same-family
  wildcard — and the URL itself may not name a wildcard address, even when the
  bind is that same wildcard (a wildcard is a bind, not a portable,
  worker-reachable destination);
- a DNS authority requires an explicit non-loopback
  `AIPERF_DISTRIBUTED_HUB_HTTP_BIND`;
- an IPv6 authority requires an explicit matching IPv6 bind.

When `AIPERF_DISTRIBUTED_HUB_HTTP_BIND` is unset the bind defaults to
`127.0.0.1:PORT`, so the URL's authority has to be that same IPv4 loopback.

**This check runs when the controller starts, not when the job is admitted.** The
AIPerfJob is accepted and the corpus is prepared first; an incompatible pair then
fails the controller pod, and the error names both the authority and the resolved
bind. To override the generated bind, set `AIPERF_DISTRIBUTED_HUB_HTTP_BIND` in
`spec.podTemplate` — a value there takes precedence over the generated one.

Outside Kubernetes, unset means no delivery and the authored source is loaded
directly.

### Pod Template (`spec.podTemplate`)

Customize the pods that run your benchmark. Every field is optional; typed
fields are preferred over `extraPodSpec` because preflight checks, env merging,
and securityContext merging only apply to typed fields.

| Field | Type | Description |
|-------|------|-------------|
| `nodeSelector` | map | Node labels to constrain scheduling |
| `tolerations` | list | Tolerations for tainted nodes |
| `affinity` | map | K8s `Affinity` (nodeAffinity, podAffinity, podAntiAffinity) |
| `topologySpreadConstraints` | list | K8s `TopologySpreadConstraint` entries |
| `imagePullSecrets` | list[object] | Secret references for private registries, K8s `LocalObjectReference` shape: `[{name: my-secret}]` |
| `env` | list | Extra environment variables (K8s `EnvVar` format) |
| `volumes` | list | Additional volume definitions |
| `volumeMounts` | list | Additional volume mounts |
| `annotations` | map | Extra pod annotations |
| `labels` | map | Extra pod labels |
| `serviceAccountName` | string | Custom service account |
| `containerSecurityContext` | map | SecurityContext applied to every container in the controller and worker pods |
| `podSecurityContext` | map | Pod-level `PodSecurityContext` (fsGroup, runAsUser, sysctls, ...) |
| `priorityClassName` | string | Native K8s PriorityClass. Distinct from `scheduling.priorityClass` (Kueue) |
| `runtimeClassName` | string | K8s RuntimeClass (e.g. `nvidia`, `kata`) |
| `schedulerName` | string | Alternate scheduler to dispatch the pod to |
| `hostAliases` | list | Extra `/etc/hosts` entries (`{ip, hostnames}`) |
| `dnsPolicy` | string | `ClusterFirst`, `ClusterFirstWithHostNet`, `Default`, or `None` |
| `dnsConfig` | map | K8s `PodDNSConfig`; typically paired with `dnsPolicy: None` |
| `terminationGracePeriodSeconds` | int | Grace period before SIGKILL (>= 0) |
| `initContainers` | list | InitContainers run before the main containers. Worker roles remove credential-named env and Secret-backed `envFrom` with a warning, and withhold credential mounts. Any `envFrom` makes Secret, CSI, and hostPath mounts controller-only; ConfigMap `envFrom` remains. |
| `shareProcessNamespace` | bool | Share a PID namespace across containers (chaos testing; keep `false` in production) |
| `extraPodSpec` | map | Escape hatch: raw PodSpec keys merged last, overriding typed fields. `volumes` replaces the entire effective list, including framework entries; `[]` is explicitly empty. Declare every required mounted/cache/bootstrap volume. Final validation rejects missing storage, dangling mounts, and changed config/bootstrap authority sources; worker credential filtering never restores removed Secrets. `initContainers` replaces only the authored init list; framework bootstrap and cache-preparation init containers remain. |

### Scheduling (`spec.scheduling`)

For clusters using [Kueue](https://kueue.sigs.k8s.io/) for resource management:

| Field | Type | Description |
|-------|------|-------------|
| `queueName` | string | Kueue LocalQueue name for gang-scheduling |
| `priorityClass` | string | Kueue WorkloadPriorityClass for scheduling priority |

---

## CLI Flags

When using `aiperf kube profile`, you can set deployment options via CLI flags. These override values in a config file:

| Flag | Maps To | Default | Description |
|------|---------|---------|-------------|
| `--image` | `spec.image` | YAML, installed chart, or direct-mode default | Explicit container-image override; an image authored in workload YAML remains authoritative when this flag is omitted |
| `--image-pull-policy` | `spec.imagePullPolicy` | - | Image pull policy (Helm default: `IfNotPresent`) |
| `--total-workers` | `spec.benchmark.runtime.workers` | - | Exact worker target (distributed across pods); when omitted, a YAML-authored `runtime.workers` wins before automatic sizing |
| `--name` | `metadata.name` | auto-generated | Job name (DNS label, max 40 chars) |
| `--namespace`, `-n` | `metadata.namespace` | kubeconfig context namespace | Target namespace; required when your context does not set one |
| `--ttl-seconds` | `spec.ttlSecondsAfterFinished` | 300 | TTL after completion |
| `--node-selector` | `spec.podTemplate.nodeSelector` | `{}` | Node selector labels |
| `--tolerations` | `spec.podTemplate.tolerations` | `[]` | Pod tolerations |
| `--queue-name` | `spec.scheduling.queueName` | - | Kueue queue name |
| `--priority-class` | `spec.scheduling.priorityClass` | - | Kueue priority class |
| `--image-pull-secrets` | `spec.podTemplate.imagePullSecrets` | `[]` | Pull secret names |
| `--env-vars` | `spec.podTemplate.env` | `{}` | Non-sensitive extra env vars |
| `--env-from-secrets` | `spec.podTemplate.env` | `{}` | Env vars from Kubernetes Secrets as `ENV_NAME=secret_name/key`; required for endpoint API keys, sensitive headers, and credentialed URLs |
| `--secret-mounts` | `spec.podTemplate.volumes` + `volumeMounts` | `[]` | Secret volume mounts (`{name, mount_path, sub_path}`) as a JSON object, a JSON array, or the flag repeated |
| `--annotations` | `spec.podTemplate.annotations` | `{}` | Extra pod annotations |
| `--labels` | `spec.podTemplate.labels` | `{}` | Extra pod labels |
| `--service-account` | `spec.podTemplate.serviceAccountName` | - | Pod service account |
| `--kubeconfig` | - | `~/.kube/config` or `KUBECONFIG` | Path to kubeconfig file |
| `--kube-context` | - | current context | Kubernetes context to use |
| `--detach` | - | `false` | Exit after deploying. Default when stdout is not a terminal |
| `--no-detach` | - | - | Follow benchmark completion and collect results |
| `--manifest-dry-run` | - | `false` | Print CR without submitting |
| `--operator` | - | `false` | Deploy through the operator without probing the cluster-scoped AIPerfJob CRD |
| `--no-operator` | - | `false` | Deploy without operator |
| `--operator-namespace` | - | - | Operator results Service namespace for foreground collection |

The four map-valued flags — `--annotations`, `--labels`, `--env-vars`, and
`--env-from-secrets` — each accept three equivalent spellings: `--labels
tier=gold`, `--labels.tier gold`, and `--labels '{"tier": "gold"}'`. Repeat the
flag for additional entries.

Benchmark CLI flags use the same precedence for plain AIPerf config files and
`AIPerfJob` CR input: explicitly passed flags override YAML, while omitted CLI
defaults do not rewrite authored values. This applies to `profile` and
`generate`; `kube sweep` applies the same benchmark overrides before it builds
the `AIPerfSweep` template. Kubernetes deployment flags merge into the CR
deployment subtree, so, for example, `--node-selector gpu=true` does not erase
an unrelated YAML `podTemplate.affinity` or `podTemplate.volumes` block. An
explicit list-valued flag still replaces the corresponding YAML list.

Operator mode is auto-detected when neither mode flag is passed. On a
multi-tenant cluster where users can create namespaced `AIPerfJob` resources
but cannot read cluster-scoped CRDs, pass `--operator` explicitly. When an
explicit `--namespace` is also supplied, `profile` assumes the namespace was
pre-provisioned and does not attempt to create it. `--operator` and
`--no-operator` are mutually exclusive.

When an `AIPerfJob` CR is passed to `profile --no-operator` or
`generate --no-operator`, direct mode preserves the fields that JobSet can
represent, including `imagePullPolicy`, `resourceMode`, `keepFailedPods`,
`ttlSecondsAfterFinished`, `podTemplate`, and `scheduling`. The operator still
owns CR lifecycle fields such as `timeoutSeconds`, `resultsTtlDays`, and
`cancel`; they have no direct-mode reconciler.

Some execution details are intentionally Kubernetes-managed. `artifacts.dir` is
fixed to the shared `/results` volume, and native materialization supplies the
distributed launcher, controller address, authenticated role bootstrap, API
bind, and worker-group topology. Benchmark concurrency and worker-placement
inputs remain authored through Config v2; the native planner resolves them
before the JobSet and role material are created.

---

## Helm Chart Configuration

The operator Helm chart is configured via `values.yaml`. Key settings:

### Operator

```yaml
operator:
  replicas: 1
  id: ""                            # "" = cluster-wide operator; a unique id
                                    # claims operator.watchNamespaces so the
                                    # cluster-wide operator steps aside
  resources:
    requests: { cpu: 250m, memory: 256Mi }
    # No limits set by default (burstable QoS) so the operator can scale
    # memory/CPU with high-concurrency runs.
  env:
    monitorInterval: "10.0"         # seconds between status checks
    monitorInitialDelay: "5.0"      # delay before first status check
    jobTimeoutSeconds: "0"          # 0 = no timeout
    podRestartThreshold: "3"        # restarts before warning events
    resultsTtlDays: "30"            # days to keep results on PVC
    resultsMaxRetries: "5"          # retries for fetching results
    resultsRetryDelay: "2.0"        # delay between result fetch retries
    endpointCheckTimeout: "10.0"    # native HTTP/DNS timeout, seconds (0, 300]
    endpointCheckDnsRetries: "3"    # total DNS trials [1, 10]
    endpointCheckDnsRetryDelay: "5.0" # seconds between trials [0.5, 60]
    resultsCompressOnDisk: "true"   # store results as zstd on PVC
```

Endpoint reachability probes run in the native materializer and consume
`AIPERF_ENDPOINT_CHECK_TIMEOUT`, `AIPERF_ENDPOINT_CHECK_DNS_RETRIES`, and
`AIPERF_ENDPOINT_CHECK_DNS_RETRY_DELAY`, forwarded from the chart values above.
Defaults remain three DNS trials, five seconds between DNS failures, and a
ten-second per-request HTTP timeout. Timeout also bounds each DNS attempt.
Only DNS failures retry; successful DNS addresses are used by HTTP directly.
The first endpoint is probed through up to four health paths; HTTP status \<500
counts as reachable, not necessarily model-ready. Invalid or non-finite settings
refuse materialization. `spec.skipEndpointCheck` suppresses network probes.
An `https` probe follows the endpoint's `sslVerify`. When verifying, it trusts
the operator pod's store, which `SSL_CERT_FILE`/`SSL_CERT_DIR` in the operator's
environment replace. `sslVerify: false` disables verification of the
endpoint only: such a probe goes through an ambient proxy only when it is a
plaintext `http://` proxy, and reports `EndpointProbeNotAttempted` instead of
dialing an `https://` proxy unverified. An `https` endpoint that authors a CA
bundle or client identity names files in the run's pods, which the operator
does not read. Its probe resolves DNS and then reports
`EndpointProbeNotAttempted`, not a reachability verdict.
The operator budgets its native child deadline for the configured bounded
traversal plus 60 seconds of non-network headroom (140 seconds at defaults);
skipped probes and other native roles retain their existing tight deadlines.

`operator.replicas` is fixed at `1`. The operator process and runs index have one
authoritative writer and do not use leader election, so the chart rejects
multi-replica values instead of presenting unsafe pseudo-HA.

`operator.id` decides namespace ownership between installs. Leave it empty for
the cluster-wide operator. Set it, together with `operator.watchNamespaces`, to
run a scoped operator that leases those namespaces away from the cluster-wide
one — see
[Operator Scope and Namespace Ownership](production.md#operator-scope-and-namespace-ownership).

### Storage

Results are stored on a PVC so they survive pod deletion:

```yaml
storage:
  enabled: true           # default — PVC-backed; set false for ephemeral emptyDir
  size: 1Ti
  storageClassName: ""    # empty = cluster default
  mountPath: "/data"      # mount path inside the operator pod
  accessMode: "ReadWriteOnce"
  emptyDirSizeLimit: ""   # bounds the fallback emptyDir when enabled=false; empty = unbounded
```

Setting `storage.enabled=false` discards all stored results when the operator
pod is replaced (including rollout, eviction, or rescheduling), regardless of
`resultsTtlDays`. Container restarts within the same pod preserve `emptyDir`.
JobSet `ttlSecondsAfterFinished` is independent of results expiry; the operator
container owns results cleanup, not the results-server container. See
[Storage Configuration](production.md#storage-configuration) for retention
bounds and the `ResultsCleaned` / `ResultsMissing` conditions and events.

### Results Server

A sidecar that serves stored results via HTTP (used by `aiperf kube results` by default):

```yaml
resultsServer:
  port: 8081
  resources:
    requests: { cpu: 100m, memory: 512Mi }
    limits: { cpu: 500m, memory: 1Gi }
```

The `resultsServer` chart block only exposes `port` and `resources` today.

The results-server also hosts optional POST routes that create or cancel
`AIPerfJob` resources. These are governed by two environment variables read on
the results-server container: `AIPERF_OPERATOR_MUTATING_ROUTES_ENABLED`
(default `false`) and `AIPERF_OPERATOR_MUTATING_ROUTES_TOKEN` (default empty —
fails closed). When disabled, the read-only APIs stay exposed while those
mutating POSTs return 403, so serving the results-server does not grant write
access through the operator ServiceAccount. The index-rebuild route is mounted
read-only on the results-server, so even with the routes enabled and a valid
token it returns 503; restart the operator pod to run the single-writer startup
rebuild.

The bundled chart does **not** template these two variables (there is no `resultsServer.mutatingRoutes` value and no token-secret projection). To turn the routes on, set both env vars directly on the `results-server` container — e.g. via a deployment patch or a customized chart template — then have clients send `Authorization: Bearer <token>` on protected POST requests. The browser dashboard never receives this token and keeps create/cancel controls disabled; use `aiperf kube` or `kubectl` from an authenticated terminal for those mutations.

### `dashboard`

Optional native dashboard sidecar for the operator Pod (a static-asset server for the dashboard bundle). Default off.

| Key                              | Default      | Description                                                                   |
|----------------------------------|--------------|-------------------------------------------------------------------------------|
| `dashboard.enabled`              | `false`      | Whether to add the dashboard container and surface the "Plots ↗" SPA link.   |
| `dashboard.port`                 | `8082`       | Pod-local HTTP port. `results-server` reverse-proxies `/dashboard/*` here.    |
| `dashboard.resources.requests`   | `cpu: 100m, memory: 1Gi` | Resource requests. The static-asset server needs only a few MiB; lower the request to reclaim reserved memory. |
| `dashboard.resources.limits`     | `{}`         | Empty by default = no limit. Set `memory:` to enforce a ceiling.             |

See [`dashboard-ui.md`](dashboard-ui.md) for the full architecture.

### Admission Webhook

Opt-in `ValidatingAdmissionWebhook` for AIPerfJob/AIPerfSweep, served
in-process by the operator's own container. Default off. See
[`docs/kubernetes/crd-validation.md#opt-in-pre-admission-webhook`](crd-validation.md#opt-in-pre-admission-webhook)
for how it relates to the apiserver's structural/CEL layer and the
`on_create` native-materialization checks.

| Key                                       | Default   | Description |
|--------------------------------------------|-----------|-------------|
| `admissionWebhook.enabled`                  | `false`   | Renders the `ValidatingWebhookConfiguration`, its TLS Secret/Certificate, the webhook Service port, and the operator's in-process webhook listener. |
| `admissionWebhook.port`                     | `8443`    | Pod-local HTTPS port the operator's in-process webhook server binds, in the same container that already serves `/healthz`/`/metrics` — not a new sidecar. |
| `admissionWebhook.failurePolicy`            | `Ignore`  | Rendered verbatim into the `ValidatingWebhookConfiguration` AND passed to the operator (`AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY`). `Ignore` fails open on any webhook-side error (unreachable, timeout, crash) so an outage of this opt-in feature can never block unrelated submissions; `Fail` denies with a fixed message so the apiserver's `failurePolicy: Fail` actually rejects. The `on_create` handler stays the authoritative gate regardless. |
| `admissionWebhook.timeoutSeconds`           | `10`      | Bounds the apiserver's wait for the webhook (schema-capped at Kubernetes' own 30s ceiling). Well under the native validation roles' own 60s budget, since admission-time validation skips their non-validation side effects. |
| `admissionWebhook.certManager.enabled`      | `false`   | Selects cert-manager-issued TLS (recommended for production — cert-manager owns rotation) instead of the chart's default self-signed CA/cert, which is reused across ordinary `helm upgrade`s (via `lookup`) and only regenerated on first install. |
| `admissionWebhook.certManager.issuerRef`    | `{}`      | The cert-manager `Issuer`/`ClusterIssuer` that signs the webhook certificate. Required when `certManager.enabled` is `true`; the chart does not create a default issuer. |

### Benchmark RBAC Namespaces

```yaml
benchmarkRbacNamespaces: []
```

The benchmark `Role` and `RoleBinding` are installed in the chart's release
namespace whenever `rbac.create` is `true` (the default). List additional
namespaces in `benchmarkRbacNamespaces` to install the same pair there — for
example when each team runs benchmarks in its own namespace. The chart does
not create any of these namespaces; they must already exist.

### Operator ServiceAccount

```yaml
serviceAccount:
  create: true
  name: "" # auto-generated from the release name when create=true
  annotations: {}
```

With `create: false` the chart provisions no ServiceAccount and no RBAC of its
own, so `serviceAccount.name` is **required** and must name a pre-provisioned
account already bound to the operator's `ClusterRole`. Omitting it fails the
render; it does not fall back to the namespace `default` account, which carries
none of the operator's permissions. See
[`rbac-security.md`](rbac-security.md) for the
out-of-band RBAC tree.

### Default Image

The default image used for benchmark jobs if not specified in the CR:

```yaml
defaults:
  image: "" # empty = "<image.repository>:<image.tag|Chart.AppVersion>"
  imagePullPolicy: "IfNotPresent"
```

When `defaults.image` is empty (the chart default), the chart computes the
benchmark image as `<image.repository>:<image.tag | Chart.AppVersion>`, so
overriding `image.tag` automatically propagates to benchmark pods. Set
`defaults.image` explicitly to decouple the benchmark image from the operator
image.

### Ingress

Expose the results-server HTTP API outside the cluster via a Kubernetes `Ingress`. Disabled by default -- results are reachable via `ClusterIP` + `kubectl port-forward`.

```yaml
ingress:
  enabled: false
  className: ""                    # IngressClass name (e.g. "nginx"); empty uses cluster default
  annotations: {}                  # annotations applied to the Ingress
  hosts:
    - host: aiperf.example.com
      paths:
        - path: /
          pathType: Prefix         # backend port defaults to resultsServer.port; override with portNumber
  tls: []                          # optional list of {hosts, secretName}
```

### NetworkPolicy

Restrict pod traffic to/from the operator. Disabled by default -- no restrictions applied. When enabled, ingress is allowed from the release namespace, the benchmark namespace, `benchmarkRbacNamespaces`, and `allowedNamespaces` on the health (8080), results (`resultsServer.port`), and metrics (`operator.metrics.port`, when non-zero) ports. Egress allows DNS, the K8s API server (443/6443), the benchmark namespace, `benchmarkRbacNamespaces`, and `allowedNamespaces`.

```yaml
networkPolicy:
  enabled: false
  allowedNamespaces: []            # extra namespaces allowed to reach the operator and reachable on egress
  allowedIngressCIDRs: []          # CIDR allow-list for external scrapers (Prometheus, ingress controllers)
```

### Kueue

```yaml
kueue:
  # When set, the benchmark namespace is annotated with
  # kueue.x-k8s.io/default-queue-name so all AIPerf jobs are admitted through
  # Kueue even without an explicit --queue-name flag. Left empty, it falls
  # back to kueue.localQueueName when createQueues is true.
  defaultQueueName: ""

  # Optionally let the chart provision the Kueue objects themselves
  # (ResourceFlavor + ClusterQueue + LocalQueue). Off by default so the
  # chart renders on clusters without Kueue CRDs.
  createQueues: false
  flavorName: "default-flavor"
  clusterQueueName: "aiperf-cluster-queue"
  localQueueName: "aiperf-local-queue"
  resources:
    cpu: "1000"
    memory: "4Ti"
    gpu: ""            # empty = omit nvidia.com/gpu from the quota entirely
```

See [Kueue Integration](../../kubernetes/kueue.md) for the full gang-scheduling walkthrough.

### `helm test` hooks

```yaml
tests:
  # Renders the two `helm test` hook Pods (CRD check, operator health check)
  # and the dedicated ServiceAccount / Role / RoleBinding / ClusterRole /
  # ClusterRoleBinding they run under. All five RBAC objects and both Pods are
  # gated together, so disabling this never leaves a Pod pointing at a
  # ServiceAccount that was not created.
  enabled: true
```

Set `tests.enabled=false` when cluster policy forbids chart-managed
cluster-scoped RBAC. `test-crd-installed` reads cluster-scoped
CustomResourceDefinitions, so its `ClusterRole` cannot be narrowed to a
namespace — this is the only way to make the chart emit zero `ClusterRole` and
`ClusterRoleBinding` objects. `helm test` then prints `TEST SUITE: None` and
exits 0. It is a separate flag from `rbac.create` on purpose; see
[Eliminating all cluster-scoped RBAC](rbac-security.md).

---

## Configuration Patterns

### Combining CLI Flags with Config Files

CLI flags override config file values. This is useful for changing deployment settings without editing the YAML:

```bash
# Use config file for benchmark settings, override image and workers
aiperf kube profile \
  --config benchmark.yaml \
  --image my-registry/aiperf:v2.0 \
  --total-workers 20 \
  --namespace production
```

### Validating Before Deploying

`aiperf kube validate` checks `AIPerfJob` and `AIPerfSweep` CR YAML — files
with `apiVersion: aiperf.nvidia.com/v1alpha1`, a `kind:`, `metadata.name`, and
`spec.benchmark`. A plain Config-v2 benchmark file is also accepted: it is
validated as a bare config (with a warning that `apiVersion`/`kind` and
`metadata.name` are not checked). To check those too, generate a CR first with
`aiperf kube generate --operator --config benchmark.yaml`.

```bash
# Validate CR structure and fields
aiperf kube validate aiperfjob.yaml

# Strict mode fails on unknown spec fields
aiperf kube validate --strict aiperfjob.yaml

# JSON output for CI
aiperf kube validate -o json aiperfjob.yaml
```

Preview what will be submitted without deploying:

```bash
aiperf kube profile --config benchmark.yaml --image aiperf:latest --manifest-dry-run
```

### Memory Estimation

The offline authoring and preview paths do not print a memory estimate:

```bash
aiperf kube generate --operator --config benchmark.yaml --image aiperf:latest
```

`aiperf kube generate` and `aiperf kube profile --manifest-dry-run` render
manifests without materializing a run, so neither emits a memory estimate. The
estimate is computed in-cluster by the operator's private materializer role
(`--kube-materialize-job`), which accounts for dataset size, number of workers,
connection pools, and record buffers, and is surfaced by the operator's
preflight checks. Right-size your pods from that in-cluster estimate rather than
from `generate`.

### Multiple Phases

Use multiple phases to warm up before measuring:

```yaml
phases:
  - name: warmup
    kind: warmup
    type: concurrency
    concurrency: 10
    requests: 20
  - name: low_load
    kind: profiling
    type: concurrency
    concurrency: 25
    requests: 250
  - name: high_load
    kind: profiling
    type: concurrency
    concurrency: 100
    requests: 500
```

Phases run in order. Every phase keeps phase-scoped results; only phases with
`kind: profiling` contribute to profiling aggregates. Canonical names
`warmup` and `profiling` infer their matching kinds, while custom names require
an explicit `kind`.

---

## Resource Mode

`spec.resourceMode` controls the QoS class Kubernetes assigns to benchmark pods. The three modes differ only in how `requests` and `limits` are emitted onto the manifest — the underlying resource budget is the same in every case.

| Mode | Behavior | K8s QoS class | When to use |
|---|---|---|---|
| `burstable` (default) | `requests` only; no `limits`. | Burstable | Default. Cost-sensitive clusters, development, and any benchmark where the controller's aggregation phase may temporarily allocate beyond the request — limits-free pods are not OOM-killed by cgroup. Controller pods stay Burstable by default in the operator's own `values.yaml` for the same reason. |
| `guaranteed` | `requests == limits` for CPU and memory. | Guaranteed | Production benchmarks where pods must not be evicted under pressure and noisy-neighbor behavior is unacceptable. Use this mode when you have measured the controller's peak memory and want a hard ceiling. |
| `none` | Neither `requests` nor `limits`. | BestEffort | Environments where CPU/memory admission control is disabled (e.g. CI `kind` clusters with tight node budgets, or when an external scheduler handles admission). The resource-dependent preflight checks ("Node Resources", "Per Node Schedulability", "Resource Quotas", "Memory Estimation") are auto-skipped. |

The mode applies to both controller-pod and worker-pod containers; there is no per-container override. On an `AIPerfSweep` it also covers the native sweep-controller pod and its results sidecar. OOMKill semantics follow the QoS class — `guaranteed` pods will not be evicted for resource pressure, `burstable` pods may be throttled, and `none`/BestEffort pods can be evicted first.

---

## Tunable Environment Variables (`AIPERF_K8S_*`)

These variables tune the operator and individual benchmark pods. `operator.env` is a fixed key map, not an arbitrary passthrough: only the keys it declares reach the container. For any other variable, set it on the live Deployment (`kubectl -n aiperf-system set env deployment/aiperf-operator -c operator KEY=VALUE` — `-c operator` matters, the Deployment also runs the `results-server` and `dashboard` containers) to affect every subsequent job, or use `spec.podTemplate.env` to affect one CR only.

Resource-sizing and JobSet variables are read by the process that *renders* the JobSet, so `spec.podTemplate.env` has no effect on them; they must be set on the operator.

### Resource sizing

The native controller, results sidecar, native sweep controller, and each native
worker-group pod have a paired `_CPU` / `_MEMORY` variable. Defaults are low
burstable requests; raise them for large concurrency or high-token workloads.

| Variable | Default | Applies to |
|---|---|---|
| `AIPERF_K8S_SYSTEM_CONTROLLER_CPU` / `_MEMORY` | `75m` / `192Mi` | Native `controller` container |
| `AIPERF_K8S_SWEEP_CONTROLLER_CPU` / `_MEMORY` | `75m` / `512Mi` | Sweep-controller container (higher memory: adaptive search imports torch/BoTorch here) |
| `AIPERF_K8S_RESULTS_SIDECAR_CPU` / `_MEMORY` | `25m` / `192Mi` | Results sidecar (recursive retrieval path that always supplements the primary harvest and recovers missing primary results) |
| `AIPERF_K8S_WORKER_POD_CPU` / `_MEMORY` | `3350m` / `6Gi` | Native `worker-group` container |

### JobSet and lifecycle

| Variable | Default | Purpose |
|---|---|---|
| `AIPERF_K8S_JOBSET_TTL_SECONDS_AFTER_FINISHED` | `300` | Seconds to keep pods after JobSet completion. Override per-CR via `spec.ttlSecondsAfterFinished`. |
| `AIPERF_K8S_JOBSET_DIRECT_MODE_TTL_SECONDS` | `28800` (8h) | TTL applied when `--no-operator` is used, giving you time to pull results from pod-local storage. |
| `AIPERF_K8S_JOBSET_CONTROLLER_BACKOFF_LIMIT` | `0` | Controller-job retry count. Default `0` — fail fast when the controller crashes. |
| `AIPERF_K8S_JOBSET_WORKER_BACKOFF_LIMIT` | `20` | Worker-job retry count. Higher than controller to absorb transient pod-startup flakes. |

### Health probes

| Variable | Default | Purpose |
|---|---|---|
| `AIPERF_K8S_HEALTH_STARTUP_PERIOD_SECONDS` | `5` | Startup probe interval. |
| `AIPERF_K8S_HEALTH_STARTUP_FAILURE_THRESHOLD` | `30` | Consecutive failures before the container is killed during startup. Raise for slow-starting workloads (large tokenizers, cold container images). |
| `AIPERF_K8S_HEALTH_DATASET_DOWNLOAD_STARTUP_BUDGET_SECONDS` | `3600` | Remote-dataset preparation budget. Rendering adds it to CONNECT and REGISTER and applies it to prepared-corpus startup. |
| Other `AIPERF_K8S_HEALTH_*` | see code | Liveness/readiness intervals, timeouts, thresholds. |

### Ports

Service ports are overridable via `AIPERF_K8S_PORT_API_SERVICE` (default
`9090`) and `AIPERF_K8S_PORT_RESULTS_SIDECAR` (default `9091`). The controller
API port is one value end to end: the operator renders it as the controller
Pod's `prometheus.io/port` annotation and into the controller container, the
role binds it, and the operator, results-server bridge, and `aiperf kube`
attach/shutdown port-forwards all dial it. The Helm chart exposes it as
`operator.env.apiServicePort`.

The complete, generated reference for every `AIPERF_*` variable (including non-k8s ones) lives in [`../environment-variables.md`](../../environment-variables.md).

---

## Related Documentation

- [Getting Started](../../kubernetes/getting-started.md) -- First benchmark walkthrough
- [Monitoring and Troubleshooting](monitoring.md) -- Live monitoring and debugging
- [Production Deployments](production.md) -- CI/CD, Kueue, and GitOps workflows
- [CRD Validation Rules](crd-validation.md) -- Apiserver-side CEL invariants and shorthand acceptance
- [Preflight Checks](preflight.md) -- What the operator validates before admitting a CR
- [Direct Mode](direct-mode.md) -- Trade-offs when running `--no-operator`
- [User-defined output files](../../kubernetes/user-files.md) -- `artifacts.user_files` for templated sidecar files
- [YAML Config Reference](../../tutorials/yaml-config.md) -- Complete benchmark configuration options
