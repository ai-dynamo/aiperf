---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Production Deployments
---

# Production Deployments

This guide covers patterns for running AIPerf benchmarks in production environments -- CI/CD pipelines, Kueue-managed clusters, private registries, GitOps workflows, and multi-tenant setups.

---

## CI/CD Integration

### Detach Mode

In non-interactive environments (CI pipelines, cron jobs), AIPerf automatically detaches after deploying. You can also force this explicitly:

```bash
aiperf kube profile \
  --config benchmark.yaml \
  --image nvcr.io/nvidia/aiperf:latest \
  --detach
```

After deploying, poll for the job in the current namespace with `jq`:

```bash
# Wait for the job to complete
while true; do
  PHASE=$(aiperf kube list my-benchmark --no-all-namespaces --json | jq -r '.[0].status.phase // "Pending"')
  case "$PHASE" in
    Completed|Failed|Cancelled) break ;;
  esac
  sleep 30
done

# Download results
aiperf kube results my-benchmark --output ./artifacts
```

`aiperf kube results` exits nonzero when the job cannot be resolved or the
requested download is incomplete, so CI artifact steps fail instead of
silently publishing an empty or partial directory.

Check the phase even if the download succeeds. An incomplete benchmark
can still have downloadable results. The operator reports `Failed` and
records the reason in `status.error`. An explicit cancellation reports
`Cancelled`.

### JSON-Based Monitoring

For automated pipelines, use JSON output:

```bash
# Preflight check with exit code
aiperf kube preflight -o json
echo "Exit code: $?"    # 0 = all checks passed, 1 = failures

# Validation with structured output (takes AIPerfJob/AIPerfSweep CRs, not --config files)
aiperf kube validate -o json aiperfjob.yaml

```

### Example GitHub Actions Workflow

```yaml
jobs:
  benchmark:
    runs-on: self-hosted
    steps:
      - uses: actions/checkout@v4

      - name: Preflight check
        run: |
          aiperf kube preflight \
            --endpoint-url http://dynamo-agg-frontend.dynamo-server.svc:8000/v1 \
            -o json

      - name: Run benchmark
        run: |
          aiperf kube profile \
            --config benchmark.yaml \
            --image nvcr.io/nvidia/aiperf:${{ github.sha }} \
            --name "ci-${{ github.run_number }}" \
            --detach

      - name: Wait for completion
        timeout-minutes: 60
        run: |
          while true; do
            phase=$(kubectl get aiperfjob ci-${{ github.run_number }} -o jsonpath='{.status.phase}')
            case "$phase" in
              Completed) exit 0 ;;
              Failed|Cancelled) echo "Benchmark $phase"; exit 1 ;;
            esac
            sleep 30
          done

      - name: Collect results
        if: always()
        run: aiperf kube results ci-${{ github.run_number }} --output ./artifacts

      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: benchmark-results
          path: ./artifacts/
```

---

## GitOps Workflows

### Generate Manifests for Version Control

Instead of deploying from the CLI, generate Kubernetes manifests and commit them to your GitOps repository:

```bash
# Generate an AIPerfJob CR (operator mode)
aiperf kube generate --operator \
  --config benchmark.yaml \
  --image nvcr.io/nvidia/aiperf:latest \
  > deploy/aiperfjob.yaml

# Or generate raw manifests (no operator needed)
aiperf kube generate --no-operator \
  --config benchmark.yaml \
  --image nvcr.io/nvidia/aiperf:latest \
  > deploy/manifests.yaml
```

Commit the generated YAML and let ArgoCD, Flux, or your GitOps tool apply it.

### Operator Mode vs. Raw Manifests

| Feature | Operator Mode | Raw Manifests |
|---------|--------------|---------------|
| Output | Single AIPerfJob CR | Role + RoleBinding + ConfigMap + JobSet |
| Requires | Operator installed | Only JobSet CRD |
| Monitoring | Operator tracks phase/progress | Manual pod watching |
| Results | Stored on operator PVC | Must retrieve before TTL |
| Cancellation | `spec.cancel: true` | Delete the JobSet |
| Conditions | Status conditions populated (`ConfigValid`, `EndpointReachable`, `PreflightPassed`, `ResourcesCreated`, `WorkersReady`, `WorkersStopped`, `DatasetReady`, `BenchmarkRunning`, `ResultsAvailable`, `IndexUpdated`, `PreflightHasWarnings`, `Complete`, `Failed`) | None |

The Python operator has no `WorkersStopped` condition. `DatasetReady` is part of the shared vocabulary, but native roles
have no dataset-manager container. Native preflight sets `DatasetReady=False`
with reason `RemoteDatasetPreflightFailed` for a known remote-reference or
credential failure before workload creation. A warning or skipped check does
not set this failure condition or establish successful acquisition. The
controller is the sole remote downloader; workers consume controller-landed
bytes. Runtime failures use the termination-diagnostic contract below and
`status.error`. Absence of `DatasetReady` is normal and does not prove readiness.

The controller-failure path emits `WorkersStopped=Unknown` to record a shutdown
request to the controller, not confirmed worker exits. Its reasons are
`ShutdownPending` before delivery, `ShutdownDeliveredExitUnconfirmed` after an
accepted request, and `ShutdownUnacknowledged` when delivery cannot be established.
A JobSet-origin `Failed` does not issue this request or emit `WorkersStopped`;
the condition is not universally present on failure. Worker exits remain
unconfirmed even after an accepted request.

Dataset resolution, Secret restoration, landed-download, and fixed-schedule
first-record timing-validation failures write a scrubbed, single-line
`[dataset-manager pod]` diagnostic to the workload container's termination log,
capped at 4096 UTF-8 bytes. When the operator observes a dataset-marked nonzero
termination on a controller or worker-group pod, it sets `DatasetReady=False`
with reason `DatasetUnavailable`, prioritizes that cause, and skips checkpoint
recovery. Worker-group reporting does not require a results sidecar. This is a
failure condition, not a guarantee that every job publishes `DatasetReady=True`.
Direct (`--no-operator`) mode has no AIPerfJob CR condition; an attached client
reports the failed attach without presenting stale results.

Operator mode also persists the active pod startup blocker in
`status.startupIssue`. This keeps the first-observed timestamp across operator
restarts and lets CI distinguish a retryable capacity delay from a stable
image, configuration, or placement failure before the terminal `Failed`
condition is set.

For `AIPerfSweep`, invalid wrapper fields (including unknown `podTemplate`
keys or security overrides that weaken the baseline) set `ConfigValid=False`
and `Failed=True`, both with reason `SpecInvalid`. The native validator also
uses this bucket for all Config-v2 and sweep-plan refusals, including cardinality
or child-name budgets. Its message is a redacted diagnostic summary, not Python's
validation exception. Later permanent provisioning or identity refusals use
`ConfigValid=True/SpecValid` and `Failed=True/SweepRejected`.

For production use, the operator mode is recommended.

---

## Kueue Gang-Scheduling

If your cluster uses [Kueue](https://kueue.sigs.k8s.io/) for resource management, AIPerf integrates with it for quota-managed gang-scheduling.

### Submit to a Kueue Queue

```bash
aiperf kube profile \
  --config benchmark.yaml \
  --image nvcr.io/nvidia/aiperf:latest \
  --queue-name gpu-benchmarks \
  --priority-class high-priority
```

Or in YAML:

```yaml
spec:
  scheduling:
    queueName: gpu-benchmarks
    priorityClass: high-priority
```

When a queue is specified:

1. The JobSet is created in a suspended state
2. Kueue evaluates quota availability
3. Once resources are available, Kueue unsuspends the JobSet
4. The operator detects the transition and monitors normally

`aiperf kube list` shows Kueue suspension status:

```bash
aiperf kube list
# Shows phase "Queued" while the JobSet awaits Kueue admission
```

---

## Private Registries

### Image Pull Secrets

If your AIPerf image is in a private registry:

```bash
# Create the pull secret
kubectl create secret docker-registry my-registry \
  --docker-server=nvcr.io \
  --docker-username='$oauthtoken' \
  --docker-password='YOUR_TOKEN' \
  -n my-benchmarks

# Reference it when deploying
aiperf kube profile ... --image-pull-secrets my-registry
```

Or in YAML:

```yaml
spec:
  podTemplate:
    imagePullSecrets:
      - {name: my-registry}
```

### API Keys and Secrets

Pass API keys to the benchmark pods without embedding them in the config:

```bash
# Create a secret with your API key
kubectl create secret generic llm-api-key \
  --from-literal=api-key='sk-...' \
  -n my-benchmarks

# Reference it as an environment variable. Name the pod variable, and pass
# `<secret>/<key>` as its value.
aiperf kube profile ... \
  --env-from-secrets.OPENAI_API_KEY llm-api-key/api-key
```

`--env-from-secrets` is a mapping flag and accepts three equivalent spellings.
`--annotations`, `--labels`, and `--env-vars` accept the same three:

```bash
--env-from-secrets.OPENAI_API_KEY llm-api-key/api-key   # dot-notation
--env-from-secrets OPENAI_API_KEY=llm-api-key/api-key   # KEY=VALUE
--env-from-secrets '{"OPENAI_API_KEY": "llm-api-key/api-key"}'  # JSON object
```

Repeat the flag to set more than one entry.

Endpoint credentials are transported out of band from the benchmark
ConfigMap. AIPerf writes only redacted placeholders to `run_config.json`, and
the native controller restores the real values from its Secret-backed pod
environment before the run starts (an injected API key fills an unset or
redacted slot; the `OPENAI_API_KEY` alias fills only a redacted one, so an
ambient shell variable never becomes a credential the config did not
authorize). A placeholder with no matching injected value fails the run at
startup, naming the missing variable, instead of authenticating as
`<redacted>`. A credentialed endpoint without the matching
`valueFrom.secretKeyRef` mapping is rejected before the JobSet is created.

| Endpoint credential | Secret-backed pod environment variable |
|---|---|
| `endpoint.apiKey` | `AIPERF_INJECTED_API_KEY` or `OPENAI_API_KEY` |
| Sensitive headers such as `Authorization` or `X-API-Key` | `AIPERF_INJECTED_HEADERS` containing a JSON object of header strings |
| URL userinfo such as `https://user:password@host` | `AIPERF_INJECTED_ENDPOINT_URLS` containing a JSON list of full URL strings |
| An authenticated `endpoint.proxy` or `endpoint_profiles.*.proxy` URL | `AIPERF_INJECTED_PROXY_URL` containing the full proxy URL string (use independent Secret slots for distinct named-profile values) |
| A presigned or credentialed dataset `path` (`X-Amz-Signature=…`, URL userinfo) | `AIPERF_INJECTED_DATASET_URLS` containing a JSON list of full dataset URL strings |

An injected proxy URL must reproduce the authored redacted URL exactly, and
its scheme, host, and port under the transport's URL parser must match the
authored marker. This rejects parser-divergent authorities, including crafted
backslash delimiters. Empty and whitespace-only values count as absent; blank,
mismatched, or unparseable values leave the proxy marker unresolved and fail
the run closed instead of selecting a direct route or a different proxy.

A dataset `path` that carries a credential is transported exactly like an
endpoint URL: the encoded CR and the `run_config.json` ConfigMap carry it
redacted, and only the controller pod restores the full URL from
`AIPERF_INJECTED_DATASET_URLS` before materializing and serving the bytes.
Worker-group pods consume the landed corpus and never receive the
`AIPERF_INJECTED_DATASET_URLS` transport slot. This does not isolate shared AWS
SDK credentials, described below. Each injected URL is matched to its dataset
by credential-free canonical reference, so the Secret order is not a contract;
a malformed entry, two different URLs for one dataset, a credentialed dataset
with no matching URL, and an injected URL that matches no dataset all fail the
run at startup. A local path and a credential-free reference need no transport
and are carried verbatim.
Independently provisioned non-dataset endpoint slots are restored by the worker
that owns the corresponding endpoint, without forwarding dataset-specific
transport slots.

Redaction covers the Kubernetes surfaces that publish a document — the encoded
CR, `kube generate --operator`, `kube show`, and the `kube profile` / `kube
sweep` `--manifest-dry-run` previews. It is not a redaction of every command's
output: `config expand --full` prints resolved configuration, credentials
included, and its output must be handled as private configuration.

A presigned URL expires, and the signature must stay valid for the whole
transport lifetime: submit, the queue and scheduling wait, the image pull, the
dataset fetch, and any retry a transient origin failure adds. AIPerf neither
mints nor refreshes signatures, so size the lifetime for the queue you expect
and re-presign rather than shortening the run. To refresh one, write the new
full URL into the Secret behind `AIPERF_INJECTED_DATASET_URLS` and regenerate
the manifest with that URL. Only the credential positions (`X-Amz-Signature` and
the userinfo) are redacted, so every other query parameter — including
`X-Amz-Date` and `X-Amz-Expires` — is carried verbatim and must match the
encoded run byte for byte. A real re-presign changes those values, so it
requires regeneration; a refresh that rewrites only the credential values would
not, but no provider signs that way. An expired signature is the origin's own
refusal (usually `401`/`403`), reported with the origin's reason plus an expiry
hint that names the signature lifetime as one possible cause — a gated
repository answers the same status, so the hint never claims expiry.

Do not use `--env-vars` for these values: literal pod environment values are
not Secret-backed and fail the credential transport check. This applies to
actual dataset and tokenizer secrets on every Kube job, including `HF_TOKEN`,
`HUGGING_FACE_HUB_TOKEN`, and AWS access/session keys. Literal identity paths
are a separate, supported case: `HF_TOKEN_PATH`, IRSA role/token-file settings,
and AWS profile/config paths remain literal. Only the HF token-file custody is
controller-only; AWS settings and mounts are dual-use, as described below.
`valueFrom`, relative paths, `$` expansion, leading `~`, and parent traversal
are rejected for `HF_TOKEN_PATH`, `HF_HOME`, `XDG_CACHE_HOME`, `HOME`, and the
AWS path-selecting variables; use a safe absolute literal so static custody does
not depend on image or kubelet state. Empty literals are
unset, and path comparison uses POSIX pod semantics on every submission host.
A Secret-backed `HF_TOKEN` may be restored to a worker for gated tokenizer
recovery, but an `HF_TOKEN_PATH` mount is not propagated to workers, so
file-only tokenizer recovery for a replacement worker requires a Secret-backed
`HF_TOKEN` instead. This includes an explicit `HF_TOKEN_PATH` equal to the
default `$HF_HOME/token` and every parent mount of that explicit file. With no
alternate token, a direct `$HF_HOME` mount and Secret/CSI ancestors of the
default token are also withheld.

AWS access keys, session tokens, role/profile settings, IRSA tokens, and shared
config/credential files serve both S3 dataset acquisition and endpoint
SigV4/SageMaker signing. In operator and direct rendering, workers retain the
AWS environment and its referenced mounts, including default `$HOME/.aws`
paths, subject to the fail-closed mount rules below. Worker init containers use
the same filter. A worker can therefore read dataset credentials placed in
these shared AWS locations; the renderer does not make them dataset-only or
segregate identities automatically. Use separate least-privilege dataset and
endpoint identities when their custody must differ, and do not give shared
worker-visible credentials dataset-only privileges. For controller-only URL
credentials, use the dataset-URL Secret transport above. This accepted residual
exposure does not extend to HF-only dataset token files.

A broader nonsecret ancestor can remain on workers to preserve shared TLS and
cache content. Consequently, do not place the only dataset token below a
general-purpose ancestor: use Secret-backed `HF_TOKEN`, set an explicit
`HF_TOKEN_PATH`, or mount the token at the direct `$HF_HOME` path. Separate TLS
material from an explicit credential volume when both would otherwise be
withheld together.

Worker init containers follow the same credential-environment filter and retain
Secret-backed `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN` for tokenizer recovery. AIPerf
warns when it removes named credential env or Secret-backed `envFrom`. ConfigMap
`envFrom` remains, but any `envFrom` makes Secret, CSI, and hostPath mounts
controller-only because its keys cannot be checked during rendering.

Private/gated HF credential declarations are checked against the final rendered
controller, including generated mounts and raw volume replacements; an early
CLI declaration warning is not proof of a mounted token or successful access.
Workers do not need dataset credentials. Anonymous HF preflight also requires
one explicit literal public-Hub `HF_ENDPOINT` in that controller. An omitted
endpoint remains unknown even for the default image; adding a token alone does
not enable the probe. Set `--env-vars HF_ENDPOINT=https://huggingface.co` only
when that is the intended runtime Hub, since it overrides image and `envFrom`
settings. Preserve a mirror's settings and verify access from the controller
instead.

Unsigned S3 HEAD checks likewise require explicit public-origin evidence in the
controller: one literal `AWS_ENDPOINT_URL_S3=https://s3.amazonaws.com`, or one
explicitly empty service-specific value plus one literal
`AWS_ENDPOINT_URL=https://s3.amazonaws.com`. Missing, ambiguous, nonliteral, or
custom selected authority stays unknown and warns instead of probing a fallback.
An omitted endpoint therefore retains identity-only S3 diagnostics. Declared AWS
keys or a service-account name never prove successful authorization.

Or in YAML:

```yaml
spec:
  podTemplate:
    env:
      - name: OPENAI_API_KEY
        valueFrom:
          secretKeyRef:
            name: llm-api-key
            key: api-key
```

### Mounting Secret Files

For secrets that need to be files (e.g., certificates, tokens):

```bash
aiperf kube profile ... \
  --secret-mounts '{"name": "tls-cert", "mount_path": "/certs/ca.pem", "sub_path": "ca.pem"}'
```

`--secret-mounts` accepts the same shapes `--tolerations` does: a single JSON
object, a JSON array covering several mounts in one token, or the flag repeated
once per mount.

---

## Node Placement

### Target Specific GPUs

```bash
aiperf kube profile ... \
  --node-selector '{"nvidia.com/gpu.product": "NVIDIA-A100-SXM4-80GB"}'
```

### Tolerate GPU Taints

Many clusters taint GPU nodes. Add tolerations so benchmark pods can schedule there:

```bash
aiperf kube profile ... \
  --tolerations '[{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]'
```

Or in YAML:

```yaml
spec:
  podTemplate:
    nodeSelector:
      nvidia.com/gpu.product: "NVIDIA-A100-SXM4-80GB"
    tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
```

---

## Scaling Workers

AIPerf distributes workers across pods automatically. The `--total-workers` flag sets the total number of workers. The pod count is derived at a fixed 10-workers-per-pod factor:

| `--total-workers` | Pods Created | Workers Per Pod |
|-----------------|-------------|-----------------|
| 10 | 1 | 10 |
| 50 | 5 | 10 |
| 100 | 10 | 10 |
| 200 | 20 | 10 |

The 10 is a pod-count factor, not a per-pod occupancy: `ceil(total / 10)` pods
are created and the workers are then tiled evenly across them
(`--total-workers 25` runs 3 pods carrying 9, 8 and 8 workers). The factor
itself is not configurable; an authored `runtime.workerGroups` above 1 owns the
pod count instead. A total at or below the factor runs on a single pod.

> [!NOTE]
> **Python-only Config-v2 runtime keys.** `benchmark.runtime.workersPerPod`,
> `recordProcessors`, `recordProcessorsPerPod`, `datasetApiBaseUrl`,
> `serviceRunType` and `communication` configure Python aiperf's service mesh and
> are not accepted. Config v2 rejects each with a named error. The AIPerfJob and AIPerfSweep CRDs keep each key declared
> with an `x-kubernetes-validations` rule that refuses it, so a CR carrying one
> is **rejected at admission** rather than having the value silently pruned —
> this holds for clients that skip the strict Config-v2 decoder too (Helm,
> client-go defaults). Native equivalents: pod packing is the fixed
> 10-workers-per-pod factor above (scale with `--total-workers`); the native
> runtime selects its own record-processor thread count (`--record-processors`
> is accepted and ignored); and the dataset-service URL is operator-managed and
> has no user-facing equivalent; the execution mode is selected by the command
> and role, and there is no inter-process communication section. An authored
> `runtime.apiPort` or `runtime.apiHost` is also refused by `aiperf kube`: the
> controller binds the operator's configured controller API port.

An explicit total is used as given. When you omit `--total-workers` and
`benchmark.runtime.workers`, the worker count is derived from
`ceil(concurrency / connectionsPerWorker)` and the pod count is
`ceil(workers / 10)`, so the last pod may carry fewer workers rather than the
run failing on a count you never authored.

Each worker maintains up to `connectionsPerWorker` concurrent requests (default: 100). When you pass `--total-workers` explicitly, the CLI derives this from your concurrency and worker count: `connectionsPerWorker = ceil(concurrency / workers)`. Left unset, the relationship inverts and the worker count is derived instead: `workers = ceil(concurrency / connectionsPerWorker)`.

For high-concurrency benchmarks, scale workers rather than increasing connections per worker. This distributes the load across pods and nodes.

### Controller Sizing for Graph and Agentic Replay

The controller container normally only routes work and is sized small
(`AIPERF_K8S_SYSTEM_CONTROLLER_CPU`/`_MEMORY`, 75m / 192Mi by default). A
graph-workload job (for example a `weka_trace` dataset, on either WEKA engine)
is different: its controller lowers the whole corpus (tokenizer, traces,
compiled graph) to plan the run, and a WEKA `agentic_replay` controller
keeps it for the run to drive the agentic scheduler. For such a job the
operator sizes the controller container as a worker pod
(`AIPERF_K8S_WORKER_POD_CPU`/`_MEMORY`, 3350m / 6Gi by default) plus the routing
default, automatically, for both AIPerfJob and AIPerfSweep children, and
preflight's memory estimate adds the two the same way. If your corpus needs
more, raise
`AIPERF_K8S_WORKER_POD_MEMORY` on the operator: it governs both. Under
`resourceMode: guaranteed` the request is also the limit, so an undersized
controller ends in `OOMKilled` (exit 137); when the JobSet fails, the
AIPerfJob's error carries the controller container's termination reason and
exit code, and any preflight memory warning when the controller was
OOM-killed or preflight raised a memory ceiling warning. See
[Running Agentic Replay Across Worker Groups](../tutorials/weka-trace.md#running-agentic-replay-across-worker-groups)
for the comparability limits.

---

## Results Server

The operator includes a results server sidecar that provides HTTP access to stored results. This powers `aiperf kube results` (which retrieves from the operator's PVC by default) and provides analytics endpoints backed by the SQLite runs index (`.aiperf_index.sqlite` on the results volume).

### Available Endpoints

After the operator is running:

```bash
# Port-forward to the results server
kubectl port-forward -n aiperf-system svc/aiperf-operator 8081:8081

# List stored results
curl localhost:8081/api/v1/results

# Get summary for a specific job
curl localhost:8081/api/v1/analytics/summary/my-benchmarks/my-benchmark

# Leaderboard across all benchmarks
curl localhost:8081/api/v1/analytics/leaderboard

# Compare two runs (repeat the jobs parameter, one per job)
curl "localhost:8081/api/v1/analytics/compare?jobs=run-a&jobs=run-b"

# Job history
curl "localhost:8081/api/v1/analytics/history?model=Qwen/Qwen3-0.6B"
```

### Storage Configuration

With the default `storage.enabled=true`, results are stored on the operator's
PVC. `storage.enabled=false` uses `emptyDir`: replacing, evicting, or
rescheduling the operator pod loses every stored result regardless of the
configured results TTL. A container restart within the same pod does not itself
delete `emptyDir`. Configure durable storage and retention in the Helm values:

```yaml
operator:
  env:
    resultsTtlDays: "30"           # auto-cleanup after 30 days
    resultsCompressOnDisk: "true"  # zstd compression

storage:
  enabled: true                    # default; backs results in a PVC so they survive pod restarts
  size: 1Ti                        # only used when enabled: true
  storageClassName: ""             # cluster default; only used when enabled: true
```

JobSet `ttlSecondsAfterFinished` removes workload resources, not harvested
results. Results expiry is owned by the operator container, so the results
server does not need `AIPERF_RESULTS_TTL_DAYS` in its environment.

For ordinary, non-private jobs, `spec.resultsTtlDays` (1–365) is published as
`status.resultsTtlDays` and overrides the operator default. Private child
creation does not publish that override. Only the operator environment value
accepts zero to disable expiry; `spec.resultsTtlDays: 0` is rejected. Zero does
not disable missing-results observation. The per-job timer stops when its CR is
deleted. A sweep persists its selected TTL in each epoch's aggregate, so sweep
cleanup remains effective after Kubernetes deletes the parent CR. Cleanup also
removes the corresponding sweep index rows and repairs `latest.txt`.

The results-cleanup timer (default initial delay one hour, interval one day,
with an idle gate) changes a true `ResultsAvailable` to false when the
published directory disappears. Confirmed retention deletion records
`ResultsCleaned`; otherwise `ResultsMissing` and a warning event record an
unattributed absence. The benchmark outcome remains unchanged. Status writes
retry conflicts up to three times within one invocation; exhaustion records
`ResultsAvailabilityUpdateFailed` for confirmed retention deletion, or
`ResultsMissingUpdateFailed` for unattributed absence, without claiming the
status changed. These
conditions and events explain observed loss; they cannot restore lost data,
provide immediate detection, or make ephemeral storage durable.

### Exposing Results Outside the Cluster (Ingress)

By default the results server is reachable only via `ClusterIP + kubectl port-forward`. To expose it through an Ingress (e.g. for a shared dashboard link), enable `ingress.*` in the Helm values:

```yaml
ingress:
  enabled: true
  className: "nginx"          # empty uses the cluster default IngressClass
  annotations: {}
  hosts:
    - host: aiperf.example.com
      paths:
        - path: /
          pathType: Prefix    # backend port defaults to resultsServer.port (8081)
  tls: []                     # optional: list of {hosts: [...], secretName: ...}
```

The chart's ingress template routes to the operator Service on `resultsServer.port`. Each path may override the backend port via `portNumber`.

---

## Environment Variables

Fine-tune benchmark behavior with environment variables in the pod template:

```yaml
spec:
  podTemplate:
    env:
      - name: AIPERF_HTTP_CONNECTION_LIMIT
        value: "200"
      - name: AIPERF_HTTP_KEEPALIVE_TIMEOUT
        value: "120"
```

Probe tunables such as `AIPERF_K8S_HEALTH_STARTUP_PERIOD_SECONDS` and
`AIPERF_K8S_HEALTH_STARTUP_FAILURE_THRESHOLD` do not belong here. They are read
by whichever process renders the JobSet -- the operator pod, or the CLI in
direct mode -- and baked into the pod spec's probe fields before the benchmark
container exists. Setting them under `spec.podTemplate.env` has no effect; set
them on the operator Deployment (or in the CLI's own environment) instead.

### Cache roots

The operator seeds three cache roots on every benchmark container as working
defaults: `HF_HOME=/tmp/aiperf/hf_home`,
`AIPERF_CACHE_DIR=/tmp/aiperf/cache`, and
`AIPERF_DATASET_CACHE_DIR=/tmp/aiperf/datasets`. They sit on the pod's `/tmp`
`emptyDir`, so they are writable but do not survive the pod. An entry for any of
these names under `spec.podTemplate.env` replaces the default, which is how you
point a cache at a persistent volume:

```yaml
spec:
  podTemplate:
    env:
      - name: AIPERF_DATASET_CACHE_DIR
        value: /mnt/pvc/datasets
```

For remote file references, the acquiring controller additionally defaults
`AIPERF_DATASET_REMOTE_CACHE_DIR` to `/run/aiperf/remote-cache`. A non-root init
container creates a UID-owned mode-0700 `private` directory in a pod-local
emptyDir; the controller mounts only that directory through `subPath`, so the
permissive emptyDir root is not a cache ancestor. The init uses the workload's
hardened security context, not UID 0 or CHOWN. This avoids a root-owned cache
initializer, but is not proof of Pod Security Admission `restricted` whole-job
admission or live restricted-namespace support. Images must provide
the shell and directory/ownership utilities the initializer needs.

A non-default cache env value or `valueFrom`, a mount at the default cache
path, or an effective named `remote-cache` volume selects preprovisioned custom
storage, with no framework cache init or synthesized private subPath. Repeating
the default env value does not bypass initialization. Custom storage must
satisfy the resolver's ownership, no-follow and ancestor checks independently;
raw volume replacement must still supply the complete required storage list.
Workers consume controller-landed bytes, not independently downloaded datasets.

The operator's own wiring variables are not overridable. An entry with one of
these names is dropped, and the operator logs a warning naming the variable:
`AIPERF_JOB_ID`, `AIPERF_NAMESPACE`, `AIPERF_DISTRIBUTED_LAUNCHER`,
`AIPERF_CONTROLLER_PORT`, `AIPERF_K8S_PORT_API_SERVICE`,
`AIPERF_PRIVATE_BOOTSTRAP_FILE`, `AIPERF_WORKER_GROUP_ID`,
`AIPERF_WORKER_GROUP_COUNT`, and `AIPERF_DISTRIBUTED_CONTROLLER_ADDR`.

There is no `AIPERF_HTTP_TIMEOUT` variable; set the per-request timeout with
the `--request-timeout-seconds` CLI flag (or `request_timeout_seconds` in the
benchmark config) instead. See the
[Environment Variables Reference](../../environment-variables.md) for the full list.

---

## Multi-Tenant Clusters

### Operator Scope and Namespace Ownership

An operator install is one of two things, decided by `operator.id`:

| | `operator.id` | Namespaces watched | Writes a claim |
|---|---|---|---|
| **Global operator** | `""` (default) | all, or `operator.watchNamespaces` | no |
| **Scoped operator** | a unique string | `operator.watchNamespaces` | yes |

A scoped operator claims each namespace it watches by writing a
`coordination.k8s.io/v1` Lease named `aiperf-operator` into it, and renews that
Lease on a timer. Every operator — the global one included — skips any
namespace whose Lease is held by a different identity and still fresh. Nothing
is set on the AIPerfJob itself, so a job cannot be submitted to the wrong
operator by forgetting a label.

This is what lets a scoped build run beside the production operator:

```bash
helm install aiperf-test rust/deploy/helm/aiperf-operator \
  --namespace aiperf-system-test --create-namespace \
  --set image.repository=<registry>/aiperf \
  --set image.tag=<tag> \
  --set operator.id=my-branch \
  --set 'operator.watchNamespaces={aiperf-test}'
```

The global operator stops reconciling `aiperf-test` when it observes the live
claim, and resumes after observing that the claim has lapsed. `aiperf kube list`
shows the holder in its `OWNER` column; `-` means the global operator owns that namespace, and `?`
means the claim could not be read (usually missing RBAC on `leases`).

The global operator caches namespace ownership and refreshes it every
`AIPERF_OPERATOR_CLAIM_LEASE_SECONDS / 3` seconds (~100 s by default). During
that window after a scoped operator starts, the global operator may briefly act
on events in a newly-claimed namespace before its cache updates.

Before a successful cluster-wide Lease list, or after a failed list, global
ownership is unresolved and reconciliation fails closed. Point reads still
resolve individual holders, but do not replace that required list. Overlapping
list and point responses cannot establish snapshot order: observed live claims
remain deferrals, and ambiguous absence remains unresolved until a later
non-overlapping read proves it unclaimed. Failed background point reads retry per
namespace at the normal renewal cadence, rather than on every event or webhook
request; failed lists do not reset that deadline. Objects received while their
namespace authority is unresolved are re-evaluated at that cadence, so a quiet
object recovers without waiting for another watch event. Global objects also
re-evaluate while a rival is observed, allowing recovery after that claim
lapses; scoped objects outside any active claim stay asleep.

Two scoped operators cannot claim the same namespace: the second one fails at
startup naming the current holder, rather than silently double-reconciling.

The claim's duration (`AIPERF_OPERATOR_CLAIM_LEASE_SECONDS`, default 300s) is
deliberately long, so a crash-looping operator keeps its namespaces across
restarts. Uninstalling a scoped operator lets its claims expire and the
namespaces fall back to the global operator; nothing needs to be deleted by
hand for ownership to transfer.

The `aiperf-operator` Lease object itself does survive the uninstall in each
watched namespace. It is expired, has no effect on ownership, and is only
visible in `kubectl get leases`. Remove it manually if you want it gone:

```bash
kubectl delete lease aiperf-operator -n <namespace>
```

### Namespace Isolation

Benchmarks run in the namespace you name with `--namespace`. For multi-tenant setups, give each team its own:

```bash
aiperf kube profile ... --namespace team-a-benchmarks --operator
aiperf kube profile ... --namespace team-b-benchmarks --operator
```

By default the operator watches all namespaces for AIPerfJob CRs; set
`operator.watchNamespaces` in the Helm values to restrict it to a fixed list,
and `operator.id` to also claim those namespaces away from a global operator
(see [Operator Scope and Namespace Ownership](#operator-scope-and-namespace-ownership)).
Each job gets its own RBAC scoped to its namespace. Here `--operator` bypasses cluster-scoped CRD
discovery, and the namespaces must already exist -- the CLI never issues a
Namespace-create request. A tenant therefore needs permission
to create `AIPerfJob` resources in its namespace, not permission to read CRDs or
create namespaces.

The per-job Role grants no create, update, or delete verbs, so a compromised
benchmark pod cannot launch workloads of its own. What it retains inside its
namespace is read access to pod, ConfigMap, Service, Endpoint, Event, and Job
metadata, plus `patch` on its own AIPerfJob and JobSet — which is why a
namespace per team, rather than a shared benchmark namespace, is still the
tenancy boundary. See
[RBAC and Security](rbac-security.md).

If cluster policy forbids chart-managed cluster-scoped RBAC, install with
`rbac.create=false`, `serviceAccount.create=false`, an explicit
`serviceAccount.name`, and `tests.enabled=false`; that combination emits zero
`ClusterRole`/`ClusterRoleBinding` objects. See
[Eliminating all cluster-scoped RBAC](rbac-security.md).

### Resource Quotas

The preflight checker validates resource quotas before deploying:

```bash
aiperf kube preflight --namespace team-a-benchmarks --workers 20
```

If the namespace has a ResourceQuota, preflight projects the total CPU and memory requirements and warns if deployment would exceed the quota.

---

## Operator Management

### Upgrading

```bash
helm upgrade aiperf-operator oci://ghcr.io/ai-dynamo/charts/aiperf-operator \
  --version X.Y.Z \
  --namespace aiperf-system
```

Set `X.Y.Z` to a published release matching your local `aiperf` CLI; suffixed releases such as `X.Y.Z-post.1` require the explicit version. See the [chart README](https://github.com/ai-dynamo/aiperf/blob/main/rust/deploy/helm/aiperf-operator/README.md) for release-owner prerequisites and private-package authentication. From a source checkout, pass `rust/deploy/helm/aiperf-operator` in place of the OCI reference and omit `--version`.

> **WARNING:** Drain active benchmarks before upgrading from the Python
> operator. The native operator does not adopt a Python-operator benchmark: its
> worker pods mount the shared `<jobset>-config` ConfigMap and it has no
> bootstrap Secret, whereas native worker pods mount no ConfigMap and read a
> per-role bootstrap Secret. Wait for in-flight runs to reach a terminal phase
> (`aiperf kube list`) first.

### Uninstalling

```bash
helm uninstall aiperf-operator --namespace aiperf-system
```

Both CRDs carry `helm.sh/resource-policy: keep`, so the `AIPerfJob` and `AIPerfSweep` CRDs -- and any existing custom resources -- survive the uninstall. To remove everything:

```bash
kubectl delete crd aiperfjobs.aiperf.nvidia.com
kubectl delete crd aiperfsweeps.aiperf.nvidia.com
kubectl delete namespace aiperf-system
```

### Monitoring the Operator

Check operator logs:

```bash
kubectl logs -n aiperf-system -l app.kubernetes.io/name=aiperf-operator -f
```

The operator emits structured logs with job events, phase transitions, and error details.

### Debugging Failed Jobs

By default the operator cleans up JobSet pods once a job terminates, which makes postmortems hard. Set `keepFailedPods: true` on the AIPerfJob spec to preserve failed pod attempts for inspection:

```yaml
spec:
  keepFailedPods: true   # default: false; retains failed JobSet pods for kubectl logs/exec
```

This changes JobSet lifecycle (completed pods still get reaped via `ttlSecondsAfterFinished`); enable it only while diagnosing, then remove for steady-state runs.

### Deploying Before the Endpoint Is Reachable

The operator runs a TCP/HTTP reachability probe against `spec.benchmark.endpoint` before spinning up workers. If the inference server isn't live yet at deploy time (e.g. GitOps applies the CR before the model pod is Ready), set `skipEndpointCheck: true` to bypass the probe:

```yaml
spec:
  skipEndpointCheck: true   # default: false; skips the operator-side endpoint reachability probe
```

Workers will still fail fast if the endpoint never comes up -- this only suppresses the upfront check.

---

## Related Documentation

- [Getting Started](../../kubernetes/getting-started.md) -- First benchmark walkthrough
- [Deploy from a Source Checkout](source-checkout-deploy.md) -- Build and push AIPerf, Helm install the operator, and run on a real cluster
- [Kubernetes Configuration](configuration.md) -- All CRD fields and deployment options
- [Monitoring and Troubleshooting](monitoring.md) -- Watch, debug, and diagnose issues
- [Environment Variables](../../environment-variables.md) -- All AIPERF_* environment variables
