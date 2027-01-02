---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Preflight Checks
---

# Preflight Checks

Preflight checks validate that a Kubernetes cluster is ready to run an AIPerf benchmark
before any resources are created. They surface common failure modes (missing CRDs,
insufficient RBAC, exhausted quotas, malformed manifests) as explicit, actionable
failures instead of cryptic pod errors an hour into a run.

There are two separate entry points:

- **`aiperf kube preflight`** — native infrastructure and optional planned-input
  diagnostics. It does not create workload resources or require an existing CR.
  `--config` projects a Config-v2/AIPerfJob input for resource, image, Secret and
  endpoint checks; without a projection those checks are explicitly not evaluated.
  It does not run the `Remote Datasets` credential/expiry check, even with
  `--config`; that check belongs to submission and operator preflight.
- **Operator preflight** — runs on every `AIPerfJob` creation, before the operator
  creates the ConfigMap, JobSet, Role, or RoleBinding. On any `FAIL`, the operator
  sets the CR to `Failed` with a `PreflightPassed=False` condition and does not create
  resources.

These entry points do not share a result schema. With `-o json`, the native CLI
emits `{passed, has_warnings, checks, native: {checks}}`: normalized checks at
the top level and the underlying diagnostics under `native.checks`. The operator
uses `CheckResult` / `CheckStatus` / `PreflightReport` from the `aiperf-kube`
operator preflight model because it has the full resolved deployment spec.

## Tiered execution

The operator runs checks in tiers. Later tiers only run if earlier tiers pass —
no point probing node capacity if the cluster is the wrong Kubernetes version.
See `OperatorPreflightChecker::run_all` in the `aiperf-kube` operator preflight checker.

```mermaid
flowchart TD
    T1[Tier 1: Cluster compatibility<br/>K8s version, JobSet CRD]
    T2[Tier 2: RBAC permissions]
    T3[Tier 3+: Concurrent checks<br/>infra, resources, workload]
    Admit[Admit: create ConfigMap and JobSet]
    Reject[Reject: CR set to Failed<br/>PreflightPassed=False]

    T1 -->|all pass| T2
    T2 -->|pass| T3
    T3 -->|no FAIL| Admit
    T1 -->|any FAIL| Reject
    T2 -->|FAIL| Reject
    T3 -->|any FAIL| Reject
```

Tier 1 and Tier 2 are sequential and short-circuit: the first failing check aborts the
whole run. Tier 3+ checks are fanned out concurrently and all results are
collected regardless of individual failures — users see every problem in one pass
rather than fix-and-retry whack-a-mole.

The whole sequence is bounded by `AIPERF_PREFLIGHT_TIMEOUT` (default 30 s,
in the `aiperf-kube` operator configuration). If the deadline fires while a
sequential blocking check is still running, the synthetic `Preflight Timeout`
check is `FAIL` and the operator rejects the CR. A timeout among concurrent
advisory checks is reported as `WARN`; completed results are retained.

## Operator vs. CLI invocation

| Aspect | Operator (`OperatorPreflightChecker`) | Native CLI |
|---|---|---|
| Trigger | `AIPerfJob` creation | `aiperf kube preflight` |
| Inputs | The admitted `AIPerfJob` spec and its rendered deployment | Namespace/output, optional config, image, Secrets, endpoint, worker count and placement, submission mode |
| Checks | Tiered deployment readiness checks | Version, CRDs, submission RBAC, controllers, capacity and planned-input diagnostics |
| On failure | CR → `Failed`, a permanent error raised | Exit 1 |
| Source | operator preflight checker in `aiperf-kube` | native `aiperf kube` dispatch in the `aiperf` crate |

## Operator status values

Every operator check produces one of five statuses (`CheckStatus`,
from the `aiperf-kube` operator preflight model):

| Status | When |
|---|---|
| `pass` | Check confirmed the cluster meets the requirement. |
| `fail` | Check confirmed a blocking problem. Operator rejects the CR. |
| `warn` | Potential problem or non-blocking concern (e.g. quota close to limit, tainted-node mismatch). Does not block. |
| `skip` | Check not applicable (e.g. no nodeSelector set, no secrets referenced, Kueue not installed). |
| `info` | Informational only — value reported, no pass/fail judgment. |

## CLI command

```
aiperf kube preflight [OPTIONS]
```

| Flag | Type | Default | Purpose |
|---|---|---|---|
| `-n`, `--namespace` | string | current kube context | Namespace to inspect. |
| `-o`, `--output` | `text`\|`json` | `text` | Text diagnostics/verdict or the complete JSON report. |
| `-f`, `--config` | path | none | Planned Config-v2 or single AIPerfJob input; no workload is submitted. |
| `-i`, `--image` | string | authored image or versioned default | Image to verify; works with or without `--config`. |
| `--mode` | `operator`\|`direct` | `operator` | Include the actual mode's submission-create permissions. |
| `--image-pull-secrets`, `--image-pull-secret` | string (repeatable) | none | Registry pull Secret to verify. |
| `--secrets`, `--secret` | string (repeatable) | none | Referenced Secret to verify. |
| `-e`, `--endpoint-url` | URL | none | Endpoint URL to probe from the CLI host. |
| `-w`, `--workers` | integer | `1` | Planned worker count (must be positive). |
| `--node-selector` | JSON or repeated `key=value` | none | Planned node selector labels. |
| `--tolerations` | JSON | none | Planned toleration objects or arrays. |
| `--kubeconfig`, `--kube-context` | string | ambient kubeconfig | Kubeconfig file and context for this invocation. |

Source: native `aiperf kube preflight` dispatch in the `aiperf` crate.

### Example: JSON output

```bash
aiperf kube preflight \
    --namespace my-benchmarks \
    -o json
```

The report has `passed`, `has_warnings`, `checks`, and `native.checks`.
Top-level `checks` contain only `name`, `status`, `message`, `details`, `hints`,
and `duration_ms` (which may be `null`). Status is `pass`, `fail`, `warn`,
`skip`, or `info`; unavailable checks retain their reason in `message`.
`native.checks` preserves the underlying diagnostics, including `severity`,
`ok`, `outcome`, and any error or `skipped` reason.

`passed` is true only when every error-severity diagnostic has `ok=true`;
`has_warnings` is true when any normalized status is `warn`. Only failed
error-severity diagnostics gate the exit status. Warnings, forbidden discovery,
and not-evaluated checks are not evidence of readiness.

For authored-input diagnostics on a namespace with no existing workload:

```bash
aiperf kube preflight -n my-benchmarks --config benchmark.yaml --mode direct -o json
```

Direct-mode preflight defaults the benchmark image to `nvcr.io/nvidia/aiperf:<version>` only
for a release build. A development or prerelease build of `aiperf` (for example
`0.16.0-dev.0`) has no published image to default to, so pass `--image` or set
`spec.image`.

Capacity uses Ready, uncordoned nodes, selectors/required node affinity and
tolerations, subtracts active Pod requests, and places individual planned Pods.
It applies namespace Container LimitRange defaults before accounting for requests.
It is a first-fit snapshot witness, not a scheduler reservation; failure to find a
packing is advisory, not proof that no feasible placement exists. Missing or
truncated inventory, unavailable admission defaults and unevaluated
pod-affinity/topology-spread constraints are reported as unknown. Resource-quota diagnostics cover request capacity; admission,
object-count and scoped quotas can impose further constraints.

Image diagnostics inspect references, pull policies and Secret metadata; they do
not authenticate to registries or pull images. Endpoint probes run from the CLI
host and are advisory, not proof of cluster connectivity. CoreDNS-controller
readiness and NetworkPolicy presence are separate diagnostics. JobSet discovery
covers `jobset-system` and `kube-system`, without requiring Helm ownership labels.
A confirmed-absent JobSet controller is a blocking error — with the CRD installed
but no controller, JobSets would be accepted yet never reconciled — while a
found-but-unready controller or unverifiable discovery only warns.
Namespace-read 403 and unverifiable permission reviews remain explicit unknowns;
an explicit submission permission denial remains a blocking error.

The remaining catalog describes the operator preflight only.

## Operator check catalog — Tier 1 (blocking, cluster compatibility)

### Kubernetes Version

- **Validates**: `major.minor >= 1.24`, or `>= 1.29` when resolved
  `serverMetrics.enabled` is true, per `MIN_K8S_MINOR` and
  `NATIVE_SIDECAR_MIN_K8S_MINOR`.
- **Source**: `check_kubernetes_version` in the `aiperf-kube` operator preflight tier-1 checks
- **Fails if**: the cluster runs Kubernetes \< 1.24, or runs 1.24–1.28 with
  server metrics enabled.
- **Fix**: upgrade the control plane to the applicable minimum, or set
  `serverMetrics.enabled=false` to run on 1.24–1.28 without native
  server-metrics sidecars. Versions below 1.24 lack JobSet support and
  sub-resource patch semantics the operator depends on.

### JobSet CRD

- **Validates**: `jobset.x-k8s.io/v1alpha2` CRD is registered and responds to
  `list_cluster_custom_object`.
- **Source**: `check_jobset_crd` in the `aiperf-kube` operator preflight tier-1 checks
- **Fails if**: the CRD is not installed (HTTP 404). Any other HTTP error also
  fails — JobSet is a hard prerequisite, so the operator does not downgrade it
  to a warning.
- **Fix**: install JobSet per the install-hint emitted in the failure message.
  See [Getting Started](../../kubernetes/getting-started.md) for full install steps.
  Example: `kubectl apply --server-side -f https://github.com/kubernetes-sigs/jobset/releases/latest/download/manifests.yaml`.

## Operator check catalog — Tier 2 (blocking, RBAC)

### RBAC Permissions

- **Validates**: every `(verb, resource, group)` in
  `OPERATOR_RBAC_PERMISSIONS` resolves `allowed=true` via
  `SelfSubjectAccessReview`.
- **Source**: `check_rbac_permissions` and `OPERATOR_RBAC_PERMISSIONS` in the
  `aiperf-kube` operator preflight tier-1 checks
- **Fails if**: any permission probe returns `allowed=false`. Missing permissions are
  listed as `<verb> <group>/<resource>` (core-group resources have no `<group>/`
  prefix). A probe that raises instead — apiserver timeout, 5xx, or a
  `SelfSubjectAccessReview` response with no `status` block — is classified as
  transient and downgrades the check to `warn`, never `fail`.
- **Fix**: bind a Role or ClusterRole granting the listed verbs on the namespace.
  The operator Helm chart installs these by default
  (the chart's `clusterrole.yaml` and
  `benchmark-rbac.yaml` templates); the benchmark-pod Role is also built in code by
  `RbacSpec::role_rules` in the `aiperf-kube` operator RBAC objects.

The permission set covers 15 verbs over 8 resources: configmaps, roles,
rolebindings, pods, pods/log, events (all core / rbac), jobsets, jobsets/status
(jobset group).

`SelfSubjectAccessReview` reviews the operator ServiceAccount's identity.
It does not probe the benchmark pods' ServiceAccount, whose narrower Role is
built separately in code by `RbacSpec::role_rules` in
the `aiperf-kube` operator RBAC objects — see
[RBAC and Security](rbac-security.md). In
particular, `create jobsets` appearing in the list above is a requirement on the
caller, never on a benchmark pod.

## Operator check catalog — Tier 3 (concurrent, infra)

### JobSet Controller

- **Validates**: a deployment containing `"jobset"` in its name exists in
  `jobset-system` and has `ready_replicas > 0`.
- **Source**: `check_jobset_controller` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**:
  - `pass` — deployment found and ready.
  - `warn` — deployment found but not ready.
  - `warn` — deployment not found.
  - `skip` — cannot list `jobset-system` (403).
- **Fix**: `kubectl get pods -n jobset-system` to diagnose; reinstall the JobSet
  controller if missing.

### Service Account (operator only)

- **Validates**: if `spec.podTemplate.serviceAccountName` is set, the named service
  account exists in the target namespace.
- **Source**: `check_service_account` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**:
  - `skip` — no custom service account configured (operator uses default).
  - `pass` — service account exists.
  - `fail` — 404 on `read_namespaced_service_account`.
  - `warn` — any other API error (cannot verify).
- **Fix**: `kubectl create serviceaccount <name> -n <namespace>`.

### DNS Resolution

- **Validates**: a `kube-system` deployment carrying the canonical
  `k8s-app=kube-dns` label exists and is ready. The label is matched rather than a
  `"coredns"` name substring so sibling deployments like `coredns-monitoring` do
  not satisfy the check. Native worker groups resolve the controller Service for
  distributed control and artifact traffic, so a broken DNS plane prevents the
  workload roles from connecting.
- **Source**: `check_dns` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**: `pass` if ready, `warn` if found-but-not-ready or not found. The
  operator returns `skip` on a 403 listing `kube-system`.
- **Fix**: `kubectl get pods -n kube-system -l k8s-app=kube-dns`.

### Network Policies

- **Validates**: enumerates `NetworkPolicy` objects in the target namespace.
- **Source**: `check_network_policies` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**:
  - `pass` — no policies (pod-to-pod traffic unrestricted).
  - `warn` — at least one policy exists; lists all by name. AIPerf pods need
    controller-to-worker-group TCP traffic plus result and metrics access, so
    restrictive policies can break a run.
  - `skip` — 403.
- **Fix**: ensure policies allow the generated controller and worker-group
  Services and pod ports.

### Kueue Queue (operator only)

- **Validates**:
  - If `spec.scheduling.queueName` is set: the named `LocalQueue` exists in the
    namespace.
  - If not set and Kueue is installed: the namespace has the
    `kueue.x-k8s.io/default-queue-name` annotation.
- **Source**: `check_kueue_queue` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**:
  - `pass` — queue exists, or namespace has default-queue annotation.
  - `fail` — explicit `queueName` set but Kueue is not installed or the
    `LocalQueue` is not found.
  - `skip` — Kueue CRD not installed and no queue was requested.
  - `warn` — Kueue installed, no queue configured; job will bypass gang-scheduling.
- **Fix**: create the `LocalQueue`, set `scheduling.queueName`, or annotate the
  namespace with `kueue.x-k8s.io/default-queue-name`.

### Pod Security Admission (operator only)

- **Validates**: reads the `pod-security.kubernetes.io/enforce` label on the
  namespace. AIPerf workload containers run as non-root (UID 1000) with
  `seccomp=RuntimeDefault` and drop all capabilities, so they are compatible with
  `privileged` and `baseline`. The `restricted` level adds further constraints
  (runAsNonRoot, allowPrivilegeEscalation=false, locked seccomp/capabilities, no
  host paths) that the AIPerf pod template has not been fully audited against.
  The default remote cache uses a private subPath in a pod-local emptyDir,
  initialized without root or added capabilities using the workload's security
  context. This does not establish restricted-namespace compatibility for the
  complete workload. An authored
  `AIPERF_DATASET_REMOTE_CACHE_DIR` with a non-default literal value or
  `valueFrom`, a mount at `/run/aiperf/remote-cache`, or an effective
  `remote-cache` volume (including an `extraPodSpec.volumes` replacement)
  selects custom preprovisioned storage without the synthesized cache init or
  subPath. Repeating the default path `/run/aiperf/remote-cache` does not select
  custom storage. Custom storage must independently satisfy restricted PSA and
  the cache trust boundary.
- **Source**: `check_pod_security_admission` in the `aiperf-kube` operator preflight infrastructure checks
- **Status**:
  - `pass` — no PSA label, or label is `privileged` or `baseline`.
  - `warn` — label is `restricted` (not yet verified compatible) or unknown PSA
    level, or namespace lookup failed.
- **Fix**: usually informational; relabel the namespace if the enforced level
  blocks pod creation.

## Operator check catalog — Tier 3 (concurrent, resources)

Four checks — `Node Resources`, `Per-Node Schedulability`, `Resource Quotas`, and
`Memory Estimation` — are short-circuited to `skip` when `spec.resourceMode=none`
(controller and worker CPU/mem requests and limits are intentionally omitted).
`Node Selector Match` and `Tolerations` inspect placement rather than capacity and
still run. See `OperatorPreflightChecker::resource_mode_skip`.

### Node Resources

- **Validates**: free CPU and memory across Ready, uncordoned nodes is at least
  the deployment's estimated requirement (controller pods + `workers * worker-pod`).
  The operator excludes Ready nodes whose
  `NoSchedule` / `NoExecute` taints are not tolerated by
  `spec.podTemplate.tolerations`, so a cluster of all-tainted GPU nodes does not
  report false capacity for a CPU-only workload.
- **Source**: `check_node_resources` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `pass` — cluster has sufficient aggregate free capacity.
  - `warn` — aggregate shortfall. Message includes required vs. available CPU/mem.
    The operator also warns when no nodes exist at all, or when no node is both
    Ready and schedulable.
  - `fail` (operator, opt-in strict mode) — with
    `AIPERF_PREFLIGHT_STRICT_RESOURCES=true`, an aggregate shortfall against
    total *allocatable* (not free) capacity fails the job instead of warning —
    but only after observation, not on a single snapshot. Because advertised
    allocatable oscillates (kubelet re-asserts real capacity, tainted/NotReady
    nodes recover, autoscalers
    add capacity), the operator polls capacity for
    `AIPERF_PREFLIGHT_STRICT_CONFIRM_SECONDS` (default 12s; keep it below
    `AIPERF_PREFLIGHT_TIMEOUT` so the polling has budget) and rejects the job
    only when NO sample in the window fits. Any fitting sample downgrades to
    the normal warn/pass evaluation, so a job whose capacity recovers
    mid-window is never permanently rejected. Strict mode is off by default:
    production deployments may legitimately over-commit or queue while the
    cluster autoscales, so the default stays warn-and-proceed.
- **Fix**: reduce worker count, add nodes, or right-size the native pods via
  `AIPERF_K8S_WORKER_POD_*` and `AIPERF_K8S_SYSTEM_CONTROLLER_*`.

### Node Selector Match (operator only)

- **Validates**: at least one Ready node has labels matching every
  key/value pair in `spec.podTemplate.nodeSelector`.
- **Source**: `check_node_selector_match` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `skip` — no `nodeSelector` specified.
  - `pass` — one or more nodes match.
  - `fail` — no Ready nodes match the selector.
- **Fix**: label an existing node (`kubectl label node <name> key=value`) or drop
  the selector from the CR.

### Per-Node Schedulability (operator only)

- **Validates**: at least one Ready node (matching any `nodeSelector`) has
  allocatable capacity to fit the single largest pod in the deployment (max of
  controller-pod and worker-pod CPU/mem).
- **Source**: `check_per_node_schedulability` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `pass` — at least one node can fit the largest pod.
  - `fail` — no node can; reports the largest pod size in the message.
- **Fix**: add larger nodes or reduce per-pod requests/limits.

### Resource Quotas

- **Validates**: projected incremental CPU, memory, and Pod usage after the
  benchmark deploys stays under each matching `ResourceQuota` hard limit.
  Restart re-admission deducts verified existing role/replica slots once.
- **Source**: `check_resource_quotas` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `pass` — no quotas, or every evaluable matching quota and dimension has
    enough headroom.
  - `fail` — any genuine remaining shortage is found, including unrepresented
    demand that alone exceeds a hard limit. Genuine failures take precedence
    over warnings from other quotas or dimensions.
  - `warn` — an ownership/resource read fails, workload inventory changes
    during the read, usage does not cover incumbent charges, scope matching is
    undetermined, or a fully introduced workload is already over quota but
    needs no new capacity. Malformed usage with incumbents is unknown; with no
    incumbents it is absent only when the remaining-demand lower bound fits.
- **Fix**: request a quota increase, reduce worker count, or deploy to a
  different namespace. See the restart-accounting section below for scope and
  uncertainty details.

### Memory Estimation (operator only)

- **Validates**: consumes the native Config-v2 memory estimate the materializer
  produced (`--kube-materialize-job`) with the resolved config, total workers, and
  connections-per-worker. Flags configurations that are predicted to OOM.
- **Source**: `check_memory_estimation` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `pass` — estimator returned no warnings.
  - `warn` — estimator produced warnings; hints are the estimator's own
    recommendations.
- **Fix**: follow the estimator hints — usually reduce concurrency, reduce
  dataset size, or raise the pod memory ceiling via `AIPERF_K8S_*_MEMORY`.

### Tolerations (operator only)

- **Validates**: if `spec.podTemplate.tolerations` is set, at least one node has
  a taint whose `key` matches a configured toleration key.
- **Source**: `check_tolerations` in the `aiperf-kube` operator preflight resource checks
- **Status**:
  - `skip` — no tolerations configured.
  - `pass` — at least one tainted node matches.
  - `warn` — no matching tainted nodes (tolerations may be unnecessary).
- **Fix**: either taint the intended nodes or remove the tolerations from the CR.

## Operator check catalog — Tier 3 (concurrent, workload)

### Secrets

- **Validates**: every secret referenced by the pod template —
  `imagePullSecrets`, `volumes[].secret.secretName`, and
  `env[].valueFrom.secretKeyRef.name` — exists in the namespace; required
  `secretKeyRef.key` entries must also be present. References marked
  `optional: true` retain Kubernetes' optional-secret semantics.
- **Source**: `check_secrets` in the `aiperf-kube` operator preflight workload checks
- **Status**:
  - `skip` — no secrets referenced.
  - `pass` — all secrets readable.
  - `fail` — a required secret returned 404 (or another non-403 error) or a
    required key is absent.
  - `warn` — at least one secret returned 403 (cannot verify).
- **Fix**: `kubectl create secret -n <namespace>` for missing names, or grant
  `get secrets` to the caller.

### Remote Datasets

- **Validates**: checks remote references against the rendered controller pod's
  environment, mounts, and service account. Anonymous probes do not use the
  submitting host's credentials. Preflight can probe S3 public readability only when
  the rendered controller explicitly binds the public S3 endpoint; unknown or
  custom endpoints are not probed. URL checks inspect credential shape and
  recognized expiry metadata, including redacted URLs.
  The HF probe requires exactly one literal rendered `HF_ENDPOINT` selecting
  `https://huggingface.co` (trailing slashes are accepted). Missing, duplicate,
  nonliteral, empty, or mirror endpoints skip the probe and warn, even if a token
  is present. This also applies to an omitted endpoint on the first-party
  default image: image names and mutable tags do not establish runtime endpoint
  provenance, and preflight does not inspect image environment.
- **Source**: the remote-dataset preflight policy in `aiperf-kube`, shared by
  submission and operator reconciliation.
- **Status** (worst result across references):
  - `skip` — no remote dataset references.
  - `fail` — a confirmed private/gated HF source has no valid Secret-backed
    token environment entry or mounted-token evidence; a credential-shaped URL
    has expired or has malformed, partial, or out-of-range recognized expiry
    metadata; or admitted references cannot be decoded.
  - `warn` — HF authentication requirements cannot be determined; S3 anonymous
    readability is unverified and no complete Secret-backed AWS key pair (plus
    session token when present) is declared, including when a nondefault service
    account is present; or a credential-shaped URL expires in less than one hour.
  - `pass` — no failure or warning above. Credential evidence is not proof of
    IAM permissions, token validity, origin access, or in-pod connectivity.
- **Fix**: provide a named/keyed, nonoptional Secret-backed HF token or a valid
  mounted token at the selected token-file path. For S3, provide a Secret-backed
  AWS key pair or configure the workload's AWS identity; region/profile settings
  alone do not establish credential evidence. Refresh expiring URLs in both the
  Secret and regenerated manifest. If the intended endpoint is
  the public Hub, explicitly set `--env-vars HF_ENDPOINT=https://huggingface.co`
  or one literal `spec.podTemplate.env` entry with that value; this selects the
  actual pod endpoint over image and `envFrom` defaults and enables the anonymous
  public/private check. Do not apply that override to a workload intended to use
  a mirror: retain its endpoint settings and verify access from the
  controller pod. An unavailable probe is not a public-access verdict;
  default-image private-without-token rejection is not established without the
  explicit endpoint. For a selected public endpoint with an inconclusive probe,
  check connectivity and whether offline mode is intentional.

Submission runs the same policy after network-free configuration resolution and
credential-transport validation, before host pinning or resource creation.
Direct (`--no-operator`) submission checks the rendered controller; operator
submission uses declared evidence until reconciliation can inspect the final
JobSet. A `fail` stops submission and a `warn` allows it to proceed. Standalone
`aiperf kube preflight` does not run this check, with or without `--config`; a
successful standalone report does not establish remote-dataset readiness.

### Image Reference

- **Validates**: the configured image has a well-formed reference and a pull path
  that is plausibly authenticated. The check does not contact the registry.
- **Source**: `check_image_reference` in the `aiperf-kube` operator preflight workload checks
- **Status**: `fail` on an empty image; `warn` on either an
  implicit `:latest` tag (neither tag nor digest present — inconsistent deployments
  across reconciles) or a registry outside `PUBLIC_REGISTRIES` (`docker.io`,
  `registry-1.docker.io`, `ghcr.io`, `quay.io`, `nvcr.io`, `registry.k8s.io`) with
  no `imagePullSecrets` configured; otherwise `pass`.
- **Fix**: pin an explicit tag; add `imagePullSecrets` for private registries.

### ConfigMap Size (operator only)

- **Validates**: the generated benchmark ConfigMap's data payload fits within
  Kubernetes' 1 MiB per-ConfigMap limit (`CONFIGMAP_MAX_SIZE_BYTES`).
- **Source**: `check_configmap_size` in the `aiperf-kube` operator preflight workload checks
- **Status**:
  - `pass` — size below 1 MiB; exact byte count reported.
  - `fail` — over 1 MiB (API server would reject the Create), or the size could
    not be computed at all.
- **Fix**: reduce input-dataset size, move large fixtures to a `PersistentVolume`,
  or drop optional config fields.

### Dry Run (operator only)

- **Validates**: posts the generated JobSet manifest with `dryRun=All`. Catches
  admission-time rejections (OPA/Gatekeeper, validating webhooks, schema errors)
  before the CR is admitted.
- **Source**: `check_dry_run` in the `aiperf-kube` operator preflight workload checks
- **Status**:
  - `pass` — API server accepts the manifest.
  - `fail` — API server rejects; error body is parsed and surfaced.
  - `warn` — transient network/timeout error.
- **Fix**: read the API server's error message; usually points to a missing
  label, a forbidden field, or an admission-controller rule.

## Skipping preflight

### Skipping the endpoint reachability probe

Endpoint reachability has a single operator-side probe. In the create handler,
after spec validation and before the preflight tiers run, the operator probes
endpoint reachability (`apply_endpoint_probe` in
the `aiperf-kube` operator create handler) and records an `EndpointReachable`
condition. Setting `spec.skipEndpointCheck: true` in the AIPerfJob YAML makes
the operator skip this probe and proceed without setting the condition. The
native `aiperf kube profile` command has no `--skip-endpoint-check` flag; set
the field in an AIPerfJob file instead.

```yaml
spec:
  skipEndpointCheck: true
```

Direct `--no-operator` mode performs no client-side endpoint reachability
probe.

Source: the typed `AIPerfJobSpec::skip_endpoint_check` contract in
`aiperf-core`'s Kubernetes contracts and the operator endpoint probe in the
`aiperf-kube` create handler.

### `spec.resourceMode=none`

Setting `resourceMode: none` on the `AIPerfJob` spec causes the operator's
resource-capacity checks (`Node Resources`, `Per-Node Schedulability`,
`Resource Quotas`, `Memory Estimation`) to return `skip`. Use this when pod
resource requests and limits are intentionally omitted so the scheduler can
fit pods anywhere. See `OperatorPreflightChecker::resource_mode_skip`.

### Per-check skip conditions

Several checks `skip` automatically when they have nothing to validate:

| Check | Skips when |
|---|---|
| Service Account | `serviceAccountName` not set |
| Node Selector Match | `nodeSelector` not set |
| Tolerations | `tolerations` not set |
| Secrets | no secrets referenced |
| Remote Datasets | no remote dataset references |
| Kueue Queue | Kueue CRD not installed *and* no `scheduling.queueName` requested |

### `AIPERF_PREFLIGHT_TIMEOUT`

Increase the whole-preflight timeout if your cluster is slow to respond:

```bash
export AIPERF_PREFLIGHT_TIMEOUT=90
```

Default: 30 s. Range: 0 (exclusive) to 120 s. Set on the operator pod's
environment — not on the CLI. See the `aiperf-kube` operator configuration.

## Exit codes

When `aiperf kube preflight` produces a report, its exit code follows the
aggregate `passed` verdict over all native diagnostics, not a single CR-access
check:

| Condition | Exit code |
|---|---|
| Every error-severity diagnostic has `ok=true` (`passed=true`) | `0` |
| Any error-severity diagnostic has `ok` other than `true` (`passed=false`) | `1` |

Warnings, informational results, and skipped checks do not independently make
the command fail. Input/materialization or command errors may fail before a
report is emitted; do not assume every failure produces JSON.

Source: `preflight` in the `aiperf` crate's `kube` module computes `passed`
from all checks and returns `0` or `1` from that verdict.

With `-o json`, inspect the top-level `passed` field:

```bash
aiperf kube preflight -o json > preflight.json || echo "preflight failed"
jq -e '.passed' preflight.json
```

## Further reading

- [ai-debugging-guide.md](ai-debugging-guide.md) — interpreting operator
  `PreflightReport` and surfacing failures. The preflight-related CR status
  conditions are `PreflightPassed` and `PreflightHasWarnings`
  (`ConditionType` in `aiperf-core`'s Kubernetes contract status types).
- [configuration.md](configuration.md) — CRD fields consumed by preflight
  (`resourceMode`, `scheduling.queueName`, `podTemplate.nodeSelector`,
  `podTemplate.tolerations`, `podTemplate.serviceAccountName`).
- [production.md](production.md) — recommended RBAC, Kueue setup, and PSA
  configurations for production clusters.

## Restart ResourceQuota accounting and warnings

Operator restart re-admission does not add an already-created benchmark Pod to
ResourceQuota usage a second time. The checker verifies the AIPerfJob → JobSet →
Job → Pod ownership chain and counts each rendered role/replica slot once,
regardless of whether its Pod is Pending, Running, or mutated by admission.
Undeclared Burstable limits retain a request-sized lower bound for
`limits.cpu` and `limits.memory`; LimitRange-defaulted incumbent limits remain
in current usage.

For each ordinary Pod, request and limit demand starts with
`max(sum(regular containers), max(init containers))` for CPU and memory.
Planned regular and init requests default from explicit limits before that
formula; the request-sized lower bound for undeclared limits remains.
`spec.overhead` is always added to requests but only to nonzero limits. Overhead
that RuntimeClass or another admission step adds only after rendering is not
predicted. Kubernetes-valid JSON numeric resource quantities are normalized to
strings before typed decoding. `pods` and compute-resource usage include
nonterminal Pods whose
`metadata.deletionTimestamp + metadata.deletionGracePeriodSeconds` has not yet
expired; `Succeeded`, `Failed`, and grace-expired Pods do not contribute compute
demand. A missing metadata grace does not expire that charge. `count/pods`
instead counts every stored Pod, including terminal or grace-expired objects.
A nonterminal Job can also require an anticipated replacement for a failed Pod
while the Job's `status.failed` is at or below `backoffLimit`. That replacement
contributes its full planned requests, limits, lifecycle `pods`, and
stored-object `count/pods` charge. For a grace-expired nonterminal Pod,
replacement compute timing is unevaluable because ResourceQuota `status.used`
can lag the injected clock: the result warns rather than producing a
duplicate-charge failure or an unsupported pass. Its additional stored object
still contributes `count/pods`, so a genuine object-count shortage can fail.
Any succeeded Pod suppresses replacement for its slot, even before the Job records
a terminal condition; `Complete`/`Failed` Jobs create no replacements. These
independent dimensions are both evaluated, with exact integral object-count
quantities including scientific notation such as `1e3`. Restartable init sidecars use a different Kubernetes scheduling formula,
so their demand is unevaluable and warns rather than passing with a
regular-container-only total. Deletion expiry uses the operator's injected,
UTC-anchored clock, not the PodSpec `terminationGracePeriodSeconds` field.

The ResourceQuota result can warn instead of pass or fail when incremental
capacity is unknown. Warning categories include an ownership/resource read
failure, workload inventory changing while quota usage is read, quota usage not
covering verified incumbent charges, and scope matching that cannot be
determined for this workload. Quotas with nonmatching scopes are ignored;
matching scopes retain their normal enforcement. BestEffort/NotBestEffort use
per-role regular and init-container resources, with mixed-role QoS unknown.
Absent or zero-valued resources do not prove BestEffort: LimitRange can fill
absent requests or limits, and other mutating admission can change declared
values.
Terminating/NotTerminating use PodSpec `activeDeadlineSeconds >= 0` versus an
absent deadline; zero is Terminating, and a Job-only deadline is not enough. PriorityClass uses `priorityClassName` and its selectors;
absent priority that admission can default is unknown. Restart scope decisions
use the verified live JobSet. A fully introduced workload
whose current usage is above its hard quota also warns rather than fails when
it needs no new capacity. Malformed usage with incumbent charges is unknown;
with no incumbents it is absent unless unrepresented demand alone exceeds the
hard limit, which fails.

When the inventory is readable and stable, every applicable quota and resource
dimension is evaluated before the verdict. A genuine remaining request, limit,
or Pod-count shortage fails even when another quota or dimension is uncertain.
These checks do not reserve capacity and Kubernetes admission remains
authoritative. In particular, ResourceQuota `status.used` is an aggregate with
no per-Pod identity. A stable-but-stale Pod inventory plus unrelated namespace
usage can numerically mask a missing incumbent. For example, with planned
controller/worker requests of 100m + 3350m and a 3450m hard limit, 100m of
foreign usage can mask an absent controller: local accounting can report no new
demand while recreating that controller would produce 3550m of real usage and
fail admission. The ownership and inventory brackets cannot distinguish that
snapshot from a fully introduced workload. A local PASS is therefore a
preflight observation, never proof of quota enforcement or a guarantee that a
subsequent Pod create will be admitted.
