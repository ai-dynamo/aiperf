---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Kubernetes Architecture Flow
---

# Kubernetes Architecture Flow

The public `aiperf kube` command surface is implemented by the native Rust
binary. Kubernetes reconciliation is the native `aiperf --kube-operator` role,
composed from the kube crate's reconcile machinery and
its client-bound handlers. This is a
control-plane boundary, not a benchmark-execution boundary: workload roles run
the native executable.

## Current topology

An operator-managed benchmark produces one JobSet with these workload pods:

| Pod | Containers | Responsibility |
|---|---|---|
| Controller | native `controller`; native `results-sidecar` | Resolve and run the benchmark controller, own artifacts in `/results`, and expose completed artifacts. |
| Worker | one native `worker-group` | Execute one distributed worker-group role. Each JobSet worker replica is one worker-group pod. |

The JobSet has no separate `system_controller`, `dataset-manager`,
`timing-manager`, `records-manager`, `api`, `event-bus-proxy`,
`gpu-telemetry-manager`, `server-metrics-manager`, `worker-group-manager`, or
`record-processor` containers.

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart LR
    accTitle: Kubernetes execution topology for operator and direct submissions
    accDescr: The native CLI either submits a custom resource for the native operator or creates resources directly; both paths launch the same native controller, results sidecar, and worker-group roles.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLI["Native CLI (input)"]:::src -->|"submits custom resource"| CR["AIPerfJob or AIPerfSweep (state)"]:::store
    CLI -->|"creates resources directly"| DIRECT["Direct Kubernetes resources (stage)"]:::stage
    CR -->|"reconciles lifecycle"| OP["Native operator (stage)"]:::stage
    OP -->|"creates JobSet"| JOB["JobSet (state)"]:::store
    DIRECT -->|"creates JobSet"| JOB
    JOB -->|"runs controller and sidecar"| CTRL["Controller pod: native controller + native results-sidecar (run)"]:::out
    JOB -->|"runs distributed workers"| WORK["Worker-group pods (run)"]:::out
    CTRL -->|"exchanges execution data over Velo"| WORK
    CTRL -->|"writes and serves final artifacts"| RESULTS["Results volume and result service (result)"]:::out
```

The native CLI submits an AIPerfJob for operator reconciliation, or creates
direct resources itself. In operator mode the native materializer resolves the
run before the JobSet starts. The controller exchanges execution data with
worker groups over Velo and writes `/results`; its native results sidecar serves
that tree read-only for collection.

## Submission and materialization

`aiperf kube` parses public commands in the `aiperf` crate's kube module. In operator
mode, the operator admits Kubernetes-owned fields and invokes the
private native materializer for the canonical resolved run. The materializer
returns opaque native run material; the operator does not become a second
benchmark configuration or planner implementation.

The controller receives its resolved run through its mounted benchmark
configuration and starts as `aiperf controller --benchmark-run ...`. A worker
group receives its role material and a controller address, then fetches its
sliced distributed envelope over Velo. Worker pods do not need the controller
ConfigMap.

### Admission-time validation

`on_create` here means the handler that fires after the apiserver has
already admitted and persisted the CR — distinct from the opt-in
`ValidatingAdmissionWebhook` described below, which runs *before* admission.
Both AIPerfJob and AIPerfSweep fail fast at `on_create`, before any RBAC or
JobSet is provisioned, instead of discovering an invalid Config-v2 or
sweep-plan declaration only after a controller pod schedules and pulls its
image:

- AIPerfJob: the create handler in the kube crate's operator handlers pipes
  the admitted CR through the private `--kube-materialize-job` role, which
  returns the opaque canonical `BenchmarkRun` the operator mounts.
- AIPerfSweep: the sweep validator in the kube crate's operator HTTP module
  pipes the admitted CR
  through the private `--kube-validate-sweep` role, which runs the exact same
  Config-v2 + sweep-plan validation the bound sweep controller
  (`aiperf --kube-sweep-controller`) performs at the start of every
  reconcile — one shared implementation
  (`validate_admitted_sweep_config`/`resolve_adaptive_sweep_plan` in
  the `aiperf` crate's kube roles module), not a second one. It has no network or
  cluster access and returns nothing on success; the operator still never
  decodes `spec.benchmark`/`spec.sweep`.

Both private roles are bounded subprocesses run through the shared plumbing
in the kube crate's operator engine native-role module (bounded stdin/stdout/stderr,
a timeout, and cancellation-safe termination). A transport failure (the role
process could not run) is a retryable error, so the engine re-dispatches it; a
rejection or a malformed response is permanent.

### Materialization/validation rejection diagnostics

Config-v2 authoring can echo tenant literals (header values, template
variables) back into a `serde`/`serde_yaml` error message, so a rejecting
role's stderr and its own logs stay a fixed, generic string. To still give an
operator an actionable reason, a rejecting role (`--kube-materialize-job` or
`--kube-validate-sweep`, exit code 2) writes one closed, value-free JSON
object to **stdout**:

```json
{"schemaVersion":"aiperf.kube-config-rejection.v1","diagnostics":[{"path":"benchmark.endpoint.timeout","code":"invalid_type"}],"truncated":false}
```

- `diagnostics` holds at most 16 `{path, code, message?}` entries; `truncated`
  is `true` when more findings existed.
- `path` is a dot/`[i]`-indexed field location built from the Config-v2
  decode error's location. A segment that names tenant-authored text — an
  open map's key (a header name, a template variable, an OTLP resource
  attribute, ...) or an unrecognized field's own name — is replaced by `*`.
  Empty when no location is known.
- `code` is one of a closed, stable set (`unknown_field`, `missing_field`,
  `invalid_type`, `invalid_value`, `out_of_range`, `conflict`, `unsupported`,
  `too_large`, `invalid`).
- `message`, when present, contains only fixed, non-interpolated elaboration
  selected by `code`; a sensitive unknown field also carries the shared
  redactor's fixed marker. It never contains authored content.

The DTO, the closed code set, and the redaction-aware path builder live in
`aiperf_core::kubernetes_contracts::diagnostics`, shared by both the AIPerfJob
materializer and the AIPerfSweep admission validator
(the `aiperf` crate's kube roles module). The operator parses this payload
strictly — closed schema, size-bounded, unknown fields rejected, `code`
checked against the closed set, and every field redacted defensively
regardless — through the shared parser in
the kube crate's operator engine native-role module (`parse_kube_config_rejection`),
used by the materializer's create handler, the sweep validator, and the job
validator in the kube crate's operator module; each attaches the
result to its own rejection error, and the materializer and sweep-validator
handlers fold a bounded `path: code` summary into the resource's
`ConfigValid=False` status condition (and, for AIPerfJob, the
`spec_invalid` event) — the job validator's only consumer today is the
opt-in webhook below, which folds the same summary into an AdmissionReview
denial instead. Absent or invalid stdout falls back to a fixed generic
message; the underlying `anyhow`/`serde` error chain is never logged or
otherwise surfaced.

### Opt-in `ValidatingAdmissionWebhook` (before apiserver admission)

An opt-in (default off, `admissionWebhook.enabled` in the Helm chart)
`ValidatingAdmissionWebhook` lets `kubectl apply` of a malformed AIPerfJob/
AIPerfSweep be denied by the apiserver itself, before the object is ever
persisted — strictly earlier than the `on_create` path above, which only
runs once the apiserver has already admitted and stored the CR.

- Served in-process by the same operator container (not a new sidecar)
  via the admission server in the kube crate's operator HTTP module,
  started conditionally from its operator run handler on
  `AIPERF_ADMISSION_WEBHOOK_ENABLED`. The engine does not manage a dynamic
  `ValidatingWebhookConfiguration`; the Helm chart owns that object statically
  (`templates/admission-webhook.yaml`), including `failurePolicy` (rendered
  from `admissionWebhook.failurePolicy`, default `Ignore`) and
  `timeoutSeconds` (chart default 10s, well under the private roles'
  own 60s budget).
- The admission handler calls the `AdmissionValidator` trait
  (defined in that same operator HTTP module), implemented in production by
  `validate_via_native_role`, which dispatches
  to the job validator (`--kube-validate-job`,
  the kube operator job-validator module) or the sweep validator
  (`--kube-validate-sweep`, same role the `on_create` path already uses,
  the kube operator sweep-validator module) with a tighter
  `AIPERF_ADMISSION_WEBHOOK_VALIDATE_TIMEOUT_SECONDS` bound (default 5s)
  than either validator's own 60s default.
- `--kube-validate-job` (the `aiperf` crate's kube roles module) shares
  `resolve_admitted_job_request` with `--kube-materialize-job` and adds the
  same worker-replica derivation, controller-projection credential
  classification, and ConfigMap-size bound the materializer runs, so the
  validator accepts and rejects exactly what the materializer does while
  skipping only the endpoint probe and memory estimate — and, like
  `--kube-validate-sweep`, returns nothing on success and the same closed
  `RejectionReport` on exit code 2.
- A timeout, transport failure, or any other webhook-side infrastructure
  error resolves through the configured `admissionWebhook.failurePolicy`
  (passed to the operator as `AIPERF_ADMISSION_WEBHOOK_FAILURE_POLICY`):
  `Ignore` (the default) fails *open* (the object is admitted as if the
  webhook were absent), while `Fail` denies with a fixed, value-free message
  so the apiserver's own `failurePolicy: Fail` actually rejects. The
  `on_create` path above remains the sole authoritative, unconditional
  gate regardless of this webhook's outcome or even whether it is enabled.


## Execution and artifacts

The controller is the sole final-artifact owner. It writes the run's artifacts
to `/results` and commits the internal readiness marker only after final
publication. The native `results-sidecar` serves that read-only result tree; it
does not schedule, execute, or aggregate the benchmark.

The native controller exposes a progress API. `aiperf kube attach`
port-forwards it and subscribes to its WebSocket stream. Native worker
groups exchange distributed execution data with the controller over Velo.

## Operator and direct mode

The operator owns Kubernetes lifecycle work such as watching custom
resources, creating or adopting Kubernetes resources, and reacting to
cancellation and completion. It does not run a public CLI command or replace
the native controller and worker-group roles.

Direct mode bypasses the operator and creates namespace-scoped Kubernetes
resources from the native CLI. It uses the same native benchmark execution
roles: a controller, its results sidecar, and worker-group pods.

### Stable startup-failure claims

AIPerfJob recovery callbacks pin the parent resource version and accept
JobSet state only when its controller owner API version, kind, name, and UID
match the callback's immutable parent UID. Timeout, startup-failure, and result
salvage cleanup re-read that ownership and delete with the JobSet UID as a
precondition.

A stable startup-blocker deadline first re-reads the live parent and requires
a matching UID, a non-terminal phase, no spec or in-process
cancellation, no completion claim, no foreign failure claim, and a
`status.startupIssue` fingerprint matching the cached blocker. It then
atomically adds `aiperf.nvidia.com/startup-failure-claimed` with JSON Patch
tests for the parent UID, the resource version of that live read, and phase.
The resource-version test fences every other write, including the durable
completion claim, so the failure-cleanup claim and completion claim are
mutually exclusive; only the winner may enter JobSet deletion. A matching
persisted failure claim resumes cleanup after an operator restart. Pod watches
and stale-heartbeat recovery only persist critical startup diagnosis; the
cached-state deadline is the sole path that may claim, delete, and terminalize
that blocker. JobSet failure events use the same ownership fence before a
direct status patch.

## Source anchors

The kube command surface and its private roles live in the `aiperf` crate, the
reconcile engine, handlers, validators, and native-role plumbing in the kube
crate, the shared rejection contracts in the core crate, and the Helm chart's
admission-webhook manifest under the operator Helm chart's templates.
