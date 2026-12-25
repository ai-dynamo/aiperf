<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Chart and cluster configuration

Read exact versioned values in `deploy/helm/aiperf-operator/values.yaml`, schema in
`values.schema.json`, `Chart.yaml`, and templates before constructing an overlay.
`make check-chart-consistency` (the `helm_chart_values_match_the_operator_defaults`
test in `crates/kube/src/operator/config.rs`) verifies code/chart defaults; the
repository's Helm publishing workflow owns OCI/release distribution. This is
operational guidance, not another copied chart schema or a fixed release pin.

## Configuration ownership

| Group | Responsibility and important interaction |
| --- | --- |
| `image`, `imagePullSecrets` | Operator pod image/tag/policy and pull secrets; benchmark namespace/CR secrets remain separate |
| `defaults` | Default benchmark image/pull policy; verify rendered resolved value |
| `operator` | Required single replica, resources, placement, watch namespaces, metrics and the named lifecycle/results `operator.env` keys |
| `resultsServer`, `dashboard` | Native results/dashboard roles and their resources/ports; inspect the current command/image rather than assuming the Python AIPerf implementation |
| `storage` | PVC versus ephemeral emptyDir, size/class/access mode/mount path and retention consequences |
| `serviceAccount`, `rbac` | Actual identities, operator and benchmark/discovery RoleBindings |
| `benchmarkRbacNamespaces` | Existing authorized benchmark namespaces, not namespace creation |
| `serverMetricsDiscoveryNamespaces` | Existing inference namespaces and service-account subjects |
| `kueue` | Optional queue objects, quota, default queue and priority routing |
| `ingress`, `networkPolicy` | Reachability, namespace/CIDR controls and TLS audience |
| `serviceMonitor` | Metrics integration conditional on CRD and nonzero metrics port |
| `tests` | Actual test image/selection/RBAC, independently gated from primary RBAC |
| `podTemplate`, `chaos` | Explicitly scoped process-namespace and test routing overrides, not default production settings |

Closed schema maps reject unknown keys. Free-form resource/annotation/placement
maps do not make `operator.env` an arbitrary env pass-through: the Deployment
renders only the named keys in `templates/deployment.yaml`. Inspect the template for how a requested
tunable reaches its consuming process; silently unrendered keys are not configured.

The named keys cover monitor interval/initial delay, job timeout, pod restart
threshold, results retention/retry/delay/compression, endpoint check timeout and
DNS retries, and the API service port.
Resource tunables are separate from these keys. Any approved live Deployment env
patch targets only the intended container, is recorded as drift, and must be
reconciled with a later Helm upgrade that can remove it.

## Placement, storage and identity

Tolerations permit scheduling but do not attract it; pair them with actual allowed
selectors/affinity. Default dedicated/architecture tolerations are not universal.
Select CPU-control-plane placement without implicitly claiming GPU resources.
Use immutable images supporting the selected node architectures, and verify live
image IDs; `IfNotPresent` plus a rebuilt mutable tag can keep running a stale image.

Empty storageClassName means omit the field/use cluster default. No default class
can leave PVCs pending; WaitForFirstConsumer can legitimately wait for scheduling.
ReadWriteOnce, single replica and Recreate interact with volume attachment and
recovery; RWX is not automatically necessary or sufficient for durable recovery.
EmptyDir results die with the pod. Budget retention by actual artifacts, not just
CR count. Do not remove PVCs or secrets as generic error cleanup.

The chart's single replica has no general HA/leader-election guarantee. Read
actual completion/recovery implementation before promising exactly-once harvest.
Rollout does not replace in-flight benchmark images. Keep old/new image/CRD identity
and a scoped recovery path before upgrades.

## RBAC and network posture

`operator.watchNamespaces` limits observation, not ClusterRole authority.
`rbac.create=false` removes primary and benchmark/discovery grants: reconstructing
only operator access can strand workloads. `tests.enabled=false` is also needed
when a zero-cluster-RBAC install is intended, because helm-test grants are separate.
An explicitly reused service account must be named rather than falling back to
the namespace default by accident. Inspect rendered subjects and every namespace.

Preserve narrowly named Secret reads rather than adding list/watch privileges.
Preserve the chart's deliberate pod/log and JobSet/status verb boundaries; do not
widen privileges to silence a 403. Inspect pod security defaults, immutable CRD
fields and required result/data-path access together. Harden concrete boundaries
without silently removing supported benchmark behavior.

NetworkPolicy reachability depends on namespace labels, allowed namespaces/CIDRs,
DNS, actual apiserver ports, benchmark endpoints and metrics consumers. A rendered
policy is not proof that the cluster CNI enforces it. Test authorized paths and
negative controls before claiming isolation. Chart metrics, service/ingress and
dashboard ports must remain consistent; do not infer an exposed service from a
container port alone.

## Kueue and capacity

Install only the intended supported Kueue version with JobSet integration enabled.
Queue-object rendering can be conditional on cluster capabilities; inspect rendered
objects. ResourceFlavor/ClusterQueue/LocalQueue names, namespaces and quotas must
match actual workload placement. GPU quota is absent unless configured; CPU/memory
quota does not imply GPU accounting.

Queue resolution is per-job scheduling queue, then operator default, then none.
The operator's resolved queue label and JobSet suspension implement admission;
Kueue's namespace-default annotation is a separate webhook path. Do not assume
setting that annotation reproduces all operator phase/label behavior. Inspect
Workload admission/quota conditions and actual suspended JobSet.

## Native workload resource model

The resource slots in `crates/kube/src/operator/objects/environment.rs` are
SYSTEM_CONTROLLER (75m/192Mi), SWEEP_CONTROLLER (75m/512Mi), RESULTS_SIDECAR
(25m/192Mi), and WORKER_POD (3350m/6Gi) at this source revision. Controller and
worker-group are native processes; Python AIPerf's records/timing/dataset/event-bus
manager resource variables do not apply. Re-read the current environment owner before
changing budgets; workload pod env is not the renderer's resource configuration.

Inspect actual admitted requests/limits, resourceMode, LimitRange/quota and node
usage. Requests are not ceilings; source defaults are not evidence of the final
pod's QoS or effective cgroup constraints. Measure contention before diagnosing a
stall as CPU starvation. Do not turn one observed request-count cliff into a
universal sizing rule.

## Installation proof

Retain scoped render/lint/check results, rollout and actual image identity, PVC
binding, service routes and selected helm tests. Test images may require a different
registry; disabled/unavailable tests remain unverified. Kind/local image loading
proves correctness only in that environment, not real-cluster storage/placement or
performance. CRDs project the committed Config-v2 schema; regenerate/check via the
current Make targets and inspect server-side upgrade scope before applying.
