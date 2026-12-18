---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: RBAC and Security
---

# RBAC and Security

AIPerf separates operator authority from workload authority.

- The native operator runs under the Helm-managed operator service
  account. Its ClusterRole permits the Kubernetes lifecycle actions required
  to reconcile AIPerf custom resources and create their owned resources.
- Benchmark workloads use namespace-scoped Role and RoleBinding material.
  Direct mode creates its per-benchmark Role, RoleBinding, ConfigMap, and
  JobSet from the native CLI. Operator mode creates the corresponding
  Kubernetes resources during reconciliation.
- The invoking user still needs the Kubernetes permissions required by the
  public native CLI command, including pod and port-forward access for
  `aiperf kube attach` and pod read access for log or result retrieval.

## Workload identities

The benchmark topology is a native `controller` and a native `results-sidecar`
in the controller pod, and one native `worker-group` per worker pod. RBAC is
granted to support those roles and their Kubernetes interaction.

The controller and worker-group receive bounded role material through mounted
Kubernetes resources. Worker-group bootstrap material is selected per group so
one worker pod does not receive another group's private bundle. Native roles
validate the bootstrap material before execution.

## Benchmark namespace Role catalog

The operator chart renders one namespace-scoped Role and RoleBinding per
benchmark namespace (`benchmarkRbacNamespaces` plus the release namespace) from
its benchmark RBAC template, gated on
`rbac.create`. The Role `<fullname>-benchmark` grants:

- `pods: get, list, watch` — benchmark pods discover peers for coordination.
- `jobset.x-k8s.io/jobsets: get, list, watch, patch` — pods signal completion
  via annotation patches. `patch` only: `update` (PUT) would let a pod replace
  the whole JobSet spec, and nothing in a pod does a PUT.
- `aiperf.nvidia.com/aiperfjobs` and `aiperfjobs/status: get, list, watch,
  patch` — pods read config and patch status, `patch` only for the same reason.

The RoleBinding binds the namespace's `default` ServiceAccount. With
`rbac.create=false`, provision the equivalent Role and RoleBinding out of band.

Server-metrics endpoint discovery in *another* namespace uses a separate,
narrower grant. Each `serverMetricsDiscoveryNamespaces` entry renders a
`<fullname>-metrics-discovery` Role and RoleBinding in that existing inference
namespace, granting read-only `pods: get, list, watch`. An entry is either a
plain namespace string (binding the benchmark namespaces' `default`
ServiceAccount) or a `{namespace, serviceAccounts}` map to bind custom
ServiceAccounts (`podTemplate.serviceAccountName`). The chart does not create
those namespaces.

## Result and credential boundaries

The controller owns `/results`. The results sidecar mounts that result tree
read-only and serves completed artifacts; it is not an execution or credential
broker. Keep credentials in the Kubernetes mechanisms intended for them, and
do not place secrets in command arguments, result paths, logs, or user-visible
status fields.

## Operator Secret creation

In this guide a *Role*, *ClusterRole* and *RoleBinding* are Kubernetes RBAC
objects, while an *AIPerf role* (`controller`, `worker-group`,
`results-sidecar`) is one of the processes the operator launches.

The operator mints opaque per-run and per-sweep private credentials as
Kubernetes Secrets before launch (create, then read back if the Secret already
exists) and workloads consume them through `secretKeyRef` environment entries.
These credentials never go into ConfigMaps.

Secret `create` and `patch` come from two places, and the operator's scope
decides which applies. The operator's default scope is cluster-wide: with an
empty `operator.watchNamespaces` the deployment renders `--all-namespaces`, and
the bootstrap Secret is created in the *workload's* namespace, so no chart-time
Role can cover it. In that mode the operator ClusterRole grants
`secrets: create, patch` cluster-wide, alongside the `secrets: get` it always
holds. With a non-empty `operator.watchNamespaces` the ClusterRole stays
read-only on Secrets and the grant is namespace-scoped instead: a Role named
`<fullname>-operator-secrets` (`secrets: get, create, patch`; no list, watch,
update, or delete) and a RoleBinding to the operator ServiceAccount only, in
the release namespace, each `benchmarkRbacNamespaces` entry, and each
`operator.watchNamespaces` entry. Both grants are gated on `rbac.create`; with
`rbac.create=false`, provision the equivalent RBAC out of band. The operator
holds `patch` only so it can delegate: Kubernetes RBAC escalation prevention
rejects a per-sweep controller Role granting verbs the operator lacks, and the
operator itself never patches Secrets. Benchmark and default ServiceAccounts
receive no Secret rights, and cleanup relies on owner references.

`operator.watchNamespaces` and `benchmarkRbacNamespaces` entries must be literal
namespace names. The operator itself accepts namespace patterns (globs,
`!`-exclusions, comma lists) and expands them against live namespaces, but the
chart can only render a Role for a name it can read at install time, and a
non-empty list also removes the cluster-wide Secret grant. A pattern would
therefore leave the namespaces it selects without Secret `create`, so the render
fails with a message naming the entry. To cover namespaces you cannot enumerate,
leave `operator.watchNamespaces` empty and accept the cluster-wide grant, or
provision the equivalent RBAC out of band with `rbac.create=false`.

**Comparison with the Python chart.** The Python operator's ClusterRole holds
`secrets: get` only, because its pods read an operator-written ConfigMap and the
operator does not create Secrets. The native default scope therefore holds more
than the Python chart: `create` and `patch` cluster-wide, in addition to
`get`. The least-privilege alternative is a namespace-limited install: set
`operator.watchNamespaces` (and `benchmarkRbacNamespaces` for extra benchmark
namespaces) and the ClusterRole holds only `secrets: get`, while the write verbs
exist only as a namespaced Role in each listed namespace. Choose that mode when a
cluster-wide Secret write grant is unacceptable; the trade-off is that
benchmarks can run only in those namespaces.

Each AIPerfSweep gets a pre-created, sweep-owned staging Secret
(`aiperf-sweep-<sweep>-stage`). The per-sweep controller ServiceAccount's Role
grants `secrets: get, patch` on that exact name only, so the native controller
can publish each child's private slots there before the child's public
ConfigMap and AIPerfJob exist and prune them after acknowledgement. The
operator only reads the record, fences it to the sweep UID, generation, epoch,
child, and public run digest, and copies the slots into the child's immutable
bootstrap Secret.

Limits:

- Kubernetes cannot restrict `create` by `resourceNames` in a chart-time Role,
  so the operator can create and patch any Secret in those namespaces.
  Per-name enforcement is not claimed.
- With an empty `operator.watchNamespaces` (`--all-namespaces`) the chart cannot
  enumerate namespaces, so the operator ServiceAccount holds `secrets: create,
  patch` cluster-wide in that mode and per-name enforcement is not claimed
  there either. A namespace-limited install (`operator.watchNamespaces`
  non-empty) renders no cluster-wide Secret write verb.

## Review checklist

- Use a namespace-scoped RoleBinding for benchmark workload access.
- Limit the operator's ClusterRole to its reconciler responsibilities.
- Confirm that workload images and service accounts match the intended
  namespace and owner references.
- Confirm that the controller and worker-group use only their assigned
  bootstrap material.
- Confirm each role pod mounts its bootstrap Secret projection only in the
  copy init container. The projection is world-readable (`defaultMode: 0o444`)
  so a non-root init container can read the root-owned Secret file; the private
  copy the role reads is exact 0600, and no other container mounts the source.
- Treat artifact paths and externally supplied Kubernetes object names as
  untrusted input.

## Source anchors

- The operator chart's ClusterRole template.
- The operator chart's Secret RBAC template.
- The operator chart's Deployment template.

The native kube command surface lives in the aiperf crate's `kube` module. The
operator's JobSet objects and their helpers live in the kube crate's
`operator::objects::jobset` and `operator::objects::jobset_helpers` modules.
