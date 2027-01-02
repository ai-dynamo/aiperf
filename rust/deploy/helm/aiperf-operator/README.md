<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# aiperf-operator Helm chart

Deploys the AIPerf Kubernetes operator, its benchmark, sweep and eval CRDs (`aiperfjobs.aiperf.nvidia.com`, `aiperfsweeps.aiperf.nvidia.com`, `aiperfevals.aiperf.nvidia.com`), the results-server sidecar, an optional dashboard sidecar, and optional RBAC / storage / ingress / NetworkPolicy / Kueue / ServiceMonitor resources.

The benchmark/sweep CRDs are mirrored by `crates/core/src/kubernetes_contracts`
(`aiperf_core::kubernetes_contracts`);
`AIPerfEval` is owned by `crates/aiperf/src/kube/deployment`. Update templates,
Rust contracts and shared fixtures together. Run `make check-native-contracts`
and `python tools/check_eval_crd.py`; CEL rules also need a live API server check.

The release workflow publishes this repository's chart to `oci://ghcr.io/ai-dynamo/charts/aiperf-operator` and attaches the packaged chart and standalone CRDs to the [GitHub Release](https://github.com/ai-dynamo/aiperf/releases). The chart version and `appVersion` match the release tag. A suffixed release such as `X.Y.Z-post.1` is a SemVer prerelease to Helm, so install it with an explicit `--version`.

OCI installation requires a published release; until one exists, use the source checkout below. For a private package, authenticate with `helm registry login ghcr.io` using credentials with package-read access before installing or upgrading.

Installing the chart installs all three CRDs; do not apply the standalone CRD manifests first. They are for GitOps pipelines and schema inspection. If they were already applied with `kubectl`, `helm install` rejects them for missing Helm ownership metadata; Helm 3.17+ can adopt them with `--take-ownership`.

```bash
helm install aiperf-operator oci://ghcr.io/ai-dynamo/charts/aiperf-operator \
  --version X.Y.Z --namespace aiperf-system --create-namespace

# or, from a source checkout, with an image you built or pushed
helm install aiperf-operator deploy/helm/aiperf-operator \
  --namespace aiperf-system --create-namespace \
  --set image.repository=<registry>/aiperf \
  --set image.tag=<tag>
```

The chart's default image, `nvcr.io/nvidia/aiperf:<appVersion>`, is published only for
release versions. A source checkout carries a development `appVersion` (for example
`0.16.0-dev.0`) that has no published image, so pass an image you built or pushed with
`image.repository` and `image.tag`.

After install, submit a benchmark with `AIPerfJob` — see [`templates/NOTES.txt`](templates/NOTES.txt) or [`docs/kubernetes/getting-started.md`](../../../../docs/kubernetes/getting-started.md).

Benchmarks run in the release namespace. The chart creates no `Namespace` objects of its own; it provisions benchmark RBAC in the namespace you install into, plus any already-existing namespaces you list in `benchmarkRbacNamespaces`.

## Values

All values are documented inline in [`values.yaml`](values.yaml). Common overrides:

| Value | Purpose |
|---|---|
| `image.repository` / `image.tag` | Operator image (defaults to `nvcr.io/nvidia/aiperf:<appVersion>`). Override `image.tag` for dev builds — it automatically propagates to the CRD schema default for `spec.image`. |
| `defaults.image` | Override the benchmark-pod image independently of the operator image. Leave empty to derive from `image.repository`/`image.tag`. |
| `operator.watchNamespaces` | Namespaces to watch for `AIPerfJob` and `AIPerfSweep` CRs (`--namespace=<ns>` per entry). Empty list (default) passes `--all-namespaces`. |
| `eval.slots` | Explicit preprovisioned eval allocation RBAC profiles; each has dedicated control/workload namespaces, a controller account and named PVC/Lease/progress bindings. Empty by default. No namespace, task image, Secret or eval PVC is created. |
| `benchmarkRbacNamespaces` | Extra, already-existing namespaces to provision benchmark RBAC in, beyond the release namespace (e.g. multi-team setups). The chart does not create them. Also receives the operator's namespaced Secret `get`/`create`/`patch` Role (see [RBAC and Security](../../../../docs/kubernetes/rbac-security.md)). |
| `serverMetricsDiscoveryNamespaces` | Existing inference namespaces (e.g. a Dynamo deployment) where benchmark pods get read-only `pods` RBAC for cross-namespace server-metrics endpoint discovery. A plain string entry binds the benchmark namespaces' `default` ServiceAccount; use `{namespace, serviceAccounts: [...]}` to bind custom ServiceAccounts (`podTemplate.serviceAccountName`). Namespaces are not created by the chart. |
| `serviceAccount.create` / `.name` | Default `create: true` provisions the operator ServiceAccount and binds it to the chart's ClusterRole. With `create: false` the chart binds no RBAC, so `serviceAccount.name` becomes **required** — it must name a pre-provisioned account already bound to the operator's ClusterRole. The render fails otherwise, rather than silently using the namespace `default` account, which has no operator permissions. |
| `storage.enabled` | Default `true`: back the results volume with a `PersistentVolumeClaim` so benchmark results survive operator restarts. Set `false` to fall back to `emptyDir` (ephemeral, useful for clusters with no default `StorageClass`). |
| `kueue.createQueues` | Chart-manage `ResourceFlavor` / `ClusterQueue` / `LocalQueue`. Requires the `kueue.x-k8s.io/v1beta1` API; rendering fails if it is absent. For offline rendering pass `--api-versions kueue.x-k8s.io/v1beta1`. |
| `serviceMonitor.enabled` | Create a Prometheus Operator `ServiceMonitor`. Gated on `monitoring.coreos.com/v1`. |
| `ingress.enabled` | Expose the results-server HTTP API outside the cluster. |
| `networkPolicy.enabled` | Lock down the operator pod's ingress/egress. |
| `dashboard.enabled` | Add the live-dashboard sidecar (off by default) — the native `aiperf --kube-dashboard` role serving the embedded dashboard bundle. results-server reverse-proxies `/dashboard/*` to it on `dashboard.port` (8082). |
| `evalObservation.enabled` / `.sessionSecret` | Gate the results server's detached eval-observation surface (off by default). When enabled, a browser opens `https://<results-service>/eval/kube-<namespace>~<name>~<uid>/` and — with no session — receives a login page that exchanges a Kubernetes credential for an `__Host`-pinned `HttpOnly`+`Secure`+`SameSite=Strict` session cookie at `POST /api/v1/evals/session` (TokenReview + a run-scoped SubjectAccessReview; the credential is never stored, placed in the URL, or echoed). Every page, snapshot, and WebSocket request re-authorizes against live RBAC; the credential needs only `get` on the run's `aiperfevals` resource in its namespace. The dashboard's terminal axes (seal, sealed report, release) read the receipt plane, not the push stream. `sessionSecret` names a pre-provisioned Secret holding the `session-key` HMAC signing key (32+ bytes); empty means the chart creates `<fullname>-eval-observe-session` once and preserves it across upgrades. Enabling also grants the operator ClusterRole `authorization.k8s.io/subjectaccessreviews create`. |
| `admissionWebhook.enabled` | Opt-in `ValidatingAdmissionWebhook` for AIPerfJob/AIPerfSweep, served in-process by the operator container (off by default). Denies a malformed CR at `kubectl apply` time using the pure-validation native role (`--kube-validate-job`/`--kube-validate-sweep`); `failurePolicy` (default `Ignore`) resolves a webhook-side infrastructure failure — `Ignore` fails open, `Fail` denies — and the create-time handler stays the authoritative gate either way. TLS defaults to a chart-generated self-signed cert (reused across ordinary `helm upgrade`s, not rotated every render); set `admissionWebhook.certManager.enabled` + `.issuerRef` for cert-manager-issued TLS instead. |
| `tests.enabled` | Default `true`: render the `helm test` hook pods plus the dedicated test ServiceAccount, Role, RoleBinding, ClusterRole, and ClusterRoleBinding. Set `false` to render none of them — this is the only way to make the chart emit zero cluster-scoped RBAC, because the CRD check reads cluster-scoped resources. Deliberately independent of `rbac.create`; see [`helm test` and cluster-scoped RBAC](#helm-test-and-cluster-scoped-rbac). |
| `tests.image.repository` / `.tag` | Image used by `helm test` hook pods. Defaults to `alpine/k8s:1.33.11` (provides `kubectl` + `curl`). |

### Install-time validation

The values schema rejects unknown `operator.env` keys, empty/mistyped numeric
strings and malformed Kubernetes environment selectors. The render also checks
native numeric ranges, duplicate environment names and **distinct enabled
Pod-listener ports** (1–65535, including fixed health port 8080). The controller's
`operator.env.apiServicePort` belongs to separate Pods: its default 9090 may match
the operator's metrics port. `operator.metrics.port: 0` disables that listener.

`operator.extraEnv` and `resultsServer.extraEnv` entries need exactly one of
`value` (a string, including an intentional empty string) or `valueFrom` (one
complete selector). They cannot replace chart-managed environment names; use the
corresponding chart value instead. Numeric tunables retain native/Pydantic
spellings (surrounding whitespace, internal underscores and zero-only integer
fractions where supported); float tunables also accept scientific notation.
Overflowing numeric text is refused rather than silently coerced to zero.
The native unbounded `jobTimeoutSeconds` additionally permits explicit positive
`inf`/`infinity`. Boolean strings use the native true/false, yes/no, on/off, t/f,
y/n or 1/0 spellings (case-insensitive). Literal retry caps are validated against
the retry delay; values supplied through `valueFrom` remain runtime-validated.

With chart-owned RBAC, namespace lists must contain literal Kubernetes namespace
names, not patterns; empty `operator.watchNamespaces` retains cluster-wide mode.
Bring-your-own RBAC (`rbac.create: false`) retains native watch-pattern support.
Storage needs an absolute, non-root, non-conflicting mount path; an enabled PVC
needs a positive Kubernetes size quantity. Empty ephemeral size limits remain
unbounded. Enabled Kueue provisioning requires names and valid quotas. Enabled
ingress needs path rules, valid path types and an enabled Service backend
port; an omitted/empty host keeps Kubernetes catch-all routing. The dashboard
has no Service port.

For cert-manager TLS, **all three** `issuerRef.name`, `issuerRef.kind` and
`issuerRef.group` must be nonempty. For example:

```yaml
admissionWebhook:
  enabled: true
  certManager:
    enabled: true
    issuerRef:
      name: my-cluster-issuer
      kind: ClusterIssuer
      group: cert-manager.io
```

The referenced issuer and cert-manager installation are external prerequisites;
render/schema success cannot establish their readiness. Self-signed mode, admission
failure policy, certificate reuse and namespace literal-list semantics are unchanged.

### NetworkPolicy scope and explicit egress

`networkPolicy.enabled` selects **only the operator Pod**, not distributed
controller/worker Pods or eval task/control Pods. It is not workload isolation or
an authentication boundary. A CNI that enforces NetworkPolicy is required; render
tests do not establish enforcement. Other policies can add grants.

Release, benchmark, literal watch and eval control/workload/submission namespaces
receive health/results/metrics ingress and all-port egress grants, together with
`networkPolicy.allowedNamespaces`. These namespace-wide grants preserve dynamic
controller traffic but also admit other Pods in those namespaces. Patterns cannot
be expanded into policy selectors: with this policy enabled, watch lists must be
literal even when RBAC is supplied out of band.

DNS defaults to TCP/UDP 53 in `kube-system`. Set `dnsNamespaces` and/or `dnsCIDRs`
for custom or node-local DNS. `apiServerCIDRs: []` deliberately preserves the
existing **any-destination TCP 443/6443** rule, including non-API destinations.
Supply actual API-server CIDRs to narrow that rule and verify CNI/DNAT behavior
on the target cluster. Admission separately permits any source on its distinct
TLS port so managed apiservers can call it; port-collision validation prevents
that grant from widening access to the results API.

Operator endpoint probes to other namespaces or non-443 external ports need an
explicit rule, for example:

```yaml
networkPolicy:
  enabled: true
  endpointEgress:
    - namespaces: [inference]
      ports: [8000]
    - cidrs: [192.0.2.10/32] # illustrative address; replace for your deployment
      ports: [9000]
```

A rule requires destinations and TCP ports; no empty rule silently grants
unrestricted egress. DNS names are not IP/CIDR policy selectors. These rules
permit the operator's probes only: provision any policies needed by benchmark
worker/controller Pods separately. The optional dashboard has no Service port;
without an enforcing policy it must not be described as network-isolated merely
because its intended caller is the results-server proxy.

## Eval allocation RBAC foundation

`eval.slots` provisions explicit prebound accounts and permissions for the
controller-only deployment design. Installing a CRD or these bindings alone
does not submit an eval or provision its required descriptors and storage.
This does not change foreground `aiperf eval run`.

For each profile, administrators supply the existing slot descriptor ConfigMap
`name`, `controlNamespace`, `workloadNamespace`, `pvcName`,
`controllerServiceAccount`, `leaseName`, `progressName`
and nonempty `submissionNamespaces`. The namespaces, durable PVC, model/pull
Secrets and immutable descriptor are separate explicit prerequisites. Control
and workload namespaces must be distinct and exclusive to one slot. With
`rbac.create=false`, these bindings and accounts are not rendered either.
The chart independently passes slot descriptor names, control namespaces and
admitted submission namespaces through `AIPERF_OPERATOR_EVAL_SLOT_REGISTRY`.
The default empty registry authorizes no allocations: a CR naming a descriptor,
or a ServiceAccount being able to observe a CR, is not slot admission authority.

The trusted controller may create immutable receipt ConfigMaps, but may mutate
only the named progress object and Lease. It can create/exec task Pods and
release exact task custody. No replacement or cleanup-only role is provisioned.
The operator gains role-Pod finalizer permissions only in each declared control
namespace; its existing cluster-wide benchmark Pod rule stays read-only. Task
Pods never receive these trusted accounts or the protected run-root PVC.

## Release name guidance

The default fullname helper produces `<release>-<chart>`, and individual resources append a role suffix (`-results`, `-benchmark`, `-tests`, …). Installing with release name `aiperf` yields resource names like `aiperf-aiperf-operator-…`. Three ways to avoid the duplicated prefix:

1. Use `aiperf-operator` as the release name (the helper collapses when release contains the chart name):
   ```bash
   helm install aiperf-operator deploy/helm/aiperf-operator -n aiperf-system \
     --set image.repository=<registry>/aiperf --set image.tag=<tag>
   ```
2. Set `fullnameOverride` for full control:
   ```bash
   helm install aiperf deploy/helm/aiperf-operator -n aiperf-system \
     --set image.repository=<registry>/aiperf --set image.tag=<tag> \
     --set fullnameOverride=aiperf-operator
   ```
3. Set `nameOverride` to change just the chart-name portion (rarely what you want).

## Uninstall + reinstall behavior

These resources are annotated `helm.sh/resource-policy: keep` and intentionally survive `helm uninstall`:

- `CustomResourceDefinition aiperfjobs.aiperf.nvidia.com`
- `CustomResourceDefinition aiperfsweeps.aiperf.nvidia.com`
- `CustomResourceDefinition aiperfevals.aiperf.nvidia.com`
- The results PVC **only when** `storage.retainOnDelete: true` was applied before removal

**The default results PVC is not retained on uninstall.** Its deletion can delete
all stored results when the PV reclaim policy is `Delete`. Disabling storage or
changing the release/fullname can also remove or replace the claim. Before any
such action, take and verify an independent backup, record the PVC/PV identity
and reclaim policy, and opt into retention through a successful upgrade:

```bash
helm upgrade aiperf-operator deploy/helm/aiperf-operator \
  -n aiperf-system --reuse-values --set storage.retainOnDelete=true
```

Inspect the live PVC for `helm.sh/resource-policy: keep` before uninstalling;
`--keep-history` alone does not preserve a PVC. A retained claim is orphaned from
Helm lifecycle management, not backed up, immutable or immune to manual deletion.
Reinstallation must use the intended claim identity and ownership metadata;
never delete an existing claim just to resolve a Helm ownership error.

The CRDs are retained so a `helm uninstall` while a benchmark is still running does not drop the live CRs. Helm leaves its release-metadata annotations (`meta.helm.sh/release-name`, `meta.helm.sh/release-namespace`) on them — which has a concrete side effect:

**Re-installing under a different release name will fail** with `invalid ownership metadata` on the preserved CRDs. If you need to switch release names, clean up manually first:

```bash
kubectl delete crd aiperfjobs.aiperf.nvidia.com      # only if no live AIPerfJob CRs
kubectl delete crd aiperfsweeps.aiperf.nvidia.com    # only if no live AIPerfSweep CRs
kubectl delete crd aiperfevals.aiperf.nvidia.com     # only if no live AIPerfEval CRs
# then install under the new release name
```

Re-installing under the **same** release name works without any cleanup.

### Upgrade and rollback custody

The required singleton Deployment uses `Recreate`: an upgrade intentionally has
an operator/API outage while the old Pod stops and the replacement starts. There
is no leader election or chart PodDisruptionBudget to make that interval highly
available. Keep active benchmark/eval custody and recovery plans outside this
Pod; a successful render is not continuity proof.

Before changing storage, inspect PVC events and StorageClass capabilities.
`ReadOnlyMany` is rejected: downloads and the SQLite index/WAL require writes.
Changing class/access mode is not an in-place claim migration; prepare a separate
claim, verify copied results and recovery, and coordinate explicit ownership and
cutover. Increasing size requires a provisioner/class that supports expansion;
shrinking through Helm rollback is not supported. A Pending PVC means the Pod
cannot mount results: inspect class, quota, topology and access-mode availability
rather than deleting a claim that might already contain data.

CRD retention on uninstall does not preserve removed fields during an upgrade or
rollback: the apiserver may prune fields absent from the newly applied structural
schema. Before rolling back, export/securely back up CRs and results, compare
schema versions and native readers, and prove restoration against the intended
older chart/image. Do not roll back a live eval or benchmark merely because Helm
accepts the release. Never remove CRDs to repair a rollout while live CRs remain.

Missing TLS/session Secrets can prevent the corresponding feature from starting;
verify Secret names, required data keys, namespace and readiness before enabling.
A rendered reference cannot prove a Secret exists. Do not repair an outage by
disabling certificate verification or silently falling back to keyless sessions.
Lookup-based generated key/certificate reuse needs a live Helm API connection:
render-only GitOps controllers may repeatedly generate new trust/session material.
For Argo CD or another render-only path, set **`renderOnly: true`**. When the
features are enabled, this rejects chart-generated TLS/session material and
requires `admissionWebhook.certManager.enabled: true` and an externally managed
`evalObservation.sessionSecret`. Helm cannot detect a render-only controller;
leaving this flag false does not establish safe GitOps key ownership. The
external session Secret needs a `session-key` of 32–4096 bytes. Native Helm
lookup reuse rejects an existing out-of-range key rather than preserving a
permanent session outage. The Deployment TLS checksum covers only public
certificate/CA bytes, never the private key.

Source-only tests exercise identical certificate/session bytes across repeated
renders against a loopback fake Secret API, and stable render-only external
references. They are not real cluster upgrade or Argo CD proof. Missing-secret
feature degradation and expired-certificate recovery still require native
runtime handling and live lifecycle evidence; an optional volume alone would
not prove safe startup. Do not claim stable rotations or session continuity
from render success. Cluster-specific rollout, recovery and GitOps behavior
remain unconfirmed by these controls.

## Running `helm test`

```bash
helm test aiperf-operator -n aiperf-system --logs
```

Two hook pods run:
- `…-test-crd` — verifies both CRDs are registered and serving `v1alpha1`.
- `…-test-health` — resolves the operator pod IP, hits the operator's `/healthz` on 8080, then the results-server's `/api/v1/jobs` on `resultsServer.port`.

Both use a dedicated test `ServiceAccount` (`…-tests`) with minimal RBAC: `get` on the two AIPerf CRDs (name-restricted) and `get`/`list` on pods in the release namespace. The test SA and RBAC are ordinary chart-managed resources, not test-phase hooks, so `helm test --logs` only iterates the actual Pod hooks; they are removed by `helm uninstall`.

Hook pods carry only `helm.sh/hook-delete-policy: before-hook-creation`, so they persist after the run and are deleted at the start of the next `helm test`. Use `helm test … --logs` to stream output, or `kubectl logs` the `Completed` / `Failed` pods any time before the next test run.

### `helm test` and cluster-scoped RBAC

`rbac.create=false` suppresses the operator's own `ClusterRole` and `ClusterRoleBinding`, but not the test hooks' — the `…-tests` `ClusterRole`/`ClusterRoleBinding` still render, because pre-provisioning operator RBAC out-of-band says nothing about the chart's smoke-test scaffolding. Use `tests.enabled=false` to drop them:

```bash
helm template aiperf-operator deploy/helm/aiperf-operator -n aiperf-system \
  --set rbac.create=false \
  --set serviceAccount.create=false \
  --set serviceAccount.name=aiperf-operator-sa \
  --set tests.enabled=false \
  | grep -c '^kind: Cluster'   # -> 0
```

`tests.enabled` gates the hook Pods and their RBAC together, so you never get Pods referencing a ServiceAccount that was not created. Keeping `helm test` and reaching zero cluster-scoped RBAC are mutually exclusive: `…-test-crd` runs `kubectl get crd`, and CustomResourceDefinitions are cluster-scoped. With the hooks off, verify the install out-of-band with `kubectl get crd aiperfjobs.aiperf.nvidia.com aiperfsweeps.aiperf.nvidia.com` and `aiperf kube preflight`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `helm test` times out / fails on fresh install | `tests.image` not pullable (airgapped / proxied cluster) | Preload with `kind load docker-image alpine/k8s:1.33.11 --name <cluster>` or `docker save` → node import; or override `tests.image.repository` / `tests.image.tag` to a reachable image with `kubectl` + `curl`. |
| `invalid ownership metadata` on reinstall | Previous uninstall kept the CRDs with the old release's metadata | See [Uninstall + reinstall behavior](#uninstall--reinstall-behavior). |
| Operator pod stuck `ImagePullBackOff` | `image.repository` / `image.tag` not reachable from the cluster | Check `imagePullSecrets`; preload with `kind load docker-image` on kind clusters. |
| Benchmark-pod image (CRD `spec.image` default) and operator image differ | `defaults.image` set explicitly to a different image | Either unset `defaults.image` (empty → computed from `image.*`) or set both to match. |
| `helm test --logs` returns `unable to get pod logs` | Previous chart versions annotated test RBAC as `helm.sh/hook: test`, causing Helm to try fetching logs for non-Pod resources | Fixed in current chart — test RBAC is a regular resource. No action on a fresh install. |
| `helm test` prints `TEST SUITE: None` and exits 0 | Release was installed or upgraded with `tests.enabled=false`, so no `helm.sh/hook: test` Pod is in the deployed revision | Expected. `helm upgrade --set tests.enabled=true` if you want the hooks, or run the equivalent checks out-of-band (see [`helm test` and cluster-scoped RBAC](#helm-test-and-cluster-scoped-rbac)). |
