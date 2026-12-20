<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Detached Kubernetes evals: single controller

`aiperf kube eval` submits an `AIPerfEval` to the operator. The native agent,
model requests, grading and report generation run inside its controller Pod;
task and verifier commands run in Kubernetes task Pods. Closing the submitting
terminal does not stop the controller. This uses the same trial and eval run
engine as [foreground evals](foreground-eval-runtimes.md).

A detached eval uses one controller, native agents or registered installed
providers, immutable locked Harbor inputs, durable receipts, public results and
live cancellation. Installed providers receive the endpoint's real model
credential through the task's protected secret environment, exactly as Harbor
hands an installed agent its key; no controller-owned model gateway relays
this traffic.
A failed or unreachable controller
can retain unresolved cleanup and its slot; it is not automatically replaced.
Do not force-delete custody objects to manufacture a released state.

## Administrator prerequisites

Before submission, an administrator must install the operator and `AIPerfEval`
CRD, configure its allowed slot registry, and provision an immutable slot
ConfigMap, dedicated control/workload namespaces, Bound PVC, service accounts,
RBAC, results service, model Secret references and digest-pinned matching native
controller/helper images. Submission does not provision these resources.

The slot descriptor binds exact namespace/PVC identities, resources, helper,
credentials and results origin. Use real admitted identities and digests; the
`aiperfeval-controller-only.json` Kubernetes contract document is a
**synthetic schema fixture**, not a deployable configuration. Private task/helper pulls can select
`sandbox.kubernetes.image_pull_secrets`; every selected name must appear in the
slot's immutable `taskImagePullSecrets` allowlist in its workload namespace.
Provision those registry Secrets there independently. The operator's own pull
Secret does not grant task image access. Omitted/empty selection preserves the
task ServiceAccount's defaults; explicit references must survive admission unchanged.

Prepare executable Harbor locks and registry-backed task image metadata as in
the foreground guide. Use `schema: aiperf.eval/2` and explicit Kubernetes task
placement. Existing task admission applies; unsupported selected tasks are not
silently omitted. The model endpoint must be reachable from the **controller
Pod**, not merely the submitting machine. Original model credentials stay in
the controller's explicitly admitted Secret projection.

## Publish inputs, then submit

Input publication is a separate, explicit operation. It uploads the complete
locked source, configuration and prepared-image metadata to the repository you
choose; publish only contents you are authorized to redistribute.

```bash
aiperf kube eval inputs publish \
  --config eval.yaml --lock harbor-lock.json \
  --prepared-images prepared-images.json \
  --repository registry.example/team/eval-inputs \
  --dry-run
```

`registry.example` is a placeholder. After inspecting scope, use your actual
repository and omit `--dry-run` to publish. Supply explicit
`--registry-credentials` and `--registry-ca` when required; publication does not
silently discover registry credentials. Copy the resulting immutable input
identity into your administrator-approved `AIPerfEval` document.

```bash
aiperf kube eval submit --kube-context CONTEXT -n SUBMISSION_NAMESPACE \
  -f aiperfeval.yaml --dry-run
aiperf kube eval submit --kube-context CONTEXT -n SUBMISSION_NAMESPACE \
  -f aiperfeval.yaml
```

The uppercase coordinates and document paths are placeholders. Use an exact
named kubeconfig context and an explicit namespace; there is no current-context
or Docker fallback. Retain the returned CR UID for incarnation-bound observation.

## Observe, download and cancel

```bash
aiperf kube eval status --kube-context CONTEXT -n SUBMISSION_NAMESPACE NAME --uid UID
aiperf kube eval observe --kube-context CONTEXT -n SUBMISSION_NAMESPACE NAME --uid UID --timeout 300
aiperf kube eval results --kube-context CONTEXT -n SUBMISSION_NAMESPACE NAME --uid UID -o NEW_DIRECTORY
aiperf kube eval cancel --kube-context CONTEXT -n SUBMISSION_NAMESPACE NAME --uid UID
```

`observe` returns after a receipt-backed terminal observation or when admission
is blocked or a current-generation admission/cleanup condition requires
intervention. Its successful exit means observation succeeded, not that the eval
passed or resources were released. Stale or false conditions do not stop it.
Observation timeout does not cancel execution. Cancellation is sticky and is
not proof that tasks stopped or resources were released. `ResultsSealed` and
`ResourcesReleased` are independent receipt-backed facts, not conclusions from
Pod phase or absence. Result downloads verify the immutable receipt's exact
manifest and members, not a mutable latest-generation pointer, and require a
new output directory.

If the results origin is not reachable directly, `results` can use the selected
Kubernetes API's Service proxy with `--results-service SERVICE`,
`--results-service-namespace NAMESPACE` and optional `--results-service-port`
(default `8081`). Receipt validation remains mandatory on that route.

A controller that stops without terminal receipts leaves an honest incomplete
state. The operator does not turn that state into success or infer release from
Pod absence. Foreground `aiperf eval resume` is a separate operation and does not
apply to detached evals.

## Administrator recovery from unresolved custody

A task image-pull failure can retain custody even when the task appears never
started. `ContainerStatusUnknown`, `PodInitializing`, a deletion timestamp or Pod
absence is not qualified container-termination evidence. The controller may seal
an infrastructure-failed report while the independent release remains unresolved.

Recover service capacity by quarantining the affected slot, not by
claiming its resources released:

1. Retain the exact CR/claim/Lease/Pod/PVC UIDs, immutable input and image identities,
   events, terminal container observations, available receipts and verified reports.
   Preserve the PVC and unresolved custody finalizers. Do not reset the claim epoch,
   clear its owner, remove finalizers or force-delete objects to bypass custody.
2. An authorized cluster administrator investigates kubelet/container-runtime and
   node state. Any out-of-band cleanup needs independent execution-termination and
   resource evidence; there is no command that converts administrator assertions
   into an accepted release receipt. Record any intervention separately.
3. To run another eval, explicitly provision a new admitted slot with distinct
   control/workload namespaces and PVC, then submit a new CR. Do not reuse the
   quarantined slot, copy its claimed ownership or pretend the new run repairs it.
   Provision registry references and RBAC only within the new authorized scope.
4. Keep the old run visibly incomplete until qualified release is available. Track
   its storage/resource costs and administrator custody; namespace deletion may
   remain blocked. Automated reclamation and cross-writer recovery are not supported.
