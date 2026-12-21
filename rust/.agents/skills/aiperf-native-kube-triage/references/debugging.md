<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kubernetes diagnostic evidence

## Source owners and snapshot

Native debug/preflight and leaf options live in `crates/aiperf/src/kube.rs`,
`canonical_options/kube_leaves.rs`, with cluster client and preflight checks in
`crates/kube/src/client.rs`. The native operator's own diagnosis policies
(`crates/kube/src/operator/handlers/reconcile/results_flags.rs`, `crates/kube`) are separate;
AIPERF_K8S_DIAGNOSIS_* thresholds do not tune native debug automatically.
Current CRDs and generated schemas own accepted status/spec structure; do not
present a copied status field list as a closed current schema.

Read CR phase, observed generation, conditions, startupIssue/error, native role
readiness, progress/live metrics and result/run references. Preserve job/sweep and
child identity. Collect actual pod names/UIDs, admitted spec, container statuses,
current/last terminations, events and relevant nodes. Read only required Secret
metadata/references, never dump secret values. Controller pod containers are
controller/results-sidecar; worker pods use worker-group. Python AIPerf's
manager/event-bus sidecar mesh does not exist in the native runtime.

Use explicit context/namespace/job selectors. Native logs, debug, results, attach
and cancel accept `--variation`/`--trial` for a sweep child; read each leaf's
`--help`. Debug has JSON output. `cancel --kind` takes job or sweep; `delete --kind`
also accepts direct. Missing/ambiguous target errors are not successful no-ops.
Record actual stderr and exit.

## Scheduling and initialization

- **Pending:** read PodScheduled=False reason/message. Compare actual admitted
  resources to free capacity, namespace quotas, placement/affinity, architectures,
  taints/tolerations and storage topology. Allocatable alone ignores current use.
- **Queued:** inspect queue label, suspension, LocalQueue/ClusterQueue/ResourceFlavor
  and Workload QuotaReserved/Admitted conditions. A namespace default annotation is
  not identical to the operator's resolved queue/suspension path. Priority needs
  the actual configured admission/preemption policy, not just a numeric label.
- **Initializing:** separate image pull, config/secret/volume references, readiness
  and native runtime registration/network failures. Read per-container events and
  previous exit logs before assigning the symptom to application logic.
- **Crash:** preserve exact exit/signal and causal error. 137 is SIGKILL, not proof
  of OOM; 2 is not universally a Python syntax error. Check the executable actually
  running, termination reason and node/container evidence.

The native runtime has no ZMQ mesh, so early restarts are not expected
initialization behavior; do not blindly retry a failed launch. Check whether the original resources/job remain
and whether retry would duplicate an experiment or discard evidence.

## Resources, timing and stalls

Inspect resourceMode, admitted requests/limits, LimitRange/quota, cgroups and node
pressure before diagnosing OOM/throttling. Source burstable defaults are not proof
that the final pod has no effective limits. Requests influence placement/fair share;
they are not hard ceilings. Do not increase a limit merely because an OOM label
appeared, or claim increasing a request necessarily fixes a deadlock.

The resource slots are SYSTEM_CONTROLLER, SWEEP_CONTROLLER, RESULTS_SIDECAR
and WORKER_POD. Read current defaults in
`crates/kube/src/operator/objects/environment.rs` and the actual renderer. Changing workload podTemplate.env does not configure
renderer-side resources; an approved operator env patch is deployment drift and
can be overwritten by Helm. Python AIPerf's records/timing/dataset-manager CPU
recipes do not apply, and native validation rejects `runtime.workersPerPod`.

For a flat progress counter, compare native controller/worker readiness, recent
process/log activity, selected workload phases, endpoint and transport errors,
actual CPU/network use and server behavior. Verify endpoint resolution/reachability
from the benchmark's network path, not a laptop. Launching a diagnostic pod or exec
probe is an additional authorized action; do not expose credentials in its argv.
A reachable /models endpoint is not proof the exact inference request succeeds.

Preserve heartbeat interval/expiry and clock semantics. Wider expiry or timeout
can hide starvation/network defects; changes to a frozen benchmark require a
product decision. Record partial reads and uncertain process state rather than
calling silence healthy.

## Metrics and failure diagnosis

Inspect metric unit/denominator and source projection before applying thresholds.
request_error_rate uses percent; a fraction-based operator threshold needs explicit
conversion. A filtered/absent error counter does not mean zero failures. Distinguish
valid, completed, failed, cancelled and skipped request/trial counts in raw output.
Correlate endpoint/server status, model selection, auth, load and transport failures;
there is no universal error-percentage-to-root-cause table.

Native preflight JSON reports an overall `ok` and per-check
`{name, severity, ok, ...}` entries; its shape differs from Python AIPerf's
preflight output. It requires Kubernetes 1.24 or later and warns below 1.29
(server-metrics failure isolation needs native sidecars). Operator admission
preflight is a different mechanism. Offline `validate` takes files positionally or
with `--files`; inspect its native output instead of assuming Python AIPerf's
warning/result schema. Neither check
proves actual inference, worker scheduling or result acceptance.

## Results, mutation and cleanup

Operator harvest is terminal/readiness-gated and may immediately clean successful
workload resources. Preserve live logs before cleanup. Direct-mode results depend
on surviving controller pods. Native `--from-pods` downloads from the results sidecar on the
pod's declared `results` port (default 9091); shutdown uses
controller API 9090;
summary-only has no kubectl-cp fallback. --run conflicts with --from-pods, and
shutdown-after-download applies only to that pod path. A partial download fails;
keep successful partial files as evidence without calling the collection complete.

Cancellation can remove pods without harvesting. Do not promise a safe pause or
retained results. Inspect actual CRD immutable fields before remediation: image,
benchmark, placement/resource/scheduling and most authoring fields cannot be
patched in place; timeout/cancel have separate rules. Recreate only within granted
authority after evidence/result preservation and explicit old/new resource custody.
Do not delete a shared namespace/PVC, modify another run, raise privileges or
weaken safety merely to make diagnosis easier.

Conclude with snapshot identity, observed cause evidence, hypotheses/probes,
completed and unavailable checks, and the smallest authorized correction. Verify
actual landed changes before reporting recovery, not just a successful patch call.
