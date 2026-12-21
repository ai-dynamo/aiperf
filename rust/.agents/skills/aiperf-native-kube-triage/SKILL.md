---
name: aiperf-native-kube-triage
description: Diagnose native AIPerf Kubernetes jobs and sweeps from actual CR, pod, event, process and result evidence before authorized remediation.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Diagnose a native Kubernetes run

Read-only diagnosis first. Use [debugging.md](references/debugging.md) for symptom
branches, [kube run](../aiperf-native-kube-run/SKILL.md) for addressing/results and
[kube setup](../aiperf-native-kube-setup/SKILL.md) for installation/RBAC/storage.
A stuck run is not permission to redeploy, cancel or delete it. Resource
increases may be proposed with evidence and applied within granted resource
and mutation authority; record the change and any comparability impact.

## Bind the snapshot

Establish context, namespace, CR kind/name/UID/generation, image and native CLI
identity. Never trust the per-user last-target record across contexts. For native
`kube debug`, use explicit job/namespace and `--output json` when useful, with
`--variation`/`--trial` for a sweep child. Resolve child identity from observed
parent state.
Every kubectl call explicitly targets context; namespaced writes require explicit
authorized scope. Retain a bounded redacted snapshot and full owned evidence.

## Classify before probing

| Observation | Inspect next |
| --- | --- |
| Pending | PodScheduled reason, selectors/taints, quota and actual requested resources |
| Queued | Suspended JobSet, resolved queue label, LocalQueue and Workload admission/quota conditions |
| Initializing | Image/config/secret/volume errors, native controller/worker-group readiness and prior exits |
| Restarts/crash | Current and previous container logs, exact exit/signal and events |
| OOM/eviction | Actual admitted limits/cgroups, node pressure, usage and admission mutations |
| Running without progress | Controller/worker state, endpoint from cluster network, scheduling/CPU contention and latest counters |
| High error rate | Units/denominator, worker and inference-server errors, model/URL/auth and load |
| Failed | CR error/conditions plus decisive controller/worker logs and failed artifact surface |
| Completed but results missing | Harvest/readiness/API/retention and partial download errors |
| Cancelled | Actual initiator/request and surviving resources/results; do not assume no cleanup owed |

Controller pod containers are `controller` and `results-sidecar`; worker pod uses
`worker-group`. Python AIPerf's manager services, ZMQ PUB/SUB and credit-return
probes do not exist in the native topology; do not search for them. Absence of restarts does not prove
a live data path, and heartbeat expiry is a symptom rather than a diagnosis.

## Report or repair within authority

Separate observed facts, supported diagnosis and hypotheses. Inspect actual
resourceMode/requests/limits instead of declaring OOM impossible from source
defaults. Resource vars are consumed by the renderer, not necessarily the workload
env; Python AIPerf's records-manager variables do not configure the native roles.

Many workload/deployment fields are immutable; read current CRD CEL before an
update. Recreate under explicit authority only after preserving evidence and
planning resource/result custody. Do not silently change a frozen benchmark,
weaken validation or retry an ambiguous submission. Evidence-backed timeout
increases are permitted within authority; record the changed timing and any
comparability impact rather than claiming an unchanged benchmark.

Return root cause with source/observed evidence, actual command exits, safe next
step and unverified conditions. No automatic delete/resubmit, cluster-wide cleanup
or convenient first-retry folklore. Preserve pending watches, logs and artifacts
until the responsible owner receives custody.
