<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native Kubernetes lifecycle

## Source and option ownership

The canonical leaves are declared in `crates/aiperf/src/canonical_options/kube_leaves.rs`;
profile/generate options are in `canonical_options/kube.rs`, handlers in `kube.rs`,
client behavior in `crates/kube/src/client.rs`, local target memory in `kube/state.rs`, and
native workload roles in `kube/roles.rs`. Read the matching-version `--help` or
source for the complete flag set; the Python AIPerf CLI has different flags.

| Operation | Addressing and important boundary |
| --- | --- |
| `init` | `--template`, `--job-name`, `--model`, `--url`; `--list`/`--search`/`--category` browse templates; prints a scaffold |
| `validate` | Positional files or `--files`, `--strict`, `--output`; offline contract check, not cluster execution |
| `preflight` | `--namespace`, `--output`, plus optional planned config, image, pull/referenced secrets, endpoint URL, workers, placement and `--mode operator|direct` |
| `profile` / `generate` | Config-v2 plus declared deployment flags and invocation-local client selection; `--manifest-dry-run` previews; `profile --detach` returns after submission |
| `attach` | Job (positional or `--job-id`), `--namespace`, `--ignore-not-found`, sweep child `--variation`/`--trial`; `--port` accepts only 0 |
| `list` | Job selector, namespace or `--all-namespaces`, phase filters, `--watch`/`--interval`, `--output` |
| `logs` | Job selector, pod/container, follow/tail/previous/timestamps/prefix, output, `--variation`/`--trial` |
| `results` | Job selector, namespace, operator namespace, `--run`, `--output`, `--summary-only`, `--all`, `--from-pods`, `--shutdown`, `--variation`/`--trial` |
| `results list-runs` | Job selector, namespace, operator namespace, output; `--preview` shows what retention would reap (read-only) |
| `debug` | `--job-id`, namespace or `--all-namespaces`, `--verbose`, `--output`, `--variation`/`--trial` |
| `show` / `dashboard` | Inspection and dashboard leaves; read their own `--help` |
| `cancel` | Job selector (`--job-id`, alias `--name`), namespace, `--kind job|sweep`, `--variation`/`--trial` |
| `delete` | Job selector, namespace, `--kind job|sweep|direct`, `--force`/`--no-force` |
| `cleanup` | Bulk scope with `--all`/`--force` and dry-run previews: enumerate owned targets first |
| `shutdown` | Job selector, namespace, `--ignore-not-found`; `--local-port` accepts only 0 |
| `sweep` | Separate submission surface; see the [kube sweep](../../aiperf-native-kube-sweep/SKILL.md) skill |

Resolve an explicit child name from parent status when a leaf has no variation
selector. `--trial` requires `--variation`. Never assume optional positional IDs
work everywhere. A nonzero command can mean target/admission/download failure;
inspect stderr and the result. Not-found and ambiguous cancel/delete targets are
not exit-0 success. `--ignore-not-found` applies only where declared.

## Operator and direct modes

Operator mode submits an AIPerfJob CR; the native operator owns its native
controller/worker JobSet, config/RBAC and terminal result harvest. Operator install
is separate. CR presence/discovery and explicit `--operator`/`--no-operator`
determine routing; read current handler behavior before relying on
namespace-scoped discovery.

Direct mode submits raw Role/RoleBinding/ConfigMap/JobSet resources without a CR,
operator PVC, reconciliation or sweep support. The existing namespace must resolve;
it is never auto-created. Read the direct renderer for which deployment overrides
it accepts; it rejects the others instead of ignoring them. The default name is
`aiperf-benchmark`; set a unique owned name. Existing same-named resources are not
implicitly adopted. Capture actual rendered/created names rather than guessing.

Controller pods contain `controller` and `results-sidecar`; worker pods contain
one native `worker-group` process. Python AIPerf's manager/event-bus services and
its `runtime.workersPerPod` key do not apply: native validation rejects that key.
Explicit runtime worker groups determine replicas when present; otherwise the
topology floors workers at maximum phase concurrency before connection-budget
division. Inspect the materialized config and worker topology in `kube/roles.rs`
rather than converting Python AIPerf "workers per pod" recipes.

`--manifest-dry-run`/`generate` previews establish only the rendering and validation
actually performed. They cannot establish cluster mode discovery, admission,
scheduling, image availability or execution. Never pipe preview output straight
into apply without inspecting its scope, credentials and target.

## Results and resource lifetime

Operator results use the persisted results API and readiness gate. `--from-pods`
lists/downloads through the pod's results sidecar on its declared `results` port
(default 9091) and requires it to remain available; `--shutdown` after download
separately calls the controller API on 9090. There is no kubectl-cp fallback,
even for summary-only. `--run` conflicts with `--from-pods`; `--shutdown` applies
only to pod retrieval. Default local paths are `artifacts/<job>` or
`artifacts/<namespace>__<job>__<run>` for a selected earlier run. Use explicit
owned output paths for concurrent consumers.

A successful CR phase is not proof every requested artifact downloaded: retain
nonzero partial-download outcomes and inspect manifests/files. A live endpoint or
status counter is not a completed benchmark. Streaming logs may disappear with
successful harvest/cleanup; collect them while available. Direct pod retention
and the operator fallback TTL are different settings, not guaranteed collection
windows.

Cancel preserves the CR but can remove running resources without harvesting;
download available evidence first. CR-oriented cancel does not manage a CR-less
direct JobSet. For direct cleanup enumerate actual owned resources and use
explicitly context/namespace-scoped deletion under cleanup authority. Never
remove a shared namespace, RBAC or PVC because a run ended.

`~/.aiperf/last_kube_benchmark.json` is per-user, not per-context. Explicit selectors
avoid cross-run targeting; native delete reconciles this record, raw kubectl
deletion does not. A stale record is not evidence the resource exists or belongs
to the current run. Reconcile external state after ambiguous effects before retry.
