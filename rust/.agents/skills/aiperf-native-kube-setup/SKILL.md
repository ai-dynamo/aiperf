---
name: aiperf-native-kube-setup
description: Prepare an authorized Kubernetes cluster and AIPerf operator with verified chart/image identity, storage, namespace RBAC and placement.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prepare Kubernetes for native AIPerf

Installation/upgrades, namespace creation, CRD/RBAC changes and registry credentials
are consequential external effects. Establish authority and exact context/scope
before writes. Read [configuration.md](references/configuration.md) and the current
chart values/schema/templates before reusing an install. This skill covers the
native operator chart under `rust/deploy/helm/`; the root `aiperf-kube-setup`
skill covers the Python AIPerf chart.
Use [kube run](../aiperf-native-kube-run/SKILL.md) after preparation; this skill does not
prove a benchmark ran.

## Inventory before mutation

Record context, permitted operator/benchmark namespaces, node architectures,
labels/taints, actual allocatable/used resources and quotas, storage classes,
registry access, installed JobSet/Kueue/CRDs and required privileges. Every kubectl
call uses explicit context; namespaced writes use an explicit authorized user
namespace. Never apply an unread manifest from another cluster or write protected
system namespaces as a workaround.

`Chart.yaml` and native preflight both require Kubernetes 1.24 or later; preflight
warns below 1.29 because server-metrics failure isolation needs native sidecars.
Record the actual cluster/CLI result. Choose JobSet/Kueue versions deliberately,
record them, and inspect upstream manifests before an authorized install.
JobSet is not installed by the AIPerf chart; Kueue/device plugin are conditional
on the actual workload and admission contract, not mandatory blanket installs.

## Render and install

Use this repository's `deploy/helm/aiperf-operator/`, or a verified published OCI
chart/release artifact from its actual publishing workflow. There is no requirement
to clone another repository. Bind chart version/digest and image digest/architecture
to the intended release; a mutable tag and warm node cache do not establish freshness.

Prepare a minimal reviewed values overlay for namespace watch, image/pull policy,
placement/tolerations, storage and benchmark RBAC. Namespace/Secret objects must
exist where consumed. Do not put tokens in shell argv, values, logs or retained
rendered artifacts: use approved secret mechanisms. Image pull secrets for the
operator do not automatically cover benchmark pods.

Inspect helm template/schema output and scope before an authorized install/upgrade.
A namespace watch filter does not narrow cluster RBAC; disabling chart RBAC also
removes benchmark/discovery permissions. CRD upgrades are separately inspected,
server-side-applied effects, not assumed from helm upgrade. Current CRDs derive
from the committed Config-v2 schema via `tools/generate_crds.py`; use the
`make generate-crds`/`make check-crds` targets.

## Prove preparation and retain custody

Check actual rollout containers/image IDs, events, PVC binding, service endpoints
and logs. Inspect helm-test selection/counts: disabled tests with exit 0 are not
smoke proof. Native `kube preflight --namespace <ns> --output json` reports an
overall result and per-check results; it can also check a planned config, image,
secrets, endpoint and worker count (see its `--help`). Operator-side admission
checks are a separate mechanism and vocabulary.

Within workload authority finish with a small deterministic benchmark and inspect
results; otherwise report installation/readiness only. An endpoint Service object,
healthy deployment or preflight pass is not inference reachability or performance
proof. Keep exact resources and cleanup/rollback ownership; never uninstall shared
controllers, RBAC or storage automatically after a failed smoke.
