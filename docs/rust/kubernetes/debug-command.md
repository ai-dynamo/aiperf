---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Debug Command
---

# Debug Command

`aiperf kube debug` is a native CLI inspection command. It lists matching
AIPerf Kubernetes resources and their reported phase, and collects bounded pod,
log, and node evidence for them.

## Usage

```bash
aiperf kube debug
aiperf kube debug --namespace aiperf-bench
aiperf kube debug --job-id aiperf-bench-7f2a --namespace aiperf-bench
aiperf kube debug --namespace aiperf-bench --output json
```

```text
aiperf kube debug [-n NAMESPACE | -A] [--job-id NAME] [--variation N] [--trial N] [-v] [-o json]
```

| Flag | Description |
|---|---|
| `-n`, `--namespace NAMESPACE` | Restrict the resource listing to one namespace. |
| `-A`, `--all-namespaces` | Inspect every namespace. |
| `-j`, `--job-id NAME` | Restrict the listing to one resource name. |
| `--variation N` | When `--job-id` names an `AIPerfSweep`, diagnose child variation `N` (0..199). Long form only: `-v` is `--verbose`. |
| `-t`, `--trial N` | Trial index within the variation (0..9); requires `--variation`. |
| `-v`, `--verbose` | Include status and conditions. |
| `-o`, `--output json` | Emit machine-readable JSON instead of the default text summary. |
| `--kubeconfig`, `--kube-context` | Kubeconfig file and context for this invocation. |

The command prints each matching resource's kind, name, and status phase. It
inspects at most the first 32 pods (one list page; further pods are omitted
without a marker). For those pods, it collects tail-100 logs for up to eight
regular containers per pod, skips init containers, and truncates each reported
log to 64 KiB after the tail-100 fetch. It also classifies pod failures and
node pressure, including indeterminate readiness and pressure states. Text
output includes `classified_failures` and `indeterminate` totals, keeping
all-indeterminate output visibly distinct from all-healthy output.
`--output json` emits the collected resources and evidence for machine consumption.

## Follow-up inspection

For workload diagnosis, inspect the current topology directly:

```bash
kubectl get pods -n <namespace> \
  -l aiperf.nvidia.com/job-id=<job-id>
aiperf kube logs --job-id <job-id> --namespace <namespace> --container controller
aiperf kube logs --job-id <job-id> --namespace <namespace> --container worker-group
kubectl get events -n <namespace> --sort-by=.lastTimestamp
```

The controller pod contains the native `controller` and native
`results-sidecar`. Each worker pod contains one native `worker-group`.

## Source anchors

The `aiperf` crate's kube module parses the command, and the kube crate's
client module owns the typed API transport it reads cluster state through.
