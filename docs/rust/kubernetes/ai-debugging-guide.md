---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: AI Agent Debugging Guide
---

# AI Agent Debugging Guide for AIPerf on Kubernetes

Use current resource and pod evidence. A native benchmark runs only the
containers listed under [Verify the topology first](#verify-the-topology-first);
there are no separate manager, event-bus, or record-processor services.

## Triage

```bash
aiperf kube debug --job-id <job-id> --namespace <namespace>
kubectl get pods -n <namespace> \
  -l aiperf.nvidia.com/job-id=<job-id> -o wide
kubectl get events -n <namespace> --sort-by=.lastTimestamp
```

`aiperf kube debug` lists matching AIPerf resources and phases. Use `kubectl`
for pod conditions and event details. Follow a running controller with:

```bash
aiperf kube attach --job-id <job-id> --namespace <namespace>
```

## Verify the topology first

```bash
kubectl get pods -n <namespace> \
  -l aiperf.nvidia.com/job-id=<job-id> \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[*].name}{"\n"}{end}'
```

Expected containers:

| Pod role | Containers |
|---|---|
| Controller pod | native `controller`, native `results-sidecar` |
| Worker pod | one native `worker-group` |

The native manifest has no `control-plane`, `worker-group-manager`,
`record-processor`, `event-bus-proxy`, or telemetry-manager containers, so do
not request logs from them.

## Common investigations

### Controller cannot start or attach

```bash
aiperf kube logs --job-id <job-id> --namespace <namespace> --container controller
aiperf kube attach --job-id <job-id> --namespace <namespace>
```

Confirm the controller pod is running and that port-forward permission is
available. The progress stream is native controller WebSocket traffic on the
controller API port (default 9090).

### Worker pod is pending, restarting, or failing

```bash
kubectl get pods -n <namespace> \
  -l aiperf.nvidia.com/job-id=<job-id> -o wide
kubectl describe pod -n <namespace> <worker-pod>
aiperf kube logs --job-id <job-id> --namespace <namespace> --container worker-group
```

Check scheduling events, image access, resource requests, endpoint reachability,
and the worker-group's native distributed-role output.

### Results are unavailable

```bash
aiperf kube results --job-id <job-id> --namespace <namespace>
aiperf kube results --job-id <job-id> --namespace <namespace> --from-pods
```

The controller writes final artifacts to `/results`; the native results sidecar
only serves the completed result tree. In direct mode, use `--from-pods` for
pod-backed retrieval.

### GPU telemetry is absent

Inspect native controller or worker-group logs and the exported artifacts.
GPU telemetry is collected by the Rust runtime in process, not by a
`gpu-telemetry-manager` sidecar. See [GPU Telemetry](gpu-telemetry.md).

## Source anchors

The behaviour described here is owned by the `aiperf` crate's kube command
module, the `kube` crate's API client and its JobSet operator object, and the
engine crate's runtime execution entrypoints.
