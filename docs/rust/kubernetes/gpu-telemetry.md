---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: GPU Telemetry
---

# GPU Telemetry on Kubernetes

GPU telemetry is native runtime behavior. It is collected by the Rust
execution path from the configured telemetry sources, folded into the native
run summary, and written with the run's other artifacts when configured.

Kubernetes does not add a GPU telemetry manager container. The
controller pod contains the native `controller` and native
`results-sidecar`; each worker pod contains one native `worker-group`.

## Runtime flow

1. The native role starts the configured GPU telemetry source as part of the
   benchmark runtime.
2. The runtime records telemetry for the run and phase boundaries alongside
   the native metrics accumulator.
3. The controller owns final artifact publication in `/results`.
4. The native `results-sidecar` exposes completed artifacts read-only; it does
   not collect telemetry.

The native runtime can write the GPU telemetry record stream when that
artifact is configured. Absence of a separate Kubernetes container is expected
and is not evidence that telemetry is disabled.

## Kubernetes considerations

Configure sources with the same flags as a local run: pass DCGM endpoint URLs
with `--gpu-telemetry`, or disable collection with `--no-gpu-telemetry` (see the
[GPU telemetry tutorial](../tutorials/gpu-telemetry.md)). Telemetry endpoints
and device access must be available to the native workload role that collects
them. Check the relevant `controller` or `worker-group`
logs and the exported artifacts, rather than looking for a
`gpu-telemetry-manager` pod or sidecar.

To inspect the current container topology:

```bash
kubectl get pods -n <namespace> \
  -l aiperf.nvidia.com/job-id=<job-id> \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[*].name}{"\n"}{end}'
```

The output should show `controller results-sidecar` for the controller pod and
`worker-group` for each worker pod.

## Source anchors

The JobSet objects live in the operator objects module of the `kube` crate,
GPU telemetry capture in the `engine` crate, and the results-sidecar role in
the `aiperf` crate's Kubernetes roles module.
