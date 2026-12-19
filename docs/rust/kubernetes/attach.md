---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Attach to a Running Benchmark
---

# Attach to a Running Benchmark

`aiperf kube attach` reconnects to a running native controller and prints its
progress stream until the controller reports a terminal state. It does not
deploy, cancel, or retrieve results.

The `aiperf` binary handles pod discovery, port forwarding, and the WebSocket
connection itself; it does not shell out to `kubectl`.

## Usage

```bash
aiperf kube attach
aiperf kube attach --job-id aiperf-bench-7f2a --namespace aiperf-bench
aiperf kube attach --job-id aiperf-bench-7f2a --namespace aiperf-bench --ignore-not-found
aiperf kube attach --job-id my-sweep --variation 2 --trial 0 --namespace aiperf-bench
```

```text
aiperf kube attach [JOB_ID | --job-id NAME] [-n NAMESPACE] [--ignore-not-found]
                   [-v VARIATION [-t TRIAL]] [-p 0]
```

| Flag | Description |
|---|---|
| `JOB_ID`, `--job-id NAME` | Job ID. When omitted, the CLI resolves its saved last benchmark. |
| `-n`, `--namespace NAMESPACE` | Namespace containing the controller pod. |
| `--ignore-not-found` | Return success when no matching controller pod exists. |
| `-v`, `--variation N` | Attach to child variation `N` (0..199) of an `AIPerfSweep`. |
| `-t`, `--trial N` | Trial index within the variation (0..9); requires `--variation`. |
| `-p`, `--port PORT` | Only `0` (automatic) is accepted: attach streams the controller over the Kubernetes API and binds no local socket. |
| `--kubeconfig`, `--kube-context` | Kubeconfig file and context for this invocation. |

## How it works

The native client selects exactly one pod labeled as the controller for the
job, port-forwards to the controller API port (the pod's `prometheus.io/port`
annotation, default 9090) over the Kubernetes API, and subscribes to the controller WebSocket. A
`completed`, `failed`, or `cancelled` state finishes the attach operation.
Disconnected streams are retried with bounded backoff. Interrupting attach only
closes the local connection.

The controller pod contains the native `controller` and the native
`results-sidecar`. Attach talks to the controller, not the sidecar. Worker pods
contain one native `worker-group`; they are not attach targets.

## Troubleshooting

Use `aiperf kube list` or `aiperf kube debug` to identify the job and inspect
native controller logs when attach cannot reach a terminal stream:

```bash
aiperf kube logs --job-id aiperf-bench-7f2a \
  --namespace aiperf-bench --container controller
```

The caller needs Kubernetes access to the controller pod and the
port-forward subresource.

## Source anchors

The attach path lives in the `kube` module of the `aiperf` crate, built on the
`client` module of the `aiperf_kube` crate.
