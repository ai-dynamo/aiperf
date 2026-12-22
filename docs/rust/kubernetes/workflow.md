---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: End-to-End Workflow
---

# End-to-End Workflow

This page describes the current lifecycle of one Kubernetes benchmark. The
public `aiperf kube` commands are native Rust commands. The in-cluster
reconciler is the native operator.

```mermaid
---
config:
  theme: base
  look: classic
  themeVariables:
    lineColor: '#183153'
    nodeTextColor: '#183153'
    edgeLabelBackground: '#FFFFFF'
    clusterBkg: '#FFFFFF'
    titleColor: '#183153'
---
flowchart LR
    accTitle: Kubernetes benchmark workflow for operator and direct modes
    accDescr: The native CLI validates a benchmark, then either asks the native operator to reconcile it or creates resources directly; both modes run native workload roles and return artifacts through the results service.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    AUTHOR["Config v2 authoring (input)"]:::src -->|"validates benchmark"| PREFLIGHT["Cluster preflight (stage)"]:::stage
    PREFLIGHT -->|"submits profile"| MODE{"Operator mode? (decision)"}
    MODE -->|"yes: creates custom resource"| OP["Native operator (stage)"]:::stage
    MODE -->|"no: creates resources"| DIRECT["Direct Kubernetes submission (stage)"]:::stage
    OP -->|"reconciles JobSet"| JOB["JobSet (state)"]:::store
    DIRECT -->|"creates JobSet"| JOB
    JOB -->|"runs native controller and results-sidecar"| CTRL["Controller pod (run)"]:::out
    JOB -->|"runs native worker groups"| WORK["Worker-group pods (run)"]:::out
    CTRL -->|"serves final artifacts"| RESULT["Results service (result)"]:::out
    WORK -->|"exchanges execution data"| CTRL
    RESULT -->|"returns artifacts"| OBSERVE["Native CLI observation (result)"]:::out
```

Author and validate the benchmark, check cluster access, then submit it. The
resulting JobSet runs a native controller, a native results sidecar, and native
worker groups; use the native CLI to attach, inspect logs, and retrieve results.

## 1. Author and validate

Use `aiperf kube init` to create a Config v2-based Kubernetes input and
`aiperf kube validate` to validate it before submitting. `aiperf kube
preflight` checks cluster access, and with `--config` it also checks the
planned run without creating resources.

```bash
aiperf kube init --output benchmark.yaml
aiperf kube validate benchmark.yaml
aiperf kube preflight --namespace aiperf-bench
```

## 2. Submit

`aiperf kube profile` resolves the benchmark through the native Config v2
path. In operator mode it creates an AIPerf custom resource for the native
operator to reconcile. The operator owns the Kubernetes lifecycle and
materializes the resolved benchmark run for the workload pods.

Direct mode creates namespace-scoped Kubernetes resources from the native CLI
instead of creating an AIPerf custom resource.

```bash
aiperf kube profile --config benchmark.yaml --namespace aiperf-bench
aiperf kube profile --config benchmark.yaml --namespace aiperf-bench --no-operator
```

Direct mode defaults the benchmark image to `nvcr.io/nvidia/aiperf:<version>` only
for a release build. A development or prerelease build of `aiperf` (for example
`0.16.0-dev.0`) has no published image to default to, so pass `--image` or set
`spec.image`.

## 3. Run

The active JobSet has one controller pod and one or more worker pods:

- The controller pod runs the native `controller` and native
  `results-sidecar` (`aiperf --kube-results-sidecar`).
- Each worker pod runs exactly one native `worker-group`.

The controller receives the resolved run, worker groups receive their sliced
share of the run from the controller over the native distributed transport,
and the controller owns final artifacts in `/results`. The topology has no
manager, event-bus, record-processor, or telemetry containers.

## 4. Observe and retrieve

Use native commands to follow the controller and collect artifacts:

```bash
aiperf kube attach --job-id <job-id> --namespace aiperf-bench
aiperf kube logs --job-id <job-id> --namespace aiperf-bench --container controller
aiperf kube results --job-id <job-id> --namespace aiperf-bench
```

For direct pod-backed results, use `aiperf kube results --from-pods`. The
native client retrieves those artifacts through the controller pod's result
service, rather than invoking `kubectl`.

## 5. Complete or clean up

Use the native `cancel`, `shutdown`, `delete`, or `cleanup` commands as
appropriate for the selected resource. The operator reacts to lifecycle
changes for operator-managed workloads; it does not become the benchmark
controller.

## Source anchors

The `aiperf kube` command surface lives in the aiperf crate's Kubernetes
module. The Kubernetes client and the operator, including its JobSet objects,
live in the kube crate.
