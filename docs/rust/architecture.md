---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Architecture of AIPerf
---

# Architecture of AIPerf

The native build of AIPerf is a Rust load generator and measurement system for
AI inference servers. The installed `aiperf` command is the `aiperf` binary
(package `aiperf`). Python is not a launcher or an alternate benchmark runtime.

This page is the short product-level map.

## Product Boundary

The public `aiperf profile` parent resolves Config v2, expands planned runs, and
constructs a complete typed `BenchmarkRun`. For each run it self-spawns the exact
same executable in the private `--execute-v2` mode and sends one bounded
protocol-v2 request over stdio:

```text
RunRequestV2 { protocol_version: 2, run: BenchmarkRun }
```

`aiperf-core` owns this wire contract. `aiperf-engine` validates, prepares,
and executes the run. Runtime-only prepared state is never serialized. Public
configuration validation and Kubernetes commands are native CLI paths as well;
there is no Python fallback for those command surfaces.

## Execution Path

1. The native parent parses CLI input and resolves Config v2 into strict typed
   runs.
2. The exact executable receives a bounded `RunRequestV2`, performs static
   validation, and prepares datasets, workload graphs, endpoint transports,
   scheduling, admission, and output capture.
3. Native workers issue requests through the selected HTTP, gRPC, WebSocket,
   SageMaker, or dry-run transport. All transports feed the same observer contract.
4. Native metrics and record consumers fold completed requests, retain only
   declared data, and build the authoritative report.
5. `aiperf-v2.json` is committed atomically before the deterministic exporter
   fan-out produces the configured artifacts and uploads.

The same runtime drives live and deterministic simulated execution through an
injected clock. Transport selection does not create a second scheduling or
measurement implementation.

## Native Ownership

The Rust workspace owns the benchmark runtime end to end:

| Area | Native owner |
| --- | --- |
| CLI, Config v2 resolution, run planning | `aiperf`, `aiperf-workloads` |
| Protocol-v2 request and event contracts | `aiperf-core` |
| Validation, preparation, and execution | `aiperf-engine` |
| Dataset loading, sampling, and workload graphs | `aiperf-workloads` |
| Scheduling, admission, transport, and observation | `aiperf-workloads`, `aiperf-engine` |
| Metrics, records, reports, and exporters | `aiperf-results` |
| Multi-process controller and worker-group roles | `aiperf-engine` |
| Kubernetes command surface, operator, and workload roles | `aiperf`, `aiperf-kube` |

Registries are composed and frozen before execution; `aiperf plugins list` shows
what the running binary carries.

## Record-Type Channels

A completed request becomes a scoped record view and is offered to registered
live consumers. Each consumer declares its demand for
ingest data, output text, raw exchanges, dispatch order, or full retained
records. The runtime computes the union, enforces each consumer's individual
scope, and can fold and discard records that nobody needs to retain.

This demand-driven fan-out supplies live metrics, heartbeat and result streams,
per-record artifact writers, and adaptive sampling. Accuracy, GPU telemetry,
server metrics, and endpoint facts join the same typed native report.

## Distributed Execution

`aiperf-engine`'s `distributed` module owns the native controller and worker-group topology. The
controller distributes complete authenticated run material, coordinates phase
transitions, merges worker-group results under declared fold laws, and lands
artifacts. Each worker-group executes the same runtime used by a local profile
run. The protocol-v2 `BenchmarkRun` remains the complete distributed execution
contract; distributed code mutates typed runs and keeps landed source paths in
non-serializable overrides.

## Kubernetes Topology

The in-cluster reconciliation loop is the native operator (`aiperf
--kube-operator`). It owns Kubernetes watches, claims, retries, JobSet
materialization, status, result serving, and sweep lifecycle orchestration. It
does not run the benchmark engine itself.

An ordinary benchmark JobSet has:

- one controller pod with the native `controller` container and the native
  `results-sidecar` (`aiperf --kube-results-sidecar`);
- one or more worker pods, each with one native `worker-group` container.

The controller, results-sidecar and worker-group workloads are native.

## Retained Python Boundaries

Python remains only where the accepted product boundary requires it:

- the numerical search planners, invoked through a private native-to-Python
  handoff;
- `aiperf analyze` and `aiperf plot` utility implementations delegated by the
  native CLI;
- accuracy grading helpers.

Python plot extensions are supported (see
[Plot Plugin System](plugins/plugin-system.md)). Runtime, dataset, transport,
metrics, exporter, Config v2, and the Kubernetes results sidecar are native.

## Contracts and Artifacts

The native report is the committed authority. Exporters run afterward in a
stable order, and capture requirements are validated before side effects.
External schemas and accepted command behavior remain contracts.
