---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Rust Internals Diagram Atlas
---

# Rust Internals Diagram Atlas

This page indexes the architecture documents for the native Rust build, at both
the entry-point and subsystem-internals levels. The diagrams are embedded in each
page.

## Entry-Point Diagrams

- [Native Rust Architecture](rust-high-level-architecture.md) - code-derived
  composition, execution, observation, and distributed architecture.

## Subsystem Architecture Documents

These expand the atlas sections into full pipeline detail, with source
citations for every claim.

- [Dataset Pipeline Architecture](rust-dataset-pipeline.md) - `load -> compose ->
  store -> sample -> materialize`, format detection, windowed ingestion, and
  session materialization.
- [Scheduling and Admission Architecture](rust-scheduling.md) - the timing
  plane's trait families, four workload policies, phase lifecycle and drain,
  dispatch modes, credit routing, and adaptive feedback.
- [Graph Engine Architecture](rust-graph-engine.md) - graph lowering,
  validation gates, firing gates, channel-store linearization, and trace
  placement.
- [Endpoint and Transport Architecture](rust-transport.md) - prepared endpoint
  bindings, body materialization, the three protocol branches, and the shared
  clock-free dial seam.
- [Measurement and Output Architecture](rust-observability.md) - observation to
  record, declared retention demand, metric applicability, exact-versus-sketch
  folding, report commit, and exporter order.
- [Distributed Execution Architecture](rust-distributed.md) - promotion, phaser
  generations, dispatch ordinals, collection transport, three merge contracts,
  and the security boundary.
- [Configuration and Sweep Architecture](rust-config-and-sweeps.md) - authoring
  normalization, YAML preprocessing, the resolution gate order, sweep expansion
  contracts, trials and confidence, and adaptive search.
- [Determinism and Reproducibility](rust-determinism.md) - the seed algebra,
  named streams, order independence under parallelism, and exactly what does and
  does not reproduce.
- [Streaming Shadow Replay Architecture](rust-streaming.md) - the nested permit
  chain, finite-requests fencing, turn closure, the eviction watermark, and
  truthful progress horizons.
- [Eval and Agentic Benchmarking Architecture](rust-eval.md) - Harbor package
  import, sandbox and verifier isolation, Compose overlays, the canonical
  trial lifecycle, and evidence contracts.
- [Extension Registry Architecture](rust-extension-registry.md) - the two
  author-facing traits, transactional per-extension registration, and the one
  registry that serves catalog, validation, and execution.
- [Accuracy Evaluation Architecture](rust-accuracy.md) - the four accuracy
  crates, the benchmark/grader/dataset seams, and native-first grading with a
  supervised Python fallback.
- [Telemetry and Ancillary Services](rust-telemetry.md) - GPU telemetry, server
  `/metrics`, synthetic-media publication, and network-latency calibration as
  phase sidecars over the `MetricsFetcher` seam.
- [Virtual Time](rust-simulation.md) - the discrete-event pump, the
  park-on-the-clock obligation, and where else virtual time is reused.
- [Test and Mock Target Architecture](rust-testing.md) - harness topology, the
  mock server's batching and prefix-cache models, the process balancer, and the
  per-record verification requirement.
- [Endpoint Dialect Architecture](rust-endpoints.md) - what a dialect declares
  versus implements, the registered dialects, token context policy, and the
  readiness rule.
- [Tokenizer Architecture](rust-tokenizers.md) - the `TextTokenizer` contract and
  its defaults, the three implementations, and where token counts become
  metrics.
- [Adaptive Control Architecture](rust-adaptive.md) - the closed loop, the
  discover/sustain/complete controller, SLA filters, step formulas, and slot
  debt.
- [Segment Store and Content-to-Wire](rust-segment-store.md) - content
  addressing, layer handles, declarative body plans, and the zero-parse hot
  path.
- [CLI Process and Command Surface](rust-cli-surface.md) - routing and internal
  mode interception, parent/child responsibilities, introspection commands, and
  the Python delegation boundary.
- [Metrics Engine Internals](rust-metrics-engine.md) - typed absence, columnar
  storage, distribution kernels and infinity discipline, sweep-line curves, and
  the declared fold law.
- [Phase Orchestration Internals](rust-phase-orchestration.md) - what survives a
  phase boundary, the runner's exact ordering, ramping, and cancellation.
- [Records and Exporter Internals](rust-records-and-exporters.md) - capture-plan
  validation before effects, batch-versus-lane byte identity, emit order, and each
  sink's guarantees.
- [SLURM Distributed Topology](rust-slurm.md) - allocation-owned launch, rank-derived
  roles, common private worker material, and run-scoped hub discovery.
