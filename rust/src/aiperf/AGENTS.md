<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python support guidance

These instructions apply under `rust/src/aiperf/` in addition to the native instructions in `rust/`. This tree is the Python support code of the native binary; Python AIPerf itself lives in the repository-root `src/aiperf/` and follows the root instructions.

## Ownership and boundaries

- This tree owns the Kubernetes support vocabulary (the shared label/container/CR vocabulary and the `AIPERF_K8S_*` settings), the bounded numerical policy behind the private planner shim, the `analyze` and `plot` utility modules, and accuracy extension support. The native binary's in-cluster reconciliation loop, results sidecar and Kubernetes object builders are Rust; do not add Python equivalents here.
- The native Rust binary owns the public CLI, Config v2 resolution and validation, profile execution, sweep and trial lifecycle, distributed roles, metrics, exporters, and every public `aiperf kube` command. Do not add a Python launcher, public CLI fallback, Config v2 authoring implementation, or a second execution path here.
- Live OTLP and post-run MLflow export are native. Do not add a Python live-streaming bridge, runtime post-processor graph, or Python runtime metric registry.
- The native operator reconciles Kubernetes resources; it does not construct runnable benchmark plans or execute benchmark workloads. The native Kubernetes roles receive a complete strict `BenchmarkRun` in `RunRequestV2` protocol version 2.
- The planner shim accepts only the native parent's bounded initialized domain and terminal observations. It may suggest numerical candidates, but it must not own runnable plans, trial lifecycle, artifacts, retries, credentials, or Kubernetes state.
- Keep runtime-only resolved resources, credentials, landed paths, process handles, and prepared state out of serializable models. The planner and accuracy helpers must preserve their narrow native process and wire boundaries.
- Preserve the public utility, evaluator, and artifact behavior this tree owns unless the task explicitly changes its external contract.

## Python implementation

- Type all changed production APIs precisely. Prefer domain models, enums, protocols, and narrow dataclasses/Pydantic models over untyped dictionaries or `Any`.
- Closed wire/config models reject unknown fields. Keep extension bags open only where the external contract says they are open.
- Use `orjson` for JSON production paths and preserve deterministic key/value and list ordering where bytes, identities, or fixtures depend on it.
- Keep async paths non-blocking. Bound subprocess I/O, terminate and reap children on cancellation/error, redact secrets from logs/errors, and keep temporary-file cleanup explicit.
- Raise errors at the layer that can add useful context; do not catch broad exceptions only to continue with a fallback.
- Keep the isolated `analyze` and `plot` module entry points, the Kubernetes support library, the planner protocol, and accuracy-worker dispatch synchronized with their native callers. Exercise each through its actual process or Kubernetes boundary rather than only calling helpers.

## Python tests and checks

- Exercise a change through the boundary that uses it: the native caller's Rust tests for the planner, grader and accuracy shims, and the `aiperf analyze` / `aiperf plot` delegation for the utility modules.
- Test rejected input, tolerated or degraded input (accepted and labelled rather than aborting), and cleanup/effect ordering, not only successful model construction. For planner or private-shim protocol changes, verify canonical serialized bytes or schema plus the native consumer.
- Use existing fixtures and deterministic clocks/seeds. Avoid network access unless the test is specifically an integration test for it.
- Run Ruff lint and format checks with `make -C rust python-lint python-fmt-check`.
