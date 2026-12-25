<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rust workspace guidance

These instructions apply under `rust/crates/` in addition to the native instructions in `rust/`.

## Ownership and dependencies

- Put a public type or trait in the lowest-level crate that owns its semantics. Import it from that crate at every call site.
- Treat each crate's `Cargo.toml` as the authoritative dependency boundary. Avoid upward dependencies from boundary or category crates into composition/application crates.
- The workspace members are `aiperf-core`, `aiperf-results`, `aiperf-workloads`, `aiperf-engine`, `aiperf-kube`, `aiperf-eval` and the `aiperf` binary, plus `aiperf-macros`, `aiperf-mock-server` and `aiperf-test-support`. Each package sits at its flat `crates/<crate>/` location, with its subsystems as modules under `src/`. Do not nest one package inside another; `crates/mock-server/tools/fastmock-uring/` is a separate, self-contained workspace.
- Route code by owner. The workspace `Cargo.toml` `[workspace.metadata.aiperf.owners]` names every package's owner. The task-to-owner routing table is in `docs/rust/module-organization.md`, the front door for "I'm changing X — where do I go?".
- Dependency direction follows owner levels: L1 `core` < L2 `results`, `workloads` < L3 `engine` < L4 `kube`, `eval` < L5 `aiperf` (`[workspace.metadata.aiperf] levels`). A normal or build dependency may target the same or a lower level, and every owner-to-owner edge must also appear in `[workspace.metadata.aiperf.edges]`; level eligibility alone does not authorize an edge. `aiperf-test-support` depends on no AIPerf crate and is used only from dev-dependency tables.
- Register capabilities explicitly in the owning category or application composition layer. Unknown identifiers and unsupported combinations fail closed.
- Use strict serde request DTOs and reject unknown fields at control-input boundaries (CLI/config, run requests, external API requests). Records emitted by AIPerf's own peers (worker/controller results, metrics, artifacts read back) are not request DTOs: follow their contract's tolerance for additive or degraded fields. Keep prepared resources and runtime handles outside serialized contracts.

## Runtime and performance

- Route measurement, deadlines, scheduling, and backoff through the injected `Clock`; do not call wall-clock or Tokio timing primitives directly in clock-aware code.
- Unit tests use the injected virtual clock (`SimClock`/scripted runtime), not authored real-time waits. The paused Tokio clock (`crates/core/src/clock/test_util/paused_clock.rs`) is library code behind `aiperf-core`'s `test-util` feature, which only dev-dependency tables enable. Review enforces the virtual-time rule for every timing API, including intervals, blocking I/O and subprocess waits.
- Keep request and token hot-path state worker-local. Do not introduce `Arc<Mutex<_>>`, blocking work, or cross-thread spawning there without a measured and documented need. Unbounded channels on that path require a documented justification — measured where measurement is possible — and are permitted where bounding would park a producer and distort what is being measured; see "Bounds and limits" in the native instructions.
- Never hold a lock across `.await`. Prefer RAII cleanup and bounded ownership over background cleanup.
- Preserve streaming bytes until framing is complete; UTF-8 code points can span network chunks.
- Loopback HTTP traffic must bypass ambient proxies. Preserve socket, TLS, UDS, and no-follow security policy at shared seams.
- Preserve absent measurement fields as absent, finite-number requirements on values AIPerf serializes (not a validation gate on incoming peer data), and endpoint usage payloads according to their contract.

## Rust style

- Add `//!` documentation to modules and `///` documentation to public items. Comments explain constraints or interactions, not syntax or history.
- Use explicit error types with useful `Display` implementations in libraries; `anyhow` is appropriate at application and CLI boundaries.
- Avoid `unwrap()` and `expect()` in production paths. If an invariant makes one unavoidable, explain the invariant locally.
- Use `tracing`, not `log`, with structured fields. Reserve `info!` for useful user-visible events; routine internals are `debug!`, and hot-path diagnostics are `trace!` or omitted.
- Avoid unnecessary clones and wrapper layers. Do not wrap handles that already provide cheap shared ownership.
- Boolean names use `is_`, `has_`, or `needs_` when that improves meaning. Names must not promise behavior they do not provide.
- Prefer stdlib or Tokio primitives already in use over new dependencies.

## Rust verification

Keep integration suites in their owning crate under `tests/integration/`. Register every test-bearing file under that tree directly in `tests/integration.rs`, using `#[path = "integration/<suite>.rs"] mod <suite>;`. Shared helpers belong under `tests/support/`. Inline child modules and embedded build-script/example self-tests remain in their owning suites. Consolidated packages set `autotests = false` and declare their harness with `[[test]]`; do not add standalone `tests/<suite>.rs` targets.

For interactive runs, `cargo test -p <package> --test integration <suite>::` is a substring filter and may also select suffix-named suites. Makefile targets and the schema generator use `tools/cargo_test_suites.py` to require nonempty anchored membership and execute exact names with `--include-ignored`.

Tests that mutate process-global state or inspect process-wide caches/probes use `aiperf_test_support::isolation::ran_in_child` (dev-dependency `aiperf-test-support`); pure neighbors stay in-process. Real-clock correctness bounds belong in the exact-filtered serial tier `make -C rust test-native-unit-timing-serial`, not the parallel harness run. `make -C rust test-runtime-timing-serial` runs both that tier and `make -C rust test-runtime-calibration-serial`; calibration must not become the sole owner of a correctness assertion. Ordinary native resource tests with defensive watchdogs but no elapsed-time or pacing assertions run in their owning feature integration harnesses.

A host that cannot execute a hard serial control (for example the live PID-1 parent-death control) prints `SKIP ... (not PASS)` to mark deliberate non-coverage rather than a passing assertion; a required CI lane that cannot execute it fails closed.

Start with the owning crate and affected feature set. Typical checks are:

```bash
cargo test -p <package> <focused-test-or-filter>
cargo fmt --all --check
cargo clippy -p <package> --all-targets -- -D warnings
```

Product end-to-end tests run through `make -C rust test-e2e`, which builds the CLI first; plain `cargo test --workspace` does not supply that binary. Exercise feature-bearing code with the exact relevant feature instead of assuming the default build covers it.

New endpoint, transport, workload, metric, dataset, graph, streaming, distributed, or artifact behavior needs deterministic end-to-end coverage in addition to unit tests. Fix TTFT/ITL jitter and tokenizer/input/output lengths in generated-token timing tests, inspect raw per-record output, and exclude terminal usage or completion frames from generated-token ITL.
