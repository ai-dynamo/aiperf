<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Native AIPerf agent instructions

These instructions apply to everything under `rust/`, the native Rust
implementation of AIPerf. The repository-root agent instructions describe the
Python AIPerf product; for files under `rust/`, the instructions here and in
the scoped files below `crates/` and `src/aiperf/` take precedence where they
differ. The DCO, commit, and contribution rules in the root `CONTRIBUTING.md`
still apply.

Paths below are relative to `rust/` unless they start with `docs/rust/`, which
is the published native documentation at the repository root.

## Greenfield implementation

The native implementation preserves documented product behavior and accepted
external wire, configuration, and artifact contracts. It does not preserve
internal Rust APIs or module layouts for their own sake.

- Do not keep aliases for deprecated names, Rust-only compatibility code paths, compatibility wrappers, or module-path shims.
- Do not publicly re-export APIs across workspace crate boundaries; consumers depend on and import the owning crate directly.
- Update callers and remove the replaced API in the same change.
- Move contracts shared by multiple crates to the appropriate lower-level owner instead of forwarding them through an unrelated crate.

`compat` may name required external behavior (byte-exact Python RNG
compatibility, AgentX input semantics), never an internal Rust compatibility
surface.

## Product boundary

`aiperf` is the native Rust binary (package `aiperf` in `crates/aiperf`).
`aiperf profile` resolves Config v2 and plans in the native parent, then
self-spawns the same executable with `--execute-v2` over the protocol-v2 stdio
boundary. `aiperf config validate` and every `aiperf kube` subcommand run
natively. `aiperf analyze` and `aiperf plot` delegate to the Python utility
modules under `src/aiperf/` (`crates/aiperf/src/delegate.rs`).

The native Helm chart (`deploy/helm/aiperf-operator/`) runs
`aiperf --kube-operator`, a native reconciliation engine in
`crates/kube/src/operator/` with its handlers and object builders in sibling
submodules. The `controller` and `worker-group` roles are native; the SLURM
controller rank invokes the same native `profile` path and the other ranks are
native worker groups.

The protocol-v2 wire contract is the boundary for distributed execution and for
native Kubernetes controller-to-worker runs
(`crates/core/src/protocol/runner_v2/`):

```text
RunRequestV2 { protocol_version: 2, run: BenchmarkRun }
```

Whichever side constructs it sends the complete strict `BenchmarkRun`
(`contracts/runner/v2/benchmark-run.schema.json`). The engine bounded-reads,
decodes, statically validates, prepares, and executes it. Runtime-only prepared
state is not serialized. Distributed execution mutates typed runs and keeps
landed source paths in non-serializable overrides.

When requirements conflict, use this order:

1. Documented product behavior and accepted external contracts.
2. Executable manifests and code.
3. Current internal Rust APIs and module layout.

Only the first two can require compatibility. Ground architecture claims in
executable code and manifests, and read the owning module's documentation and
the relevant `docs/rust/` page before changing subsystem behavior.

## Repository map

- `crates/` — the Cargo workspace: product crates `core`, `results`,
  `workloads`, `engine`, `kube`, `eval` and `aiperf`, plus `macros`,
  `mock-server` and `test-support`. `Cargo.toml`
  `[workspace.metadata.aiperf]` records every package's owner, the owner levels
  and the permitted owner-to-owner edges. Scoped rules: the instructions file in
  `crates/`.
- `src/aiperf/` — Python support code (`analyze`, `plot`, accuracy graders,
  planner shims, Kubernetes vocabulary). Scoped rules: the instructions file in
  `src/aiperf/`.
- `contracts/` — external schemas and protocol contracts (Config v2, runner v2,
  datasets, replay, SSE).
- `deploy/helm/aiperf-operator/` — the native operator chart.
- `tools/` — generators and source checks driven by the `Makefile`.
- `.agents/skills/` — task skills for agents working in this tree.
- `docs/rust/` — published native documentation. `docs/rust/architecture.md`
  and `docs/rust/rust-architecture.md` describe the architecture;
  `docs/rust/module-organization.md` is the module and ownership map and the
  front door for "I'm changing X — where do I go?".

## Security posture

AIPerf is a developer-focused benchmarking and orchestration tool. It supports
production benchmark deployments, but is not itself a production inference
service or general-purpose security boundary.

| Situation | Required response |
| --- | --- |
| Credentials, untrusted control input, authority/privilege boundaries, unsafe paths, or credible integrity, data-loss, or code-execution risk | Keep secure defaults; reject ambiguity, missing proof, and implicit downgrade. Fail closed at that boundary and redact sensitive diagnostics or artifacts. Peer-emitted records, results, metrics, and worker/controller output are not untrusted control input merely because they cross a process boundary; these protections still apply wherever they carry a listed risk. |
| An insecure/debug mode is needed for trusted testing or compatibility | Require explicit opt-in, bounded scope, clearly documented risk, and no silent claim that the run or artifact is secure or comparable. |
| Hardening would hinder normal benchmarking, debugging, automation, extension, performance, or compatibility without addressing a concrete risk | Weigh benefit against user cost; do not block solely because stricter behavior is possible. |
| A missing capability or unenforced resource or parity limit (for example an unenforced disk quota on a pinned Harbor task) would make a supported benchmark or accepted external contract unable to run | Treat the limit as the defect, not the benchmark: run with the closest honest behavior, label every unenforced or weaker condition, and never claim enforcement, isolation, pinning, or comparability that was not established. The first row keeps precedence: this never applies to credentials, untrusted control input, authority or privilege boundaries, unsafe paths, or credible integrity, data-loss, or code-execution risk. Refuse when the result cannot be labelled truthfully. |
| A consequential security/product tradeoff is accepted | Record the threat, benefit, user impact, alternatives, mitigations, decision, and residual risk in the owning documentation and the pull request description. |

## Bounds and limits

**Bounds that fail otherwise healthy runs are bad: fix the bound, not the run.**
Prefer no artificial ceiling to an arbitrary one. **Unbounded queues are explicitly
allowed** when dropping, blocking or throttling would distort measured latency
and throughput. Untrusted-input reads, redaction, path safety, DoS depth/fuel
guards and external wire/schema/parity contracts remain unaffected.

## Working practices

- Keep changes focused and preserve unrelated work.
- Add the NVIDIA SPDX copyright and Apache-2.0 license header to source files (`make -C rust add-copyright ARGS="<paths>"`).
- At every input, path, and external process boundary, preserve no-follow, bounded-read, secret redaction, and cleanup behavior.
- Fail closed at untrusted/control-input and authority boundaries and for the risk classes in the first security-posture row. Outside those cases, tolerate peer-emitted data from AIPerf's own components according to its contract and label every degraded condition; never accept it in a way that overstates a result.
- Preserve deterministic behavior: stable ordering, seeded identities, explicit finite numeric values in what AIPerf emits, and injected clocks where the subsystem requires them.
- Update code, tests, schemas, and documentation together when a contract changes.
- Use tests proportional to risk. A unit test alone is insufficient for product behavior that crosses the CLI/engine, transport, distributed, dataset, or artifact boundary.
- Do not claim completion without running the relevant checks and inspecting their output. Report checks that could not run and why.

## Documentation

- Executable source and manifests establish current runtime behavior. Verify documentation claims against them; do not infer behavior from tests alone or from agent instructions.
- Describe the current system directly. Avoid transitional language, unsupported guarantees, and implementation detail that belongs in code comments.
- Preserve exact external names, CLI spelling, schema fields, defaults, feature gates, and failure behavior. Link to the canonical owner rather than copying large catalogs.
- Keep `docs/rust/module-organization.md` synchronized with crate and module additions, removals, renames, ownership changes, and dependency changes.
- `docs/rust/cli-options.md`, `docs/rust/config-v2-options.md` and `docs/rust/environment-variables.md` are generated from source: change the source, then run `make -C rust generate-cli-docs` or `make -C rust generate-rust-env-docs`.
- Every new page under `docs/` must be listed in `docs/index.yml`.
- Keep examples executable and focused. Mark placeholders clearly and never present illustrative secrets, hashes, or endpoints as real values.

## Change-sensitive verification

Choose the narrowest checks that prove the change, then expand for cross-cutting
work. `make -C rust help` lists every target and variable.

| Change | Minimum verification |
| --- | --- |
| Instructions or documentation only | Inspect the diff for stale paths, duplicated sources of truth, and accidental contract changes; no Cargo build or test |
| Python support code (`src/aiperf/`) | `make -C rust python-lint python-fmt-check`; exercise the change through its native caller |
| Rust source | Focused `cargo test -p <package> <filter>` (or `make -C rust test PACKAGE=<package> FILTER=<filter>`); `make -C rust fmt-check`; `make -C rust clippy PACKAGE=<package>` when behavior or APIs changed |
| Protocol, schema, CLI-to-engine, or distributed boundary | Focused tests on both producer and consumer; `make -C rust check-benchmark-run-schema check-config-schema` |
| CLI options or environment variables | `make -C rust check-cli-docs check-env-docs` |
| User-visible behavior or artifacts | Deterministic end-to-end coverage that inspects raw output (`make -C rust test-e2e`) |

Do not substitute a broad slow suite for missing focused evidence.

## Supported platforms and recurring failure patterns

Native code must compile and pass on linux-amd64, linux-arm64, windows-amd64,
windows-arm64 and macos-arm64 (`.github/workflows/rust-ci.yml`).

Patterns that repeatedly break CI — check these before merging:

- **A branch behind `origin/main` fails on code it never touched.** CI and the
  merge queue test against the current main, so staleness is the first
  hypothesis on any red run: check `git rev-list --count HEAD..origin/main`
  before reading the log.
- **`RUSTFLAGS` replaces the cargo config's rustflags; it does not append.**
  `RUSTFLAGS=-D warnings` silently drops `--cfg tokio_unstable` and the Linux
  linker flags from `.cargo/config.toml`. Reproduce CI with
  `RUSTFLAGS="-D warnings --cfg tokio_unstable"` plus `--all-features` and
  `--all-targets`; each has hidden a real failure.
- **cfg(unix) dead code on Windows targets.** New helper/fn/test code that is only
  referenced from unix-only call sites fails the warnings-denied Windows build.
  Gate with `#[cfg(all(test, unix))]` / `#[cfg(unix)]` at the right granularity —
  keep the behavior, gate the reference.
- **Stale fixtures after semantic changes.** Changing validation silently
  invalidates recorded golden fixtures. Regenerate native goldens in the same
  change; fixtures captured from Python AIPerf are kept and adjusted by pinned
  expectation updates instead of regeneration.
- **Fixture lock hash drift from generated headers.** Adding the SPDX header to a
  hashed fixture file changes the lock hash. Keep header application and hash
  updates atomic in one commit.
- **Schema drift between the published contracts and code.** New optional fields in
  `BenchmarkRun` must be mirrored in `contracts/runner/v2/benchmark-run.schema.json`
  (`make -C rust generate-benchmark-run-schema`) or
  `make -C rust check-benchmark-run-schema` fails.
- **Unused imports under `-D warnings`.** Any import left unused after a refactor
  fails warnings-denied builds. Run focused
  `cargo clippy -p <package> --all-targets` before opening a pull request.
- **Oversized async futures.** Deeply nested orchestration futures can blow the
  stack in debug CI. Box large futures at boundaries.
- **Load-sensitive pacing assertions.** Tests that assert minimum throughput/rate
  under CI load flake. Use `SimClock` companions or drop load-sensitive minimums.
- **Docker identity truncation.** `docker container ls` without `--no-trunc`
  returns 12-char IDs; any downstream exact-match (name vs full `.Id`) admission
  check then fails. Match on full identity.
- **Serialized artifact shapes.** Changing a serialized artifact's shape breaks
  every test helper that reads the earlier shape. Update all readers in the same
  change.
