<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# AIPerf Rust Architecture

> Scope: the current Rust implementation in this crate workspace. `aiperf`
> owns the native `aiperf` executable, the `aiperf-core`
> `protocol::runner_v2` module owns the runner-v2 wire, and `aiperf-engine`
> owns execution and cross-process roles. `Cargo.toml` is authoritative for the workspace member list and dependency
> graph. This page traces the command-to-results path; executable source and
> manifests are truth.

---

## 0. One-paragraph summary

AIPerf is a **Rust-executed** load generator and measurement front end for
inference servers. The `aiperf` package owns the native `aiperf` entry point
and exact-image execution child. For each profile run, the parent resolves
Config-v2 and constructs one strict
`aiperf-core::protocol::runner_v2::RunRequestV2`, then self-spawns `aiperf
--execute-v2` over stdio. The `aiperf-core` protocol module owns requests,
responses, controls, events, and bounded framing; runtime owns application
composition, validation, preparation, and execution; distributed owns controller
and worker-group topology. The child drives the selected workload over the injected
`Clock` and transport seams, writes the authoritative `aiperf-v2.json` report,
fans out native exporters, and emits its typed terminal result.

---

## 1. The two seams (the whole architecture)

Everything else is built on two trait seams. If you understand these, the rest is composition.

### 1.1 Clock — the core crate's clock module

One `Clock` trait (`aiperf_core::clock`) abstracts wall-vs-virtual time so the **same** tokio
executor runs live or as a deterministic discrete-event simulation.

- `now_ns() -> i64`, `sleep(self: Rc<Self>, duration_ns) -> Pin<Box<dyn Future>>`,
  `is_virtual() -> bool` (default `false`).
- **`RealClock`** (`clock/real_clock.rs`) — monotonic `Instant`; on Linux `sleep` arms a
  one-shot `CLOCK_MONOTONIC` **timerfd** (ns resolution) awaited via `AsyncFd`, *not*
  `tokio::time`'s 1 ms timer wheel (which would destroy µs/ns firing gates). `RealClockAnchor`
  is a copyable origin so per-reactor clocks in thread-per-core share one timeline without a
  shared object.
- **`SimClock`** (`clock/sim_clock.rs`) — integer-ns discrete-event clock: `now_ns: Cell`,
  `seq: Cell`, `heap: BinaryHeap<Sleeper>`. `Sleeper{at_ns, seq_no, waker}` with **reversed
  `Ord`** so the earliest `(at_ns, seq_no)` fires first; the monotonic `seq_no` (registration
  order) is the deterministic tie-break. `next_event_time()` / `advance_to(ns)` are deliberately
  **not** on the `Clock` trait (meaningful only for sim; driven through `Rc<SimClock>`).
- **Drivers** dispatch through `Clock::drive`: the default impl (`clock.rs`, `drive_real` in
  `clock/driver.rs`) lets the tokio reactor drive; `SimClock` overrides `drive` with `drive_sim`, an
  **idle-pump** — poll the `LocalSet` to quiescence (a `FlagWaker` detects
  same-instant wakes) draining all same-timestamp work, then `advance_to(next_event_time())`
  waking heap-ordered sleepers, repeat; panics on a clock-starved run (idle with no clock
  event).

### 1.2 Transport — the core crate's exchange model

The transport-neutral dispatch/measure seam, owned by `aiperf_core::model::exchange::dispatch` and consumed by
`aiperf_core::dispatch` (collector, observer, and turn vocabulary), which imports only
`aiperf_core::model::exchange` and `aiperf_core::segment_store` from the same crate, so it cannot name a runtime, engine, router, KV,
HTTP, or gRPC type. Transports elsewhere define their own request types and implement
`Dispatchable` against it.

- **`Dispatchable: Send + Sync`** — every concrete request implements `uuid()`,
  `input_length()`, `max_output_tokens()`. The crate never names concrete request types.
- **`RequestSink<R: Dispatchable>`** (`#[async_trait(?Send)]`) — `dispatch(req, obs)`. `?Send`
  because the hyper/gRPC sinks are `!Send` (hold `Rc<dyn Clock>`), driven on a `LocalSet`. A
  request that finishes with an *error terminal* still returns `Ok(())` after
  `obs.on_terminal(..)`; `Err` is reserved for a transport failure the caller must surface.
- **`RequestObserver`** — **no `Send`/`Sync` supertraits**, so each thread-per-core worker owns
  a local observer graph in `Rc`/`RefCell` with no per-token mutex. Callback sequence per
  request:
  1. `on_arrival(uuid, arrival_ns, input_length, requested_output_length)`
  2. `on_admit(uuid, admit_ns, reused_input_tokens)`
  3. tokens — `on_token(uuid, at_ns)` **or** `on_classified_token(uuid, at_ns,
     ObservedTokenKind::{Output,Reasoning,Mixed})` (default falls back to `on_token`) **or**
     `on_output_tokens(uuid, at_ns, tokens: u64)` per-frame (default calls classified Output).
  4. `on_usage(uuid, ObservedUsage)` — terminal authoritative server usage, 16 optional fields;
     default no-op, absent fields stay absent.
  5. `on_endpoint_metrics(uuid, ObservedEndpointMetrics)` — image/video facts; default no-op.
  6. `on_terminal(uuid, ReplayTerminalStatus::{Completed,Rejected,Canceled,Failed})`
     (`on_terminal_at` adds the run-relative terminal instant; default forwards to `on_terminal`).
  Other hooks (load report, spec-decode, token eligibility, round-trip, route, input/visible
  token counts, response-settled) are default no-ops.
- TTFT is *derived* as the first token callback; sinks emit no separate first-token event.
- **`CollectorObserver`** / **`TraceCollector`** (`aiperf-core::dispatch` `observer.rs`, `collector.rs`) — a pure,
  clock-free recorder (callers supply Clock-derived timestamps) producing a `TraceSimulationReport`.

Real HTTP, native gRPC, and mock HTTP **all** feed this same observer
seam, so scheduling, pacing, admission, adaptive control, and reporting **never branch on the
backend**.

*The observer seam is the only thing sinks and the measurement graph share; scheduling, admission, adaptive control, and reporting never branch on the backend.*

```mermaid
sequenceDiagram
    participant S as Scheduler / admission
    participant K as RequestSink (HTTP, gRPC)
    participant O as RequestObserver
    S->>K: 1 dispatch(req, obs)
    K->>O: 2 on_arrival
    K->>O: 3 on_admit
    loop each response frame
        K->>O: 4 on_token / on_classified_token / on_output_tokens
    end
    K->>O: 5 on_usage (server usage, optional)
    K->>O: 6 on_endpoint_metrics (optional)
    alt request reaches a terminal state
        K->>O: 7 on_terminal (Completed / Rejected / Canceled / Failed)
        K-->>S: Ok
    else transport failure
        K-->>S: Err surfaced to the caller
    end
```

---

## 2. Crate topology

| Package | Role | Depends on |
|---|---|---|
| `aiperf-core` (L1) | Shared vocabulary and wire contracts: `protocol::runner_v2`, Config-v2, exchange, metric/report/agent/graph models, the segment store, endpoint dialects, gRPC protocols, tokenizers, request execution, the HTTP wire client, RNG, environment loading, terminal policy and CPython parity. | `aiperf-macros` (build time) and dev-only `aiperf-test-support`. |
| `aiperf-results` (L2) | What happened and how it is recorded: records, metrics, GPU/server telemetry, accuracy grading, the report model and report I/O, exporters, live view, playback, `rich`, and the operator results layout. | `aiperf-core`. |
| `aiperf-workloads` (L2) | What to send and when, how an authored document becomes a run, and the hosted seam (`hosted`, reaching execution only through traits it owns): `resolve`, datasets, graph programs, streaming, scheduling, adaptive, routing, timing, agent vocabulary. | `aiperf-core`. |
| `aiperf-engine` (L3) | Running a workload live, in one process or across many: `capture`, `request`, `endpoint_control`, `readiness`, and the WebSocket wire. | `aiperf-core`, `aiperf-results`, `aiperf-workloads`. |
| `aiperf-kube` (L4) | The Kubernetes control plane: the operator's reconciliation engine, handlers and object builders, its HTTP surface and asset map, the Kubernetes client and jobs, AIPerfJob admission validation, the deployment objects, and the runs index. | `aiperf-core`, `aiperf-results`, `aiperf-workloads`. |
| `aiperf-eval` (L4) | Agent evaluation: eval vocabulary and documents, source acquisition, the OCI registry client, capture, the Docker and Kubernetes providers, runs and their records, and reporting. | `aiperf-core`, `aiperf-results`, `aiperf-workloads`, `aiperf-engine`. |
| `aiperf` (L5) | The native command host and composition root: `profile` resolves and plans in the parent then self-spawns `--execute-v2`, plus the `eval`, `kube` and distributed role leaves. Its library target is declared in its package manifest. | `aiperf-core`, `aiperf-results`, `aiperf-workloads`, `aiperf-engine`, and optionally `aiperf-eval` and `aiperf-kube`. |
| `aiperf-macros` | The proc-macro build tool: `canonical_options!`, `register!` and the descriptor declarations. | nothing in the workspace. |
| `aiperf-mock-server` | The standalone mock inference server used by the end-to-end suites. | `aiperf-core`. |
| `aiperf-test-support` | Dev-only shared test helpers: isolation, scratch directories, the mock Hub, media and tracing capture. | nothing in the workspace. |

The engine crate's runtime module declares composition modules including
`application`, `registry`, `execute`, and transport/graph execution modules.
`aiperf_core::protocol::runner_v2` is a module of `aiperf-core`, not a separate
package. `aiperf-engine` owns controller and worker-group code above
runtime. Ground the complete current crate and module map in
[Module Organization](module-organization.md); runtime exposes no `engine` facade.

*`aiperf` is the only public product binary (the mock server is a separate test binary); `aiperf-core` owns the runner-v2 wire, and `aiperf-engine` composes execution and owns distributed roles.*

```mermaid
flowchart LR
    CLI["aiperf\nproduct binary: parent + private execution modes"]
    KUBE["aiperf-kube\noperator / cluster client"]
    EVAL["aiperf-eval\nagent evaluation"]
    DIST["Distributed execution\ncontroller / worker-group roles"]
    RT["Runtime composition\nvalidation, preparation, execution"]
    ENG["aiperf-engine\ncapture, request, endpoint control, readiness"]
    CORE["aiperf-core\nvocabulary, protocol::runner_v2, endpoints, transport, RNG"]
    RES["aiperf-results\nrecords, metrics, report, export"]
    WL["aiperf-workloads\nresolve, datasets, graph, scheduling"]
    MOCK["aiperf-mock-server\nstandalone test target"]

    CLI --> RT
    CLI --> DIST
    CLI --> EVAL
    CLI --> KUBE
    DIST --> RT
    RT --> ENG
    RT --> RES
    RT --> WL
    ENG --> RES
    ENG --> WL
    KUBE --> RES
    KUBE --> WL
    EVAL --> ENG
    EVAL --> RES
    EVAL --> WL
    RES --> CORE
    WL --> CORE
    MOCK --> CORE
```

---

## 3. End-to-end flow

1. `aiperf profile` runs in the native `aiperf` parent: it resolves Config v2 into a
   `BenchmarkRun`, plans, and wraps it in `aiperf-core::protocol::runner_v2::RunRequestV2`.
2. The parent self-spawns the exact executable with `--execute-v2` (the same binary also accepts
   `--validate-v2` for a static-validation-only request) and sends the request as one JSON line on stdin. stdout is the protocol channel;
   logs go to stderr.
3. The `aiperf` package's execute mode decodes the request with `decode_run_request_v2`, wraps it in
   an `EnvelopeV2`, and calls `Application::handle_v2` under `catch_unwind`.
4. The runtime `Coordinator` validates the run, selects the workload with `workload_kind`, checks
   the transport and workload with `AIPerfRegistry::validate_selection_for_run`, and prepares the
   sidecar inputs. A validation-only request stops here with a `RunValidationV2`.
5. `prepare_and_execute_native` runs the workload on a current-thread runtime with a `LocalSet`:
   scheduled runs drive phases through `ScheduledRuntime`, graph runs place the DAG across worker
   threads, and sidecars run at phase barriers.
6. `CoordinatorReportTransaction::commit_authoritative` writes `aiperf-v2.json`; `finish` runs the
   exporters.
7. The process writes exactly one terminal `RunTerminalV2` (or `RunValidationV2`) JSON line. A
   caught panic becomes a typed failure rather than a bare crash.
8. For distributed runs the `--execute-v2` process promotes itself to the controller role
   (`run_controller` in `execute_mode.rs`) and launches worker-group processes; see section 4.P.

*One request line in, one terminal line out; the report and exporter artifacts land in the artifact directory.*

```mermaid
sequenceDiagram
    participant P as aiperf profile (parent)
    participant X as aiperf --execute-v2
    participant C as Coordinator
    participant W as Native run
    participant D as Artifact dir
    P->>X: 1 RunRequestV2 (one JSON line, stdin)
    X->>C: 2 EnvelopeV2 via Application::handle_v2
    C->>C: 3 validate, workload_kind, validate_selection_for_run
    alt validation-only request
        C-->>X: RunValidationV2
    else execute
        C->>W: 4 prepare_and_execute_native
        W-->>C: 5 report and facts
        C->>D: 6 commit_authoritative writes aiperf-v2.json
        C->>D: 7 finish runs exporters
        C-->>X: RunTerminalV2
    end
    X-->>P: 8 one terminal JSON line (stdout)
```

---

## 4. Component reference

[Module Organization](module-organization.md) is the authoritative ownership map.

### A. Process boundary & protocol v2 (`aiperf --execute-v2`)

#### A.1 the `aiperf` package's main and execute-mode modules — stdio entry point
- The `aiperf` package's entry point installs **mimalloc** (its allocator module, statically linked,
  non-Windows) as the global allocator; the normal purge policy is kept and explicit `MIMALLOC_*`
  environment settings stay authoritative.
- Logging is initialized by `aiperf\_cli::logging`; an execution child logs to **stderr** (stdout is
  the protocol channel), and `AIPERF_LOG` overrides the level flags and propagates the resolved
  directive to the re-exec child.
- `execute_mode::is_execution_mode` intercepts the private argv modes before public command
  parsing: `--execute-v2` runs one direct run; `--validate-v2` runs side-effect-free static
  validation; `--worker-group` runs one worker group of a multi-worker-group run; and
  `--capabilities` serializes `execute_mode::capabilities_catalog()` to stdout as JSON and exits.
  An `--execute-v2` run whose `worker_group_count_for_run` is above 1 (or a cross-host launcher
  run) promotes this process to the **distributed controller** (`run_controller`); otherwise the
  normal single-process path runs.
- The child reads one bounded request from stdin (`MAX_EXECUTE_REQUEST_BYTES`), strict-decodes it
  with `decode_run_request_v2` into `RunRequestV2`, reconstructs an `EnvelopeV2 {protocol_version,
  operation, run}` around it with the operation chosen by argv, runs `Application::handle_v2`
  under `catch_unwind` (a panic becomes a typed v2 failure), and writes exactly one JSONL line via
  `write_json_line` (which also sets the process exit code; a failed stdout write exits 2).

#### A.2 the core crate's runner-v2 protocol module — the wire contract
- `PROTOCOL_V2 = 2` (`request.rs`). The stdin request is the closed `RunRequestV2 {protocol_version,
  run: aiperf_core::config::model::BenchmarkRun}` — `#[serde(deny_unknown_fields)]`, decoded by
  `decode_run_request_v2`. It carries **no operation field**: the operation comes from the argv
  mode. `aiperf_engine::runtime::application::EnvelopeV2 {protocol_version, operation:
  OperationV2::{Validate,Execute}, run}` is the child-side reconstruction around it.
- `BenchmarkRun` (the core crate's run configuration model) — `benchmark_id`, `artifact_dir`, `cfg:
  BenchmarkConfig`, `cli_command`, `label`, `random_seed`, `planned_replay_traces`, `sweep_id`,
  `trial`, `variation`, `variables`. The request codec also checks the direct-config required-field
  inventory against the `benchmark-run.schema.json` runner-v2 schema.
- The wire carries the strict `BenchmarkRun` directly. **Scheduled-vs-graph is decided** by
  `workload_kind(&cfg)` (in the core crate's workload-kind configuration model), in order: `cfg.agent` set →
  `agent`; `cfg.accuracy` set → `static_accuracy`; `cfg.dataset_streams` set → `shadow_replay`;
  any dataset format in the built-in graph-format set (`dag_jsonl`, `conditional_graph`,
  `weka_trace`, `dynamo_trace`, `aiperf_trace`, `tracelab`, `agent_recording`, `otel_genai`,
  `generated_agent`) →
  `graph`; else `scheduled`. The transport id comes from `cfg.transport`.
  `execution_input::factory_workload_input_resolved` / `factory_transport_input` project the run
  into the selected factory's config.
- Component ids are registry keys (`ComponentId`), so transport / workload / endpoint identities stay
  open while the outer contract stays strict. Factory-owned config stays `Box<RawValue>` until the
  selected factory decodes it (`EndpointProfilesSpecV2` in
  the core crate's endpoint profile validation, `SidecarSpecV2` in the workloads crate's execution input).
- Responses: `RunValidationV2 {protocol_version, event, benchmark_id, success, completeness:
  Static|Complete, deferred_checks, errors}` and the terminal `RunTerminalV2 {protocol_version, event,
  sequence, benchmark_id, outcome: RunOutcomeV2::{Succeeded,Failed,Cancelled}, success, report_path,
  summary_observation, stage: FailureStageV2, errors, diagnostic_artifacts, run_metadata}`.
  `DiagnosticV2 {code, message(redacted), path}`. The same module also owns the live `RunEventV2`
  stream, `ControlV2` control frames, and bounded framing (`MAX_CONTROL_FRAME_BYTES` 64 KiB,
  `MAX_EVENT_FRAME_BYTES` 1 MiB).

#### A.3 the engine crate's application and coordinator modules — frozen composition & the `handle()` pipeline
- `Application::stock(distribution_id)` is the runtime-only composition through
  `Application::new`: `BuiltinAIPerfRegistryFactory` (an `AIPerfRegistryFactory` in
  `extensions.rs`, registering `scheduled`, `graph`, `shadow_replay` under `streaming`, and the
  runtime transports), `native_execution_factories()`, and the three built-in input-adapter
  resolvers (`BuiltinRunnerGraphInputAdapterResolver`, `BuiltinRunnerDatasetInputAdapterResolver`,
  `BuiltinRunnerSidecarInputAdapterResolver`). The shipped `aiperf` composes through
  `Application::new` (`compose_stock_application` in `execute_mode.rs`) with the
  `aiperf::host` module's
  `NativeAIPerfRegistryFactory` (in the `aiperf` package's host accuracy glue), which layers the
  `static_accuracy` and `agent` workloads and the distributed hooks onto
  `BuiltinAIPerfRegistryFactory`.
- `Coordinator` holds the distribution id, the frozen `Arc<AIPerfRegistry>` product registry (which
  owns the transport and workload sub-registries), `ExecutionFactories`, and the three input
  resolvers. `handle()` runs the pipeline in §3, returning `ProcessResultV2 {response:
  ResponseV2::{Validation,Terminal}, exit_code}`.
- The coordinator-owned `CoordinatorReportTransaction` implements `PreparedRunTransaction` for
  the prepared operation: `commit_authoritative` classifies the run outcome, writes `aiperf-v2.json`
  via `finalize_and_write_native_report_json`, and invokes the one-shot `PreparedReportCommit`
  exactly once; `finish` then runs the post-report exporters (`aiperf_results::export::ExporterRegistry`); a failed
  primary-local exporter marks results partial and fails the run with `export_failed`, while other
  exporter failures are only logged. `AIPERF_EXPORT_SUBDIR` redirects native sink outputs to a separate subdirectory.

#### A.4 `aiperf_results::report::io::distribution_identity` / `aiperf_core::model::exchange::redact` (the results report-io module and the core exchange model)
- `current_distribution_id()` = `blake3:` + 64 hex of `DISTRIBUTION_ID_DOMAIN || executable_bytes`
  (reads `/proc/self/exe` on Linux — immune to post-launch path swap). Stamped into report provenance;
  the coordinator validates the `blake3:` + 64-lowercase-hex shape.
- `aiperf_core::model::exchange::redact::redact_diagnostic()` strips URL userinfo, Authorization/bearer/basic,
  API-key headers, and structured secret assignments before any diagnostic reaches stdout;
  idempotent. `aiperf_core::model::exchange::redact::redact_cli_command()` layers CLI secret options,
  `--extra-inputs` credentials, and sensitive query values over it for protocol-supplied
  commands, export metadata, and eval adapter diagnostics.

#### A.5 the engine crate's runtime registry module — independent transport and workload registries
- Extension seams: `TransportFactory` and `WorkloadFactory` (name-keyed sub-registries on the one
  `AIPerfRegistry`; `register_transport` / `register_workload` reject duplicate ids). Selection is
  validated per run: `AIPerfRegistry::validate_selection_for_run`
  resolves the workload factory (`validate`, then `requirements`), checks resource requirements,
  then validates the transport against those `WorkloadRequirements`, returning a
  `ValidatedRunnerSelection`. `validate_run` and `prepare_with_context` are dispatched to the
  workload factory, which resolves the transport's execution binding
  (`TransportFactory::native_execution` → `NativeTransportExecution`) by `transport_id`.
  Type-erased `ValidatedTransportConfig` / `ValidatedWorkloadConfig` carry each factory's startup
  value. `PreparedRunnerOperation::execute(transaction)` has **no `Send` bound** (owns
  `Rc`/`RefCell`).
- Descriptors (`aiperf_core::model::exchange::catalog`) carry capability facts: `TransportDescriptor {id,
  description, clock: ClockKind::{Real,Sim}, features, url_schemes}`; `WorkloadDescriptor {id,
  description}`. They feed the `--capabilities` catalog (`AIPerfRegistry::catalog`).
- Built-in transports: `http` (Real; features `endpoint_control_http, h1, h2c, http,
  response_streaming, tls, uds`), `grpc` (`grpc, h2, response_streaming, tls`; `grpc` feature),
  `websocket` (`websocket` feature), `sagemaker`, and `dry_run`. Built-in
  workloads: `scheduled`, `graph`, and `shadow_replay` (`streaming` feature) from `aiperf-engine`,
  plus `agent` and `static_accuracy` (HTTP only) registered by `aiperf`. Each workload validates its own transport-specific requirements during
  `validate_run`/preparation.
- `validate_endpoint_profiles_v2` strictly decodes each profile through the product
  `EndpointRegistry`, compiles per-model readiness, and resolves endpoint TLS material locally
  (no sockets, artifacts, or dataset loads). `RunContext` is the cheap-cloneable immutable per-run
  context (distribution id, product registry, `ExecutionFactories`, input resolvers, prepared
  sidecar inputs, endpoint profiles) shared by validation and preparation.

#### A.6 the engine crate's execution-factories module — replaceable placement, not a mode enum
`ExecutionFactories` bundles six object-safe factories as *values*: the base `http`
`RequestExecutorFactory`, the `graph` `GraphPlacementFactory`, a `trace_driver`
`TraceProgramDriverFactory`, the readiness plan (`OnlineReadinessPlanFactory`) and readiness
transport (`ReadinessTransportFactory`) factories, and `endpoint_control_http`
(`EndpointControlHttpProviderFactory`). A transport's own turn placement (the gRPC Tonic backend,
the `dry_run` leaf) lives in its `NativeTransportExecution` binding, not here.
`native_execution_factories()` installs the stock in-process implementations (the stock
trace-driver registry is frozen to `static_graph` and `recorded_replay`; an unregistered kind
fails closed); a custom
distribution can swap any of them (e.g. a remote/RPC executor) without touching the coordinator.

### B. Input resolution (direct `aiperf-workloads` modules)

Three resolver traits injected into the coordinator; all do the **sole** strict decode of their
input and are side-effect-free at validation time.

- `GraphInputAdapterResolver` (in the workloads crate's graph input module) — identity-only format lookup
  (`validate_identity`) then one strict decode in `load` compiling directly to a
  `PreparedRunnerGraphInput` whose `bundle` is an `aiperf_core::model::graph::input::GraphInputBundle`.
  `BuiltinRunnerGraphInputAdapterResolver` links nine adapters matching the shared graph-format
  inventory: `dag_jsonl`, `conditional_graph`, `weka_trace`, `dynamo_trace`, `aiperf_trace`,
  `tracelab`, `agent_recording`, `otel_genai`, `generated_agent`.
- `DatasetInputAdapterResolver` (in the workloads crate's dataset input module) — linear datasets:
  `synthetic`, `file`, `public` (`BuiltinRunnerDatasetInputAdapterResolver`). Owns the Config-v2
  dataset DTOs (`DistributionSpec::{Fixed, Normal, LogNormal, Multimodal, Empirical}`, synthetic
  media specs). Returns `PreparedDatasetInput`. `DatasetInputContext` carries
  `trace_prompt_storage` (an `Arc<dyn TracePromptStoragePolicy>` from `aiperf_workloads::dataset::compose`;
  the runtime sets `MaterializedTracePromptStorage`, which keeps generated prompt material for every
  trace row, while `HashIdentityTracePromptStorage` keeps generated prompts only for rows with no
  source hash ids) and the synthetic-media generator factory.
- `SidecarInputAdapterResolver` (the core crate's sidecar-input protocol module, consumed in runtime as
  `crate::sidecar_input`) — five sidecars (`content_server`, `gpu_telemetry`, `live_streaming`,
  `network_latency`, `server_metrics`) strict-decoded by
  `BuiltinRunnerSidecarInputAdapterResolver` into a type-erased `PreparedSidecarInputs` store;
  runtime resource preparation (sockets, subprocess) is a separate later seam.

### C. Execution paths (direct `aiperf-engine` modules)

The native driver lives in the engine crate's runtime execute module (`entrypoints.rs` holds the drivers);
the plan types live in the engine crate's phase execution plan module. It lowers a protocol-neutral `CanonicalWorkloadPlan`
(`CanonicalEndpointPlan`, `CanonicalDatasetPlan::{PreparedLinear, StaticAccuracy, Graph,
Agent}`, `CanonicalSidecarPlan`) and runs `prepare_and_execute_native` on a
`current_thread` Tokio runtime + `LocalSet`: validate graph input and preflight recorded-agent
Docker environments → prepare static accuracy + sidecar resources → SigV4 credential preflight →
**endpoint readiness wait** → `execute_native`, which branches graph
(`run_graph_phases`; a Hermès/EXO request-only replay is a graph bundle that additionally writes
the `request-replay/*.jsonl` artifacts) and scheduled.

- **`online_execution.rs`** — the built-in workload factories (`ScheduledWorkloadFactoryV2`,
  `GraphWorkloadFactoryV2`, `StaticAccuracyWorkloadFactoryV2`, `AgentWorkloadFactoryV2`) and
  `HttpNativeExecution`, the HTTP `NativeTransportExecution` binding. `prepare_with_context`
  validates, builds readiness, and lowers to a `CanonicalWorkloadPlan` executed on the
  **real clock** with the transport sink and `NativeMetricsObserver`. Owns the
  tokenizer-acquisition seam (`OnlineTokenizerSourceResolver`: `NativeOnlineTokenizerSourceResolver`
  — HF-commit fetch with a blake3-keyed cache — or `HfHubOnlineTokenizerSourceResolver`;
  `trust_remote_code` never executes repository code, failing closed when no parseable vocab
  exists; env `AIPERF_CACHE_DIR`, `HF_ENDPOINT`, `HF_TOKEN`). `lower_scheduled` is the scheduled
  workload's lowering step.
- **`grpc_execution.rs` / `grpc_turn_execution.rs`** (the engine crate's request module) — the native `grpc` transport
  (`GrpcNativeExecution`, `GrpcExecutionFactory`); requires `grpc://`/`grpcs://` URLs, rejects
  enabled gpu/server-metrics/network-latency sidecar policies (`validate_grpc_run`), and reuses the
  same `RequestExecutorFactory`/`ExecutionBackendConfig` placement seam as HTTP.
- **`turn_execution.rs`** (the engine crate's request module) — transport-neutral turn *placement* below one logical `TurnDispatcher`:
  `build_native` picks a single co-located sink on the coordinator reactor (`workers==1`) or a
  `ThreadPerCoreExecutor` (one `current_thread` runtime + sink per OS thread, unbounded mpsc
  command channels, `WorkerMessage::{Configure, Command, CancellableGrpc, Credit, CloseSession, Drain}`
  control protocol, per-worker record concatenation at drain).
- **`graph/execution.rs` / `graph/phase_runtime.rs`** (the engine crate's graph module) — worker-local whole-trace execution behind
  the `GraphPlacementFactory` seam, and the **backend-neutral** graph phase orchestration
  (`run_graph_phases`) used by online execution. Workers emit
  `GraphExecutionEvent::{NodeIssued, TraceSupplement, FirstToken, Record, TraceComplete,
  BranchTally}` into the phase's `GraphPhaseProgress`. The phase's decision state is
  `aiperf_workloads::graph::phase` (`plan`, `pressure`, `resume`, `loop_replay`); this module
  binds it to placement, worker tasks and report drain.
- **Side channels & live streaming** — the native run-owned OTLP service
  consumes live record and phase projections through a bounded, best-effort
  lane. MLflow has a native run-owned
  live service, and its post-report exporter reuses that same run.
  `network_latency.rs`,
  `gpu_telemetry.rs`, and `server_metrics.rs` (in the engine crate's capture module) provide
  `ScheduledPhaseSidecar`s barrier-synchronized to phases.

### D. HTTP transport (the engine crate's HTTP transports module and the core crate)

- **`TransportSink`** (`transport/http/sink.rs`) — the online sink over the hyper client + `Clock`; `!Send`,
  `Rc`-based. The transport-neutral `Request` (the core crate's request-execution dispatch module,
  implements `Dispatchable`) carries an optional `RequestBody` — one of `Wire(Bytes)` (byte-exact
  fast path), `Views`, `Plan` (store-free field program), `WebSocket`, or `Value` (accuracy) — so
  the forms are mutually exclusive by construction. Maps observer callbacks
  to hyper streaming + SSE parsing: `on_admit` at dispatch, TTFT released only on a *meaningful*
  token (the endpoint descriptor must `produces_tokens` and the parsed response must carry token
  output, so role-only/usage-only/finish-only/`[DONE]` frames do not
  release), `on_classified_token` per non-empty delta (Output, Reasoning, or
  Mixed), terminal classification, `on_usage`, then a k6-style `RequestTrace`
  (`aiperf_core::model::exchange::measure`). Implements the `Dispatcher`, `RequestExecutor`, `TurnDispatcher`
  and `WorkerSink` seams.
- **`http/sink/endpoint_dispatch.rs`** — endpoint-aware dispatch: endpoint adapters own decode
  semantics, `aiperf-engine` (its endpoint-binding transports module) owns URL/body/lifecycle via
  `HttpEndpointBinding`; absorbs usage fields (incl. Anthropic cache aliases), classifies tokens,
  reconstructs the assistant turn.
- **The core crate's HTTP wire transport module** (`client/`, `transport/`, `sse/`) — is entirely Clock-driven;
  the runtime and `aiperf-engine` import it directly. `HttpTransport` (`transport/http_transport.rs`) facade →
  `HttpClient` (`client/http_client.rs`) request path (origin-form URI + explicit
  Host so h1 and h2c both work; per-chunk body-size enforcement).
  `client/connection.rs` does DNS→TCP(+socketopts)→optional TLS/ALPN→httpN, every phase timestamped;
  **`SendCompletion`/`TimedBody`** capture the true send-complete instant so post-send
  cancellation (HTTP **499**) is anchored to send completion, immune to executor lag. **UDS**
  path (`#[cfg(unix)]`, over `UnixStream`; HTTP/1.1 by default, HTTP/2 only with explicit `Http2PriorKnowledge`). TLS via rustls/aws-lc-rs; `ssl_verify=false`
  disables only chain/hostname (signatures still verified). `client/pool.rs` — per-origin H1 idle pool +
  sticky sessions + shared H2 multiplex, RAII `ConnectionLease` (`mark_reusable` only after a
  fully-drained response), `ConnectionReuseStrategy::{Pooled, Never, StickyUserSessions}` (`aiperf_core::model::exchange::measure`).
  The core crate's transport-SDK resolver module — Clock-injected caching DNS. `sse/reader.rs` —
  incremental SSE parser with a
  3-byte cross-chunk back-scan and multibyte-safe UTF-8 (decode only complete lines). Benchmark
  traffic stays direct unless `endpoint.proxy`/`endpoint.proxy_from_env` opts in (`ClientConfig::proxy`,
  the core crate's transport-SDK proxy module).
- **`ClientConfig`** knobs: `connect/request/total_timeout_ns` (one absolute deadline that can't
  restart), `max_response_body_bytes`, `ssl_verify` (default true), `prepared_tls`,
  `http_version` (`Http1Only` default, ALPN `http/1.1` only; `Http2PriorKnowledge`),
  `keepalive_ns` (300 s),
  `max_connections_per_origin` (2500), `use_dns_cache`, `dns_cache_ttl_ns`, `uds_path`, `proxy`,
  connect-retry (`max_connect_retries`/`connect_retry_backoff_ns`, both off by default) and
  `read_idle_timeout_ns`/`head_idle_timeout_ns` knobs. Defined in
  the core crate's HTTP wire transport defaults.

### E. gRPC transport (the engine crate's gRPC transports and wire modules, `aiperf-core::grpc_protocols`)

- **`GrpcTransportSink`** (`transport/grpc/sink.rs`) — protocol-v2-only scheduled sink over Tonic + `Clock`;
  accepts only worker-local prepared endpoints; produces the **same** observer callbacks and a
  `RequestTrace` so downstream metrics don't branch on transport.
- **`GrpcTransport`** (the engine crate's gRPC wire transport module) — Clock-injected Tonic; all four call
  shapes (unary, server-streaming, client-streaming, bidi) over an identity `RawBytesCodec`; per-authority pooled
  / sticky / fresh channels; a `DeadlineKind::{ChannelReady, Cancellation, Total}` model races
  the RPC against `clock.sleep`; gRPC status → HTTP-equivalent mapping (Cancelled→499,
  DeadlineExceeded→504, …).
- **Bindings** — gRPC is an endpoint-owned capability: a `PreparedEndpoint` that
  `supports_grpc_operation` lowers a request via `prepare_grpc_operation` into a
  `PreparedGrpcOperation` (the core crate's endpoint registry), with
  `GrpcResponseSequence` decoding response frames; wire-neutral request/frame types live in
  the core crate's gRPC protocols module. **KServe** OIP v2 (`kserve_v2_*`: embeddings/images/infer/rankings/vlm)
  with a checked-in Prost mirror of the Open Inference Protocol proto
  (the core crate's gRPC protocols module, `kserve` feature, no build-time `protoc`) and canonical-JSON↔protobuf codec
  (`endpoints/src/kserve/grpc_codec.rs`). **Riva** — `riva_*` endpoints (ASR unary+bidi, TTS
  unary+server-stream, NLP) over checked-in Prost messages (the core crate's gRPC protocols module, `riva` feature).
  SGLang runtime-v1 and vLLM gRPC generate endpoints use the core crate's gRPC protocols module (`sglang`, `vllm` features).
- `GrpcClientConfig`: `max_receive/send_message_size` (256 MiB), `channel_ready_timeout_ns`
  (30 s), `total_timeout_ns`, `trace_chunks`.

### F. Endpoints (the core crate's endpoints module)

Owns request-body construction and response/usage parsing per provider dialect; transport is out
of scope; **auth headers are a dialect property**.

- Two adapter contracts coexist: the `Endpoint` trait (v1, `endpoints.rs`) and the open-registry
  `EndpointFactory` → `PreparedEndpoint` path (v2). The allocation-free formatter seam is
  `PreparedEndpointBehavior::format_prepared_payload(&PreparedRequest, &RawEndpointConfig) ->
  BodyPlan` — note it returns a **`BodyPlan`** (from `aiperf_core::segment_store::body_plan`), so
  the dataset materializer splices pre-serialized message wires without re-serializing.
- Built-in dialects: `chat`, `completions`, `responses`, Anthropic `messages` (x-api-key +
  anthropic-version, cache-usage reconciliation), `embeddings`/`chat_embeddings`, NIM
  embeddings, three ranking flavors (`Nim`/`Cohere`/`HfTei`), HF `generate`, image
  generation/edit (multipart), video generation, image retrieval, Solido RAG, token-native
  `vllm_generate` (`requires_raw_token_ids`, non-precomputable body), the flexible `raw` and
  minijinja `template` endpoints (JMESPath response selectors), Ollama (`ollama_chat`/
  `ollama_generate`/`ollama_embed*`), SGLang (`sglang_generate`, `sglang_runtime_v1_*`), `realtime`
  and `audio_transcription`, `vllm_grpc_generate`, 9 KServe + 9 Riva open-registry
  factories.
- `EndpointDescriptor` carries static capability facts (`produces_tokens`, `tokenizes_input`,
  `requires_raw_token_ids`, `requires_form_data/polling/inline_media`, input/output `Modality`).
  `RawEndpointConfig` (identity-free authored policy) → `EffectiveEndpointConfig` (validated,
  bound to one factory, only the frozen registry constructs it). `EndpointKey` +
  `PreparedEndpointTable` keep string lookup off the request path.
- Extraction: `extract_inputs` (`extraction.rs`, crate-private) single-pass walk counts image/audio/video parts, collects text +
  pretokenised counts; `UsageView` (the core crate's exchange model) normalizes disjoint provider usage (Anthropic/Bedrock cache
  fields, Gemini/Cohere envelopes, nested detail objects); `chat_chunk` is the typed OpenAI SSE
  codec.

### G. Dataset pipeline (the workloads crate's dataset modules and the core crate's segment store)

The linear `load → compose → store → sample → materialize` path.

- **Content-addressed segment store** (the core crate's `segment` and `layered` segment-store modules):
  `LayeredSegmentStore`/`LayeredSegmentBuilder`
  behind the `SegmentStore` trait over parentless sealed chunks; dense `Handle` references (defined in `aiperf_core::model::exchange::endpoint`) with
  `ContentId` as the on-demand BLAKE3 content identity; each node carries borrowed
  `ContentMetadata` whose `ContentKind` is one of `{Message, Text, Raw, TokenIds, Media,
  TraceHashIds}` (role and authoritative token IDs ride the metadata, so identical text under
  different roles stays distinct).
- **Model** (`model.rs`): `Conversation`/`Turn` hold only dense `Handle`s so sharing a `Dataset`
  across worker threads shares payload bytes. `Turn::dispatch_body` encodes precedence: raw →
  token-ids → messages. Four `ConversationContextMode`s (deltas/message-array × with/without
  responses); DAG fields for the graph path.
- **`Dataset`** (`runtime_dataset.rs`): `Arc<[Conversation]>` + `Arc<dyn SegmentStore>` + the compiled
  request-program table. After composition, `Dataset::lower_programs` compiles resident requests
  and authored exports against their endpoint bindings — each selected endpoint's
  `PreparedEndpoint::compile_body_program` returns its `PreparedBodyCompilation`: exact message
  wires plus a reusable envelope under the endpoint-owned `MessageProgramPolicy`
  (Chat/Responses/Messages), a complete `Envelope` for non-message shapes, or the live-formatter
  `Dispatch` fallback — so dispatch reuses compiled bodies without re-serialization. Full DAG validation (lineage, branch/spawn/fork rules, cycles).
- **Loaders** (the workloads crate's dataset-loaders module): `simple` (single/multi-turn JSONL), `synthetic` (paired ISL/OSL,
  prefix pools, multimodal, token-native), `trace` (Mooncake/Bailian/BurstGPT/SageMaker),
  `random_pool`, `raw_payload`. Public/HF/ASR/Baseten/Exgentic formats live in sibling crates:
  `dataset-public-formats` (Accuracy/ShareGPT/HF/…, remote HF fetch), `dataset-huggingface`,
  `dataset-asr`, `dataset-baseten`, `dataset-exgentic`. `DatasetLoader` + `Composer` paired via
  `DatasetFormatRegistration` in a `LoaderRegistry` (explicit lookup + structural auto-detect).
- **Media** (the workloads crate's dataset-synthesis generator modules): `SyntheticMediaGenerator` (image/audio/video) +
  a separate `SyntheticMediaPublisher` delivery seam (the workloads crate's synthetic media module;
  default inline data-URI, content-server URL otherwise). FFmpeg used
  for MP3/MP4/WebM.
- **Tokenizers** (the core crate's tokenizers module): `TiktokenTokenizer` (o200k/harmony/cl100k/…),
  `HuggingFaceTokenizer` (local `tokenizer.json` + chat template).

### H. RNG substrate (the core crate's RNG module)

Hash-derived, **order-independent** randomness: a component names its stream and the stream
depends only on `(root_seed, identifier)` via BLAKE3 seed algebra → `rand_pcg::Pcg64`.

- `RngRoot::derive(identifier) -> RustRandomGenerator`, `derive_seed` (`Option<u64>`; `None` for a
  seedless root) = first 8 bytes of BLAKE3 of `"{root}:{identifier}"`; hierarchical `derive_root`/`derive_indexed_root`;
  `derive_variation_seed`. Adding a consumer cannot perturb existing streams.
- `RandomGenerator` (trait, `random_generator.rs`; `RustRandomGenerator` in `generator.rs` is the
  Pcg64 implementation) — Python-compatible sampling (choice/choices/sample/shuffle/expovariate/
  gammavariate/normal…). `HashIdRandomGenerator` reseeds per `(trace_id, hash_id)` for
  order-independent parallel trace synthesis. `dist.rs` distribution samplers (`SamplingRng`,
  `DistributionSampler`, `SequenceSampler`, `SequenceLengthDistribution`). `namespace.rs` — 47
  canonical dotted stream names, asserted sorted/unique/collision-free.
- `aiperf-core::rng` owns both algorithms: `AIPERF_RNG_BACKEND=python` (the default) selects its
  native CPython/NumPy-compatible stream, while `rust` selects its BLAKE3+Pcg64 stream.

### I. Timing & scheduling (the workloads crate's scheduling and timing modules)

- **`ScheduledRuntime`** (the workloads crate's scheduled-scheduling module) — the policy-neutral bridge from a `Workload` schedule
  generator to a `TurnDispatcher`. `issue_turn_internal` synchronously mutates counters/URL/
  cancel/metadata then spawns the dispatch task (races dispatch against a cancellation latch,
  records TTFT/terminal/native response, runs the workload continuation callback). Seams:
  `TurnDispatcher` (transport-neutral backend), `Workload`, `IssuanceGate` (adaptive admission),
  `TurnRecordProcessor` (`aiperf-core::model::exchange`), `TurnLifecycleObserver`.
- **Arrivals** (the workloads crate's adaptive intervals module): `IntervalGenerator` trait with `set_rate`
  (mid-run ramp); `ArrivalPattern::{Constant, Poisson, Gamma, ConcurrencyBurst}` (declared in
  `aiperf-core::protocol`) maps onto the `Constant`/`Poisson`/`GammaProcess`/`ConcurrencyBurst`
  generators from a seeded RNG, integer-ns intervals.
- **Admission** (the workloads crate's adaptive slots module): `SlotPool` dynamic-capacity semaphore with **debt-drain**
  (a limit decrease records shortfall as debt so `effective_slots = available − debt`); RAII
  `SlotGuard`. "Prefill released on first token" is a caller policy (drop the guard at TTFT).
- **Stop bounds** (the workloads crate's timing stop module): ordered `StopChecker` chain `[Lifecycle,
  DagLifecycle, RequestCount, SessionCount, Duration]` (the last three only when configured),
  first-no wins.
- **Ramps** (the workloads crate's timing ramping module): the `RampStrategy` trait with concrete `LinearRamp` /
  `ExponentialRamp` / `PoissonRamp` impls, driven by `RampDriver` over an injected `Clock`; forces
  exact target on completion.
- **Cancellation** (the workloads crate's timing cancellation module): `BernoulliFixedDelay` — one Bernoulli draw per
  request at issuance, fixed post-send delay; warmup returns before drawing RNG so the profiling
  stream is reproducible.
- **Phase state machine** (the workloads crate's timing phase module): `PhaseKind::{Warmup, Profiling}`,
  `GracePeriod::{Disabled, Finite, Infinite}`, `PhaseState::{Created, Started, SendingComplete,
  Complete}`, `PhaseCompletionReason::{Completed, GraceTimeout, Cancelled, ForceCompleted,
  Failed}`. `ClockPhaseRunner` drives the escalation ordering **configure → setup → start →
  progress → ramps → issuance → sending-timeout/freeze → grace → cancel-inflight → bounded drain → force
  completion**. `ClockPhaseOrchestrator` enforces warmup-before-profiling ordering and seamless
  phase overlap; SIGINT/SIGTERM run-level cancellation is armed by the runtime phase driver
  (`phase_runtime.rs`). The "AIPerf System is PROFILING" banner is a log line emitted from there.
- **Workloads**: `RequestRateWorkload` (one turn per tick, **continuation-FIFO priority** over
  new sessions, nonblocking new-session admission), `UserCentricWorkload` (open-loop per-user
  pacing with steady-state seeding + adaptive user pool), `FixedScheduleWorkload` (absolute
  timestamp trace replay, ignores stop bounds), `SingleTurnDatasetWorkload`. Multi-turn
  continuations resolve through the `ConversationSource` seam (in the workloads crate). Request
  bodies are materialized from `body_plan` types owned by `aiperf-core::segment_store` by concatenating
  pre-serialized segment bytes (zero content re-serialize). `OnFailure::{Continue (scheduled
  default), Abort (graph default)}` lives in `aiperf-core::config` (`failure.rs`).

### J. Graph engine (the workloads crate, the core crate's graph model, and the per-format graph-trace compilers)

A thread-per-core async-dataflow engine for recorded traces / authored DAGs.

- **Model**: a `GraphRecord` is a DAG of `ExecutableGraphNode`s (`Llm(LlmNode)` inference nodes and
  `Tool(ToolNode)` observation producers) connected by `StaticEdge`s over named
  channels (`ChannelType::{Text, Messages}`, `ReducerName::{Overwrite, AddMessages}`). Edges
  carry four firing-gate delays (after-predecessor-completion, min-start, after-predecessor-
  start, after-predecessor-first-token). `GraphTracePlan` (graph + trace + arrival offset) is the
  **whole-trace placement unit** — node turns never cross a worker boundary.
- **Lowering**: authored `dag_jsonl` (the workloads crate's graph DAG source) → `GraphBuilder` in
  the workloads crate's graph lowering module (FORK/SPAWN/SPAWN_JOIN → nodes/edges/channels); recorded traces → the
  shared **LCP-trie lowerer** (the workloads crate's recorded-trace trie module): content-parent trie
  (linear-time longest-common-prefix), idle-warp (compress idle gaps, never active intervals),
  interval-order fan-in with async-ancestor exclusion, start-anchors + first-token delays,
  block-role planning, cache-keyed prompt emission. All content interned into a blake3 segment
  pool.
- **Recorded adapters** (`graph-weka-trace`, `graph-dynamo-trace`, `graph-aiperf-trace`): **WEKA** (recursive JSON, heuristic message boundaries,
  honors `max_osl`), **Dynamo** (JSONL sessions→chains→trees, virtual negative hashes for
  non-replay turns, ignores `max_osl`, subagent depth guard), **aiperf_trace** (strict
  `aiperf.trace.v1` with **ground-truth** `explicit_tags`/`block_lens`). Content synthesized from
  the deterministic coding corpus, the Shakespeare (`sonnet`) corpus, or tokenizer-driven random
  tokens (`PromptCorpus::{Coding, Sonnet, Random}`) under hash-scoped seeds (byte-exact CPython
  MT19937 windows for the Python RNG backend, BLAKE3-derived draws for the Rust backend).
- **Execution**: `TraceExecutor<M>` per trace fires each node — `await_inputs` on the
  `VersionedChannelStore` fan-in gate → snapshot splice channels + materialize prompt (pinned at
  the ready boundary) → firing-gate delay → `NodeDispatchPolicy` admission → `GraphSink::dispatch` → publish reply to
  the output channel (reducer) → schedule successors. Runtime is `current_thread` + `LocalSet`,
  `Rc`/`RefCell`, `spawn_local`; parallelism = many traces across threads via
  `ThreadPerCoreTracePlacement`.
- **Policy seams** (the workloads crate's graph policy and graph workload modules): `NodeDispatchPolicy`
  (Noop/RequestLimit/PrefillSlot/Cancellation/StopCondition/RequestBudget/Composite), `NodeFailurePolicy` (Resilient/AbortTrace), `RunFailurePolicy`
  (Continue/FailFast), `GraphTraceSource` (Vec/Cycling/**Partitioned** for distributed),
  `GraphArrivalPolicy` (Immediate/Scheduled/Interval), `TraceAdmissionPolicy`, `GraphStopPolicy`.
  Live transport goes through the runtime's prepared-endpoint `GraphEndpointRuntime` seam
  (`EngineGraphSink`, and `StreamingGraphEndpointSink` for streaming graph dispatch), which feeds a
  `RequestObserver`. The core crate's graph validation model runs the structural/fireability-fixpoint checks and
  the workloads crate's graph validation module appends scheduler/channel readiness (`static_readiness.rs`) deadlock
  diagnostics; the Sim dry-run is the backstop.

### K. Metrics core (the results crate) and direct runtime consumers

- **Catalog** (`catalog.rs`): a declarative `MetricSpec` table (`MetricTagId` names,
  units/flags/groups/dependencies), `MetricType::{Record, Aggregate, Derived}`, validated for
  uniqueness, dependency tiering, and acyclicity (toposort). Pinned at **186** rows (`MetricTagId::COUNT`; the
  catalog test asserts the count and a fingerprint).
- **Storage** (`store.rs`): NaN-sparse columnar `ColumnStore` aligned by **absolute request
  index**; `NumericColumn` (NaN = absence), `RaggedSeries` (CSR list backend for ICL),
  `CategoryInterner`. Worker merge (`append_store`) re-interns categoricals once per unique value.
- **Ingest** (`observer.rs` + `ingest.rs`; runtime imports the owning observer module directly):
  `NativeMetricsObserver` implements `RequestObserver`,
  joins UUID-addressed events into a `RecordIngest` row (`RequestTrace`/frame `Trace`, `TokenCounts`,
  `UsageMetrics`, dimensions), addressed by absolute slot. Finalizer is runtime-neutral
  (moveable to a reduction worker). `ObserverTee` fans one event stream to multiple observers
  (e.g. the adaptive sampler).
- **Accumulation & derivation** (`accumulator.rs`): per-record TTFT/ITL/TPOT/e2e/throughput
  (ITL = `(latency − ttft)/decode tokens after the first content chunk`, falling back to `osl − 1`; endpoint `usage.completion_tokens` is authoritative over
  the locally tokenized OSL only when `use_server_token_count` is enabled (default false); by default the client token counts drive the metrics and usage feeds only the `usage_*` metrics and the discrepancy check); SLO goodput; usage-diff and OSL-mismatch checks; then derived scalars
  in topo order (RequestThroughput, OutputTokenThroughput, Goodput, …). Rayon-parallel above
  4096 rows.
- **Sweep-lines** (`sweepline/`): right-continuous step functions with end-before-start
  tie-break; concurrency / decode & prefill throughput / tokens-in-flight curves (ICL-aware),
  duration-weighted effective vs active stats.
- **Phase windows** (`window.rs`): `ExportContext {start_ns, end_ns, phase, phase_index}` (all optional) where **phase is
  authoritative over wall-clock bounds**; timeslicing over half-open `[start, end)` windows.

### L. Reporting & export (the core crate's metrics report model, the engine crate's runtime report module, and the results crate's exporters)

- **Reporter** (the core crate's metrics report model): the `Reporter` trait → `NativeReport`
  (`schema_version = "2.0"`) with `run` (provenance + facts), `summary`, `metrics` (distribution/
  scalar/counter/histogram entries with labeled per-model/endpoint series + timeslices),
  `server_metrics`, `accuracy`, `errors`, plus optional sections (warmup metrics, steady state,
  streaming, branch stats, diagnostics). Numeric value slots are `ReportValue`
  (`aiperf_core::model::report::report_output`): `Finite` is a finite measurement,
  `NonFinite` is a present non-finite measurement (reserved for error-adjusted
  tails), and `Absent` is a required slot with no measurement. An optional `None`
  omits its key; a required `Absent` or present `NonFinite` retains its key with
  JSON null. Non-finite floats are never emitted as JSON numbers.
- **Persistence** (the engine crate's runtime report module, invoked from the engine `coordinator.rs`):
  `finalize_and_write_native_report_json` joins coordinator provenance + pair facts and does the
  sole atomic write (synced temp file + no-replace hard link, in `aiperf_results::report::io::report`), refusing to overwrite an existing authoritative report.
- **Export plane** (the results crate; the `Exporter` trait lives in `aiperf-results::report::model`): `Exporter`
  (`name`, `enabled(&ExportConfig)`, `export`, `announced_files`, failure policy), an
  `ExporterRegistry` ordering **local-file writers before network uploaders**, run isolated
  per exporter (failures are logged and never abort sibling sinks; primary-local failures affect
  the terminal run status, advisory network ones are diagnostic-only). Concrete exporters:
  `GenaiPerfV1` (aiperf-v1 JSON+CSV), `ConsoleTxt`
  (fixed-width, reproduces Rich box geometry), `Timeslice`, `AccuracyCsv`, `AccuracyJsonl`, `ServerMetrics`
  (JSON/CSV), `Parquet` (arrow-rs; `aiperf-results::export::parquet`), `Mlflow` (REST or file store;
  `aiperf-results::export::mlflow`), and `Wandb` (offline `.wandb` datastore framing or native online
  upload; `aiperf-results::export::wandb`). Live OTLP is a run-owned native service
  rather than a post-report exporter. MLflow finalization reuses the native
  live run when enabled.

### M. Adaptive scale (the workloads crate's adaptive module and its scheduling adaptive and actuator modules)

Object-safe seam in `aiperf-workloads::adaptive`: `ControlActuator` (the load knob), `SlaEvaluator`,
`StepPolicy`, `Controller`, `WindowSampler`; `aiperf-engine` owns the `ActuatorRegistry` that builds
the actuator for the selected variable. Four live actuators — session concurrency, prefill concurrency, request rate
(verifies the interval generator honored the rate), users. `AdaptiveControlVariable::{Concurrency,
PrefillConcurrency, RequestRate, Users}` selects the actuator. The `RampUntilFailController`
monotonically ramps the knob (**Discover**) by SLA-margin-scaled or fixed-percent steps each
assessment window until an SLA breach, then steps back to the last-passing boundary and holds
(**Sustain**) for a duration with one recovery step-down (a passing window re-arms it); the
"knee" is the conservative boundary value. Terminal `Completed`/`Incomplete`/`Failed`. Schema-v2 JSONL event +
summary artifacts (`adaptive_scale_events.jsonl`, `adaptive_scale_summary.json`). Same futures
online and offline (everything behind `Clock` + `ControlActuator`).

### N. Accuracy (the engine crate's capture-side accuracy module, the workloads crate's accuracy benchmarks and dataset modules, and the results crate's accuracy graders)

Rust owns scheduling/IO/timing/metrics. The default evaluator is the in-process `NativeEvaluator`
(the engine crate's native accuracy capture module): the `aiperf-workloads` package's `accuracy::benchmarks` module builds problems/prompts, its `accuracy::dataset` module
acquires Hugging Face data without Python, and `aiperf-results::accuracy::graders` grades. The closed `GraderEngine`
choice is `native` (default; every output surface carries a "not comparable with Python AIPerf" label) or `python`
(explicit opt-in: vendored Python AIPerf graders in a supervised private `grade/v1` process pool, with
`code_execution` kept on the native-isolated route). An optional long-lived **Python/Lighteval
worker** (`PythonEvaluator`) owns dataset prep, prompts, and grading over a versioned JSONL stdio
protocol (`EVALUATOR_PROTOCOL_VERSION = 1`). That worker is env-hardened (`env_clear()` + curated
allowlist so host secrets never reach the third-party evaluator) and identity-validated
(worker/python versions, worker source sha256, dependency-lock sha256 or container digest, required
capabilities). Data-hiding is enforced by `deny_unknown_fields` — hidden fields
(`ground_truth`, `private_tests`) are rejected on the wire. Problems flow through the **ordinary**
online scheduler/transport/observer (accuracy is *not* a dispatch workload); captures are graded
in batches, joined by `AccuracyAccumulator` + `AccuracyResultsAnalyzer` (both in
`aiperf-core::model::metrics`: Wilson CI, accuracy-at-load, correct-answers-per-kWh from the telemetry
sidecar's injected energy metric).

### O. Side-channel telemetry (the results crate's GPU-telemetry and server-metrics modules and the engine crate's network-latency capture and content-server modules)

Sources and decoders/parsers are Clock-injected traits (`GpuTelemetrySource`, `ServerMetricsSource`,
`NetworkLatencyProbe`, `GpuTelemetryDecoder`, `MetricsTextParser`); GPU and server metrics feed the
shared `SidecarMetric` series (`aiperf-core::model::metrics`) into the native report. Continuous scrapes dedup identical bodies → gauge distributions;
boundary scrapes bypass dedup → exact reset-clamped counter/histogram deltas.

- **`gpu-telemetry`** — DCGM-first `GpuTelemetrySource` (`DcgmTelemetrySource`, HTTP), feature-gated
  native NVML (`nvml`) or AMD SMI (`amdsmi`);
  `DcgmPrometheusDecoder` applies exact per-field scaling (`DCGM_METRICS` table); per-GPU series;
  energy/power/efficiency joins (`TotalGpuEnergy`, `OutputTokensPerJoule`, `EnergyPerUser`).
- **`network-latency`** — fresh-TCP-connect RTT calibration (`TcpConnectProbe`; DNS resolved once,
  falling back to per-connect resolution), per-target population stats + a flat run-level mean, nonfatal structured failures.
- **`server-metrics`** — Prometheus/OpenMetrics parser (rejects JSON, one-shot fallback paths,
  auto-disables after a terminal error), classic + estimated histogram percentiles, a `VllmSglangMetricAtlas` deriving
  prefix-cache hit rate / KV usage / queue depth / token throughput from exact boundary deltas,
  bounded-cache unit inference (`aiperf_core::model::report::export_sdk`). JSON/CSV/parquet artifacts are written by
  `aiperf-results::export`/`aiperf-results::export::parquet`.
- **`content-server`** — an Axum server (Config v2 `content_server` section: `enabled`, `host`,
  `port`, `content_dir`, `max_tracked_records`; URLs are published only when `content_dir` is set)
  that turns generated images/videos into stable HTTP URLs (audio stays inline);
  canonicalizes and root-confines each request, then streams the exact held regular file through
  no-follow descriptor-relative root/intermediate directory opens and a no-follow leaf
  regular-file open. Directory custody needs traversal and,
  on Windows, attribute-read/synchronization access; it does not need directory list or
  child-create/write permission on Linux/Android (`O_PATH`) or Apple (`O_SEARCH`) targets, while
  other Unix targets still require directory read permission. GET/HEAD, ranges,
  conditional responses, and per-request lifecycle tracking are preserved;
  `ContentServerMediaPublisher` implements the `SyntheticMediaPublisher` seam (non-primary worker
  groups use `ReferenceOnlyMediaPublisher`).

### P. Distributed multi-process mode (the engine crate's distributed module and kernel distributed-hooks and worker-group-launcher modules, and the core crate's distributed model)

`--worker-groups N` (or `runtime.worker_groups: N`) makes the launched `aiperf` a **controller**
that launches N `aiperf --worker-group` children (`LocalLauncher`; `K8sLauncher`/`SlurmLauncher`
for pre-existing cross-host worker groups, selected by `AIPERF_DISTRIBUTED_LAUNCHER`) over a budget
partition and merges their records into one report. Five seams (`aiperf_engine::distributed`; partition, issuance, and
heartbeat are owned by `aiperf-core::model::distributed`); the single process is a worker group of one
(`ModuloWorkerGroupPartition::direct()`, `DirectIssuanceAuthority`, `DirectRecordsShard`):

- **Partition** (`ModuloWorkerGroupPartition`) — worker group k owns `i % worker_group_count ==
  worker_group_id`; env `AIPERF_WORKER_GROUP_ID`/`AIPERF_WORKER_GROUP_COUNT`.
- **Issuance** — an unset `runtime.dispatch` resolves to `centralized`, so the controller's single
  `ControllerCreditIssuer` and `ControllerCreditRouter` place every credit over a Velo credit lane
  and stamp dense ordinals themselves. With `runtime.dispatch` explicitly `independent` (or
  resolved to it for a `source_paced` phase), `DistributedAutonomousIssuer` partitions the budget: global ordinal =
  `phase_ordinal_base + within_phase_local*worker_group_count + worker_group_id` (a single central
  assignment, never a shared atomic; a count of 1 keeps the flat cumulative index), so merged
  reports tile `0..total` densely.
- **Shard** (`RecordsShard`, `RecordsShardPartition`) — the byte-exact path ships raw
  `RecordIngest` records; the controller rejects missing/duplicate ordinals, sorts by ordinal, and
  re-ingests (`merge_records_in_global_order`) → **byte-identical to a single-worker-group run**
  including last-ULP reductions. The exact-fold path ships `ColumnStorePartition`s
  (`merge_store_partitions`), matching only up to floating-point summation order. MessagePack wire
  (preserves NaN/+inf sentinels).
- **Heartbeat/Sketch** — live t-digest (`aiperf_core::model::report::sketch::TDigest`) percentiles for a progress
  lane (`MetricsHeartbeat`); report percentiles stay exact from the shard.
- **Transport** (`WorkerGroupClient`/`ControllerTransport`, implemented by
  `VeloWorkerGroupClient`/`VeloControllerTransport` over the `velo` messaging framework — see
  [Distributed Execution Architecture](diagrams/rust-distributed.md)).
- Fail-closed gates (`validate_distributed_run_shape` / `validate_distributed_phase_budgets` in
  `controller.rs`): HTTP or gRPC transport; synthetic/file/public, graph, or (centralized only)
  agent datasets; multi-turn datasets only on the exact-fold merge with sequential/shuffle sampling
  in either dispatch mode. On the autonomous path (`independent`) phases must
  be request-bounded (`concurrency|poisson|gamma|constant`), `sessions` budgets require the
  exact-fold merge, `requests`/`sessions`/caps are `>= worker_group_count`, and `duration`/
  `adaptive_scale` are refused; under `runtime.dispatch: centralized` (the default) those are
  relaxed: `sessions` budgets are also allowed on the retain path with no `>= worker_group_count`
  floor, and user_centric, fixed_schedule, duration, and adaptive_scale phases are supported.
  Ordinary non-graph fixed schedules therefore remain controller-owned. Recorded graph fixed
  schedules instead require `runtime.dispatch: independent`; centralized admission refuses them
  with that remedy. Multi-worker-group `dag_jsonl` fixed scheduling remains refused in either mode
  because it has no shared phase epoch.
  Graph runs partition by trace instead of `requests`, so their autonomous path keeps `sessions`/
  `duration` bounds and cap floors but applies the same `adaptive_scale` refusal — each autonomous
  worker group would otherwise build its own controller over the full bounds while sampling only
  its own trace partition. Seedless auto-derives a shared seed; multi-URL
  round-robins worker-group-locally; ramps/rate/cancellation are aggregate-equivalent (warned).
  Each partition also ships GPU telemetry, server-metrics, and network-RTT state, which the
  controller unions/pools into the merged report.

### R. Mock server (`aiperf-mock-server`)

A standalone OpenAI/Anthropic/TGI-compatible inference target (deliberately independent of
`aiperf-engine`; depends on `aiperf-core::model::exchange`, `aiperf-core::rng`, `aiperf-core::tokenizers`, and `aiperf-core::grpc_protocols` (`kserve`, `riva`)); launched independently and supplies an ordinary online URL — the frontend does **not**
supervise it. The default engine's manual hyper accept loop (`tls::serve_http`) sets `TCP_NODELAY` per socket
(Nagle otherwise held small SSE chunks); `--blocking`, `--uring`, and `--ludicrous-speed` select
alternate engines. Deterministic char-based token generation (~4 chars/token, per-prompt seeded
output counts, optional Shakespeare corpus). Two latency models: **analytic** (closed-form TTFT/
ITL from ISL/OSL/concurrency + lognormal jitter) vs a global **batch scheduler** (prefill/decode
admission, goodput collapse past a queue threshold). Content-addressed **prefix cache**
(SGLang-style eviction policies, chain-hash block matching). Seven independent Prometheus
dialects (`vllm:*`/`sglang:*`/`trtllm:*`/`dynamo_*`/…) and a **DCGM faker** auto-driven by
measured throughput (100 Hz sampler → per-GPU synthetic telemetry). `--fast` zeros latencies and
disables the scheduler + prefix cache.

---

## 5. Configuration & options catalog

| Axis | Options (Config-v2 → protocol-v2) |
|---|---|
| **Transport** (`cfg.transport.type`) | `http`, `sagemaker`, `grpc`, `websocket` (`websocket` cargo feature), `dry_run`, plus plugin-registered ids (`type: plugin`) |
| **Workload** (derived from dataset format, or from `cfg.accuracy` / `cfg.agent` / `cfg.dataset_streams` being set) | `scheduled` (linear datasets), `graph` (`dag_jsonl`/`conditional_graph`/`weka_trace`/`dynamo_trace`/`aiperf_trace`/`tracelab`/`agent_recording`/`otel_genai`/`generated_agent`), `shadow_replay` (from `cfg.dataset_streams`), `static_accuracy`, `agent` |
| **Transport × workload pairing** | The transport and workload registries are independent and carry no pair matrix: any registered workload may run over any registered transport, with transport-specific execution resolved in the workload's prepare (for example `(grpc, graph)`). `agent` and `static_accuracy` are HTTP-only |
| **Phase types** (`cfg.phases[].type`) | `concurrency`, `poisson`, `gamma`, `constant`, `user_centric`, `fixed_schedule`; each with `warmup\|profiling`, stop bounds (`requests`/`sessions`/`duration`), grace, ramps (`concurrency_ramp`/`prefill_ramp`/`rate_ramp`), `cancellation`, `adaptive_scale` |
| **Arrival distributions** | `Constant`, `Poisson`, `Gamma`, `ConcurrencyBurst` |
| **Ramp strategies** | `Linear`, `Exponential`, `Poisson` |
| **Adaptive control variable** | `concurrency`, `prefill_concurrency`, `request_rate`, `users` (strategy `ramp_until_fail`; step `sla_margin`/`fixed_percent_step`) |
| **Model selection** | `round_robin` (default), `random`, `weighted` |
| **Connection reuse** | HTTP `pooled`/`never`/`sticky-user-sessions`; gRPC pooled/never/sticky |
| **Endpoints** | chat, completions, responses, messages (Anthropic), realtime, audio_transcription, embeddings, chat_embeddings, nim_embeddings, nim/cohere/hf_tei rankings, huggingface_generate, image_generation/edit, video_generation, image_retrieval, solido_rag, raw, template, vllm_generate, vllm_grpc_generate, sglang_* (3), ollama_* (4), 9× kserve_*, 9× riva_* |
| **Sequence-length distributions** | `Fixed`, `Normal`, `LogNormal`, `Multimodal`, `Empirical` |
| **Failure policy** | `continue` (scheduled default), `abort` (graph default) |
| **Distributed** | `--worker-groups N` / `runtime.worker_groups` (under autonomous dispatch, `independent`, every phase needs a `requests` or `sessions` budget, each `>=` the worker group count, and `duration`/`adaptive_scale` bounds are refused; under controller-owned dispatch, `runtime.dispatch: centralized` (the default), the controller issues all credits, so `duration`, `adaptive_scale`, `user_centric`, and ordinary non-graph `fixed_schedule` are supported. Recorded graph fixed schedules require `runtime.dispatch: independent`; multi-worker-group `dag_jsonl` fixed scheduling remains refused in either mode because it has no shared phase epoch) |

**Key environment variables** (runtime switches):

| Var | Effect |
|---|---|
| `AIPERF_RNG_BACKEND` | `python` (default, the native crate's CPython/NumPy-compatible SHA-256/MT/PCG64 implementation) or `rust` (BLAKE3+Pcg64) |
| `AIPERF_LOG` | tracing filter directive (`EnvFilter` text); overrides the `--verbose`/`--log-level` flags and is propagated to the re-exec child. A bare level (`trace`) caps `aws_*`, `tokenizers`, `rustls`, `h2`, `hyper` and `reqwest` at WARN; a directive naming targets is taken literally (`trace,tokenizers=trace` restores tokenizer traces) |
| `AIPERF_WORKER_GROUP_ID` / `AIPERF_WORKER_GROUP_COUNT` / `AIPERF_DISTRIBUTED_CONTROLLER_ADDR` / `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES` / `AIPERF_WORKER_GROUP_PHASE_DRAW_BASES` | distributed worker-group child wiring |
| `AIPERF_CACHE_DIR`, `AIPERF_DATASET_CACHE_DIR`, `HF_ENDPOINT`, `HF_TOKEN`, `HF_HUB_OFFLINE` | tokenizer/dataset fetch |
| `AIPERF_EXPORT_SUBDIR` | redirect native sink outputs to a separate artifact subdirectory |
| `AIPERF_DISTRIBUTED_HEARTBEAT_LOG` | single-process live heartbeat NDJSON lane |
| `AIPERF_ACCURACY_PYTHON`, `AIPERF_DYNAMO_MAX_SUBAGENT_DEPTH` | accuracy worker / Dynamo trace tuning |

**Cargo features** (`aiperf`): default = `remote-datasets`, `streaming`, `grpc`,
`distributed`, `parquet`, `websocket`, `nvml`, `amdsmi`, `eval`, `kube`,
`eval-kubernetes`; opt-in = `streaming-s3` and `full` (aggregate); test-only =
`declaration-retention-fixture`, `fake-container-runtime`.

---

## 6. Extension-seam index ("everything is a trait")

Every conceivable variation point is an implementable trait with ≥1 concrete impl; where it
crosses a `dyn` boundary it is object-safe, where it is hot-path it is monomorphized.

| Layer | Seam(s) |
|---|---|
| Time | `Clock` (RealClock / SimClock) |
| Dispatch/measure | `Dispatchable`, `RequestSink<R>`, `RequestObserver` |
| Runner composition | `TransportFactory`, `WorkloadFactory`, `PreparedRunnerOperation`, `PreparedReportCommit`, `AIPerfRegistryFactory`, `AIPerfExtension` |
| Execution placement | `RequestExecutorFactory`/`RequestExecutor`, `GraphPlacementFactory`, `OnlineReadinessPlanFactory`, `ReadinessTransportFactory`, `EndpointControlHttpProviderFactory` |
| Inputs | `GraphInputAdapterResolver`, `DatasetInputAdapterResolver`, `SidecarInputAdapterResolver`, `OnlineTokenizerSourceResolver` |
| HTTP | `ConnectionManager`, `DnsResolver`/`HostLookup`, `SseMessageFilter`/`SseMessageHandler`, `HttpEndpointBinding`, `RequestExecutor` |
| gRPC | `ChannelConnector`, `GrpcResponseSequence` |
| Endpoints | `Endpoint`, `PreparedEndpointBehavior`, `EndpointFactory`, `PreparedEndpoint`, `EndpointResolver`, `TurnMessageLowerer` |
| Dataset | `DatasetLoader`, `Composer`, `Sampler(Factory)`, `ModelSelector(Factory)`, `TracePromptStoragePolicy`, `PromptGenerator(Factory)`, `TextTokenizer`, `TraceSynthesizer`, `MediaResolver`, `SyntheticMediaGenerator(Factory)`, `SyntheticMediaPublisher`, `DatasetFetcher`, `SegmentStore`, `RequestMaterializer` |
| RNG | `SamplingRng`, `DistributionSampler<R>`, `SequenceSampler<R>` |
| Scheduling/timing | `Workload`, `TurnDispatcher`, `IntervalGenerator`, `StopCondition`, `RampStrategy`, `CancellationPolicy`, `UrlSelector`, `ConversationSource`, `FixedScheduleSource`, `IssuanceGate`, `LocalTaskScheduler`, `TurnRecordProcessor`, `TurnLifecycleObserver` |
| Phase lifecycle | `PhaseRunner(Factory)`, `PhaseOrchestrator`, `PhaseExecution(Factory)`, `PhaseObserver`, `ScheduledPhaseController`, `ScheduledPhaseResources`, `ScheduledPhaseSidecar`, `ScheduledRuntimeExtension` |
| Graph | `GraphSink<M>`, `WireMessage`, `PromptMaterializer`, `TracePlacement(Factory)`, `NodeDispatchPolicy`, `NodeFailurePolicy`, `RunFailurePolicy`, `GraphTraceSource`, `GraphArrivalPolicy`, `TraceAdmissionPolicy`, `GraphStopPolicy`, `RecordedContentSynthesizer` |
| Metrics/report | `Accumulator<Record>`, `ListMetricBackend`, `MetricSpec`/catalog, `Reporter`, `Analyzer`, `Exporter` |
| Adaptive | `ControlActuator`, `SlaEvaluator`, `StepPolicy`, `Controller`, `WindowSampler`, `AdaptiveArtifactSink`, `UserTargetController` |
| Accuracy | `AccuracyEvaluator` (Python worker) |
| Telemetry | `GpuTelemetrySource`/`GpuTelemetryDecoder`, `NetworkLatencyProbe`, server-metrics source/parser/atlas/unit, `ContentServerFactory` |
| Distributed | `WorkerGroupPartition`, `IssuanceAuthority`, `RecordsShard`, `WorkerGroupClient`/`ControllerTransport` |

---

## 7. Cross-cutting invariants (from the source, not the docs)

- **All time through `Clock`** in clock-aware code — never `Instant::now()`, `SystemTime::now()`,
  or raw `tokio::time` for measurement/firing gates. Virtual time is integer ns with `(at_ns,
  seq_no)` deterministic tie-break.
- **Thread-per-core, not work-stealing** on the hot path: N `current_thread` runtimes +
  `LocalSet`, per-trace state in `Rc`/`RefCell`, `!Send` futures, `spawn_local`; parallelism is
  many traces across threads.
- **No `Arc`/`Mutex` on hot paths** — accumulate lock-free per worker, merge once at the join.
- **Content-addressed segments** — blake3, prefix-dependent; materialize = concat pre-serialized
  bytes, never re-serialize.
- **NaN/Inf discipline** — every metric value crossing a serialization boundary is finite or
  explicitly absent; distributed wire uses MessagePack because NaN-sparsity + `+inf` need a
  self-describing binary format.
- **One product entry path** — the `aiperf` entry point projects exactly one side-effect-free
  protocol-v2 request; the self-spawned `aiperf --execute-v2` engine is v2-only and fails closed on any
  unregistered transport/workload/endpoint id.
- **Redaction at the boundary** — every diagnostic is credential-scrubbed before stdout; secrets
  never enter DTOs; diagnostics are redacted; secret buffers in the agent
  environment and redaction types are zeroized (streaming HF credentials are
  redacted but not zeroized).
