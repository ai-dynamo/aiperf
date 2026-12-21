<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Module Organization

The native workspace under `rust/` is ten flat packages. Every module, test or
asset named below is current in one of those packages and is written as a
crate-relative module path. Module names use Rust's underscore spelling; package
names use the manifest's hyphen spelling.

Cross-module readback suites live in the `eval` crate's test suite modules and
register in `aiperf-eval`'s one integration harness. The eval modules that
depend directly on `aiperf-engine::phase` are `aiperf-eval::runs`' `run` and
`scheduler` modules.

## Task-to-owner routing table

Start with the subject, then read the owning module's `Cargo.toml` feature
gates. A module path does not
imply a separate package or a public cross-crate compatibility surface.

| I'm changing… | Go to | Interface or boundary |
| --- | --- | --- |
| clock vocabulary, real/virtual time, cancellation | `core::clock` | `aiperf_core::clock` |
| no-follow file access, atomic writes, staging | `core::fsio` | bounded filesystem custody |
| seeded RNG and Python-compatible random streams | `core::rng` | `aiperf_core::rng` |
| OS entropy for secrets and isolation labels | `core::rng::os_entropy` | operating-system randomness only |
| internal typed environment declarations | `core::env` | registered typed loaders |
| CPython-compatible formatting and rounding | `core::cpython_compat` | dependency-light compatibility helpers |
| artifact and source digests | `core::digest` | digest vocabulary and implementations |
| CPU, process and host probes | `core::host_probe` | platform capability boundary |
| registration keys and `register!` | `core::registry` | declaration registry primitives |
| Hugging Face cache paths or credentials | `core::hf_cache`, `core::hf_credentials` | shared cache and credential custody |
| quiet-aware output and terminal capability | `core::terminal` | command-line values without clap |
| a Config-v2 model field or validation invariant | `core::config::model`, `core::config::validate` | typed run contract |
| authored values, source layers or logging values | `core::config::authoring`, `core::config::logging` | source-neutral vocabulary |
| protocol-v2 requests and events | `core::protocol::runner_v2` | strict bounded wire contract |
| distributed controller, join or bootstrap wire values | `core::protocol`, `core::model::distributed` | secret-free projection and shared topology vocabulary |
| planner wire messages | `core::planner_protocol` | planner protocol DTOs |
| request/response values and dispatch traits | `core::model::exchange` | transport-neutral exchange vocabulary |
| diagnostic and credential redaction | `core::model::exchange`, `core::config::redact` | pure redaction helpers |
| endpoint dialects and streamed chat parsing | `core::endpoints` | request and response protocol owner |
| gRPC provider message types | `core::grpc_protocols` | checked-in prost DTOs |
| tokenizer backends | `core::tokenizers` | tokenizer implementation and accounting |
| request reduction and token accounting | `core::request_execution` | transport-neutral report pipeline |
| trace collection and observation | `core::dispatch` | collector and observer interfaces |
| HTTP dial, TLS, proxy, DNS, SSE or SigV4 | `core::transport_http_wire` | shared outbound HTTP client |
| shared transport policy | `core::transport_sdk` | transport-neutral helpers |
| segment-backed request bodies | `core::segment_store` | handles, plans and materialization |
| metric definitions and catalog | `core::model::metrics` | metric vocabulary, not accumulation |
| report and export configuration vocabulary | `core::model::report` | shared report shapes and limits |
| agent specifications and trajectory records | `core::model::agent` | shared agent wire values |
| graph schema and trace-program vocabulary | `core::model::graph` | graph model, not graph execution |
| AIPerfJob/AIPerfSweep resource types | `core::kubernetes_contracts` | external CRD wire values |
| exact Kubernetes quantities and ordinary Pod quota demand | `core::kubernetes_contracts::{quantity, quota}` | shared DecimalSI/BinarySI arithmetic and init/overhead formula |
| versioned replay trace values | `core::replay` | replay vocabulary |
| metric accumulation and merging | `results::metrics` | `aiperf_results::metrics` |
| per-record artifacts | `results::records`, including `request_checkpoint.rs` | record lanes, artifact persistence and the canonical live-checkpoint sink contract |
| server `/metrics` collection | `results::server_metrics`, including `history.rs`; `engine::capture::server_metrics` | results semantics and page-budgeted private SQLite history; engine lifecycle |
| GPU telemetry | `results::gpu_telemetry`, `engine::capture::gpu_telemetry` | results semantics; engine lifecycle |
| native accuracy graders | `results::accuracy::graders` | grading implementations |
| accuracy evaluator protocol and grader processes | `results::accuracy` | supervised evaluation and scoring |
| trajectory redaction and result projection | `results::agent` | recorded agent output |
| playback bundles | `results::playback` | capture, reader, writer and renderers |
| live-view snapshots and reduction | `results::live_view` | renderer-neutral live protocol |
| results directory grammar and markers | `results::results_layout` | durable results layout |
| atomic report commit and artifact reads | `results::report::io` | report I/O and rooted access |
| exporter registry | `results::report::model` | results-side exporter interface |
| export sinks and shared CSV writing | `results::export` | exporter plane |
| MLflow, OTLP, Parquet or W&B output | `results::export::mlflow`, `results::export::otel`, `results::export::parquet`, `results::export::wandb` | feature-gated sinks except Parquet |
| byte-exact console tables | `results::rich` | console rendering |
| Config-v2 document decoding and materialization | `workloads::resolve::config` | authored document to closed run |
| canonical options, overlays and planning | `workloads::resolve::options` | clap-free option descriptors and plan |
| adaptive sweep planning | `workloads::resolve::planner` | planner client and sweep binding |
| input preparation and tokenizer-source resolution | `workloads::input`, `workloads::tokenizer_resolution` | time-free preparation |
| hosted prompt rendering | `workloads::hosted::render` | live-endpoint input token accounting and reply splicing |
| static run-role validation | `workloads::static_validation` | execution-independent validation |
| dataset loading and composition | `workloads::dataset`, `workloads::dataset::loaders` | dataset and loader registry |
| public dataset formats | `workloads::dataset::public_formats` | format registrations |
| Hugging Face, remote or ASR datasets | `workloads::dataset::huggingface`, `workloads::dataset::remote`, `workloads::dataset::asr` | dataset implementations |
| Baseten or Exgentic dataset input | `workloads::dataset::baseten`, `workloads::dataset::exgentic` | dataset implementations |
| synthetic data and media generation | `workloads::dataset::synthesis` | deterministic synthesis |
| multi-turn conversations | `workloads::multiturn` | conversation source and authored turns |
| dataset precache archives | `workloads::precache`, `engine::phase::precache` | archive model; live archive execution |
| graph decision state and lowering | `workloads::graph` | graph workload and placement decisions |
| graph replay and cache policy | `workloads::graph::replay` | replay decisions |
| graph tool dispatch | `workloads::graph::tools` | backend-neutral sandbox factories with resolved recipes; driver/dispatcher cleanup custody |
| conditional graph lowering | `workloads::graph::conditional` | conditional format compiler |
| AIPerf trace input | `workloads::graph::aiperf_trace` | graph format compiler |
| Dynamo trace input | `workloads::graph::dynamo_trace` | graph format compiler |
| recorded trace input | `workloads::graph::recorded_trace` | graph format compiler |
| WEKA trace input | `workloads::graph::weka_trace` | graph format compiler |
| recorded-agent input | `workloads::graph::recorded_agent` | recording import and compiler |
| generated-agent input | `workloads::graph::generated_agent` | generated graph source |
| graph phase decisions | `workloads::graph::phase` | time-free graph phase state |
| native agent decisions | `workloads::agent` | agent state machine and trajectory fold |
| agent cancellation, tools and environments | `workloads::agent::api` | agent environment contracts |
| AgentX replay decisions | `workloads::agentx` | AgentX workload and source handling |
| phase and agentic-replay decisions | `workloads::phase_decision` | time-free phase controllers |
| scheduled-phase contracts | `workloads::scheduled_phase` | engine-fillable scheduled resources |
| request-rate and fixed-schedule issuance | `workloads::scheduling` | scheduling runtime and strategies |
| ramps, stop conditions and sticky URLs | `workloads::timing` | timing policy |
| adaptive concurrency and SLA control | `workloads::adaptive` | samplers, controllers and actuators |
| routing state and centralized routing | `workloads::routing`, `workloads::scheduling::centralized_router` | routing decisions |
| static-accuracy benchmarks and prompts | `workloads::accuracy::benchmarks` | benchmark and problem selection |
| static-accuracy dataset acquisition | `workloads::accuracy::dataset` | accuracy input sources |
| streaming session and action decisions | `workloads::streaming` | streaming state machines |
| streaming formats and sources | `workloads::streaming::formats`, `workloads::streaming::sources` | feature-gated implementations |
| dataset synthesis authoring libraries | `workloads::authoring_tools` | libraries below authoring commands |
| synthetic workload construction | `workloads::synthetic_workload` | workload factory support |
| hosted API, reactor, ledger and disclosure | `workloads::hosted` | hosted execution seam |
| hosted engine registration and cross-owner tests | `aiperf::hosted` | composition-root wiring |
| run coordination and execution entry points | `engine::runtime` | live run composition |
| built-in registry composition | `engine::runtime::extensions` | stock registry factory |
| online or streaming execution assembly | `engine::runtime::online_execution`, `engine::runtime::streaming_execution` | live execution factories |
| phase lifecycle and scheduled execution | `engine::phase::phase_runtime` | live phase driver |
| phase lowering and sharding | `engine::phase::execute` | live plan lowering |
| centralized or independent sharding | `engine::phase::centralized`, `engine::phase::sharded_scheduled` | worker execution shapes |
| agent request plane and retry behavior | `engine::phase::agent` | live agent calls |
| agentic replay live control | `engine::phase::agentic_replay` | live replay plan controller |
| credit submission and prepared-run state | `engine::kernel` | live scheduling adapter and run state |
| worker-local agent execution | `engine::kernel::agent::runner` | agent runner and history |
| output writer and selected-output publication | `engine::kernel::output_worker`, `engine::kernel::selected_outputs` | run output authority |
| graph node execution | `engine::graph::execution` | live graph operations |
| graph phase ownership and placement | `engine::graph::phase_runtime`, `engine::graph::placement` | live graph lifecycle |
| streaming graph binding | `engine::graph::streaming_graph_dispatch` | live streaming graph guard |
| native request execution and settlement | `engine::request` | request backend and turn lifecycle |
| streaming request pipeline | `engine::request::streaming_pipeline` | live source-to-action pipeline |
| streaming action binding and session cleanup | `engine::request::streaming_action_binding`, `engine::request::streaming_session_lifecycle` | live streaming execution |
| HTTP endpoint binding and sink | `engine::transports::endpoint_binding`, `engine::transports::http::sink` | live HTTP binding |
| ORCA load reports | `engine::transports::load_report` | live load reporting |
| gRPC wire transport | `engine::grpc_wire` | live gRPC channels and codecs |
| WebSocket Responses/Realtime | `engine::transport::websocket_wire` | live WebSocket transport |
| readiness and served-model discovery | `engine::readiness` | live readiness probes |
| endpoint administration | `engine::endpoint_control` | live endpoint control |
| generated-media content server | `engine::content_server` | server and publication lifecycle |
| response capture and report processing | `engine::capture` | capture and live publication |
| TCP-connect network-latency probes | `engine::capture::network_latency` | probe and accumulator |
| distributed controller and worker groups | `engine::distributed` | cross-process live execution |
| distributed role entry | `aiperf::distributed_role` | binary role composition |
| SLURM hub listener | `engine::distributed::hub::slurm` | controller hub binding |
| Kubernetes API and credential handling | `kube::client` | native Kubernetes client |
| AIPerfJob admission and worker topology | `kube::jobs` | pure job validation and projection |
| operator environment configuration | `kube::operator::config` | typed operator settings |
| informers, retries, finalizers and watches | `kube::operator::engine` | reconciliation machinery |
| operator domain handlers and preflight | `kube::operator::handlers` | client-bound reconciliation |
| operator HTTP, metrics and admission webhook | `kube::operator::http` | operator network surfaces |
| operator-created Kubernetes objects | `kube::operator::objects` | manifest builders |
| results-browser asset map | `kube::operator::ui` and the crate's embedded operator-UI assets | embedded static SPA |
| SQLite runs index | `kube::runs_index` | durable run catalog |
| eval identities, scores and wire documents | `eval::model` | eval vocabulary and persisted values |
| eval provider capabilities | `eval::model::provider` | provider contract |
| eval observation and report values | `eval::model::observe`, `eval::model::report` | public read models |
| eval source acquisition | `eval::source::acquisition` | canonical source snapshots |
| Harbor task import and normalization | `eval::source::import` | package import |
| immutable input capture and archives | `eval::source::inputs` | verified input custody |
| Harbor registry references | `eval::source::registry` | source-neutral membership |
| Harbor Hub read and upload | `eval::source::hub` | Hub composition below CLI |
| OCI registry access | `eval::oci` | OCI client |
| provider-neutral eval execution | `eval::execution` | task and environment execution |
| eval execution contracts | `eval::execution::contracts` | provider and runtime seams |
| Harbor task binding | `eval::execution::task::harbor` | bound task |
| Open Lab overlays | `eval::execution::openlab` | overlay suites |
| paired-baseline comparison | `eval::execution::semantic::comparison` | semantic comparison |
| Docker provider and Compose | `eval::docker` | Docker task mechanism |
| Docker agent environments | `eval::docker::environment_docker` | sandbox lifecycle |
| Kubernetes eval task provider | `eval::kubernetes` | feature-gated task mechanism |
| eval capture and raw capture | `eval::capture`, `eval::capture::raw_capture` | eval observation capture |
| one eval trial | `eval::runs::trial` | trial lifecycle |
| single-trial eval driver | `eval::runs::run` | native run driver |
| suite scheduling and resume | `eval::runs::scheduler` | suite engine |
| run plan and run-directory ownership | `eval::runs::run_plan` | plan and directory contract |
| eval preflight and replay | `eval::runs::preflight`, `eval::runs::replay` | admission and replay |
| external eval agents | `eval::runs::external_agent` | external driver |
| eval reports and comparison | `eval::runs::reporting` | report generation |
| eval export and upload | `eval::runs::export` | export plane |
| eval evidence and inspection | `eval::runs::evidence`, `eval::runs::inspect` | retained evidence and views |
| `aiperf eval` command and process boundary | `aiperf::eval` | public surface and parent/child roles |
| eval private handoff | `aiperf::eval::handoff` | process-local private values |
| detached eval deployment | `aiperf::kube::deployment` | detached control plane |
| public-only eval results egress | `aiperf::kube::deployment::results` | results service composition |
| top-level argv and hidden modes | `aiperf::main`, `aiperf::dispatch` | binary entry |
| `--execute-v2` process mode | `aiperf::execute_mode` | bounded stdio execution |
| command-surface canonical options | `aiperf::canonical_options` | command descriptors |
| clap rendering and loopback bind parsing | `aiperf::common` | command-host support |
| plugin composition above the engine | `aiperf::host` | product registry factory |
| local sweep and adaptive observations | `aiperf::sweep` | trial aggregation and publication |
| sweep presentation | `aiperf::sweep::table`, `aiperf::sweep::live` | local sweep UI |
| terminal dashboard | `aiperf::tui` | native TUI |
| browser live view and embedded web support | `aiperf::live::web`, `aiperf::ui` | serving edge; shared web assets |
| end-of-run summary | `aiperf::summary` | console summary |
| logging, signals and exit reporting | `aiperf::logging`, `aiperf::signals`, `aiperf::error_report` | process behavior |
| local profile results service and native report conversion | `aiperf::local_results` | feature-independent results API, lifecycle, canonical artifact roots, bounded listing/download, compression and native-v2 report projection |
| `aiperf kube` command and in-cluster roles | `aiperf::kube`, `aiperf::kube::roles` | command and role composition |
| SLURM command and allocation launch | `aiperf::slurm` | rank and sbatch surfaces |
| synthesis and validation commands | `aiperf::tools` | input-authoring commands |
| generated CLI or environment documentation | `aiperf::cli_docs` and its two documentation-generator binaries | documentation generators |
| `canonical_options!` or decode derives | the `macros` crate root | procedural macro implementations |
| macro compile fixtures | `core`'s authoring UI compile fixture | consuming-crate compile contract |
| mock inference server | the `mock-server` binary and library roots | standalone binary and library modules |
| AIPerf-type-free test helpers | the `test-support` crate | dev-only support |
| product E2E or dry-run behavior | `aiperf`'s E2E and dry-run test harnesses | executable artifact inspection |

## Crate ownership and dependencies

The level graph is L1 `core` \< L2 `results` | `workloads` \< L3 `engine` \< L4
`kube` | `eval` \< L5 `aiperf`. Normal and build dependencies point to the same
or a lower level and must match the root manifest's exact `edges` table. Dev
edges are level-exempt but may not form cycles. The `workloads` crate has no
edge to `engine` or `results`; hosted traits and observer interfaces preserve
that rule.

| Crate | What it owns | What it must not own | Why it is separate |
| --- | --- | --- | --- |
| `core` | Shared Config/protocol/exchange/model vocabulary, endpoint dialects, request reduction, HTTP client, tokenizers, clocks, I/O, RNG and host utilities | Workload decisions, live connection binding, result recording, command presentation | Consumer closure: the mock server and lower consumers need contracts and protocol code without workloads, results or the engine |
| `results` | Request records, metric computation, telemetry, grading, playback, report I/O, live views, results layout and export sinks | Dataset and workload decisions, live execution, endpoint connection ownership | Enforced direction: recording never reaches deciding, so `results` and `workloads` remain independent L2 crates |
| `workloads` | Config resolution, input preparation, datasets, graphs, agents, accuracy inputs, scheduling and phase decisions, routing, streaming and the hosted reactor | Live connections and worker queues, real-response capture, result recording, wall-clock execution loops, command-line parsing | Enforced direction: deciding never reaches executing or recording |
| `engine` | Live scheduled/graph/agent execution, worker threads and credit adapters, transports, capture, content server, local runs and distributed execution | Config document meaning, dataset and pacing decisions, CLI parsing and presentation | Enforced direction: execution consumes a resolved run and never reaches the command host |
| `kube` | Kubernetes client and jobs, operator machinery and handlers, object builders, operator HTTP/UI and runs index | Shared CRD types, binary role runtimes, hand-written Helm/RBAC sources | Separate product surface: the operator and cluster control plane run independently of a local profile |
| `eval` | Eval vocabulary and documents, acquisition, OCI, capture, provider-neutral execution, Docker/Kubernetes providers and run lifecycle | Benchmark pacing, graph decisions, a second benchmark engine or operator | Separate product surface: eval commands, detached controller and task workers have their own lifecycle |
| `aiperf` | Native binary, CLI, private execution modes, TUI/web presentation, sweep aggregation, SLURM and kube/eval role composition, hosted wiring | Library contracts needed by lower crates | Compiler requirement and composition root for the shipped executable |
| `macros` | Procedural option-fragment and Config-v2 decode derives | Runtime registration or types named by expansions | Compiler requirement for procedural macros |
| `mock-server` | Standalone mock HTTP/gRPC/WebSocket inference servers and its own composition root | Benchmark orchestration | Separately shipped binary with a small `core` dependency closure |
| `test-support` | AIPerf-type-free process, filesystem, environment, executable and fixture helpers | Helpers that name any AIPerf type | Dev-only dependency closure without cycles |

Direct workspace library edges are:

| Source | Targets |
| --- | --- |
| `core` | — |
| `results` | `core` |
| `workloads` | `core` |
| `engine` | `core`, `results`, `workloads` |
| `kube` | `core`, `results`, `workloads` |
| `eval` | `core`, `results`, `workloads`, `engine` |
| `aiperf` | `core`, `results`, `workloads`, `engine`; optional `eval`, `kube` |
| `mock-server` | `core` |
| `macros`, `test-support` | — |

`macros` is used as a build tool where a member declares it. Other crates may
dev-depend on `test-support` and, where needed, `mock-server`; those support
edges do not make them product libraries. The `aiperf` library target is
aiperf\_cli, while its package and binary are `aiperf`.

Placement follows the decision being made:

| The code decides… | Owner |
| --- | --- |
| what an authored document means | `workloads`, especially `resolve` |
| which request, turn or session is next | `workloads` |
| what an endpoint's body and response mean | `core` |
| how a live request reaches the server | `engine` |
| how a credit reaches a local or remote worker | `engine` |
| what was observed and how it is stored or exported | `results` |
| how a Kubernetes resource reconciles | `kube` |
| how an eval task or suite executes | `eval` |
| how a command is parsed or presented | `aiperf` |
| what a type shared by multiple owners means | the lowest crate that owns its semantics, often `core` |

A helper used by only one owner stays in that owner. Optional heavy
implementations are features of their owning crate, not new topic packages.
Cross-owner tests live in the highest crate whose API they exercise.

## Deterministic unit and native test ownership

Pure state, wire, validation and scripted-clock tests live beside their owning
module. Real thread, socket, process, filesystem, writer and capture behavior
belongs in the owning crate's integration test root, registered directly by its
single integration harness. Consolidated packages disable automatic test
target discovery where their manifest requires it; shared suite helpers live in
that crate's test support modules.

`aiperf-test-support` owns only helpers that do not name AIPerf types:
child-process isolation (`isolation.rs`), scratch directories
(`scratch.rs`), environment guards (`env_guard.rs`), Git and Hub fixtures
(`git_fixture.rs`, `mock_hub.rs`), executable location (`native_executable.rs`),
supervised children (`supervised_child.rs`), artifact JSON (`artifact_json.rs`),
Windows ACL/token fixtures (`windows_acl.rs`) and optional media/tracing support.
It has no workspace dependencies.

Clock fixtures that name `Clock` belong to `aiperf-core`, under
`core::clock::test_util`. Other helpers that name an AIPerf type belong
to that type's lowest owning crate behind its `test-util` feature. A `test-util`
feature does not forward to another workspace crate's feature and is enabled
only from dev-dependency tables.

The consolidated integration roots are one integration harness per
product crate: `core`, `results`, `workloads`, `engine`, `kube`, `eval`,
`aiperf` and `mock-server`.

The product harnesses are `aiperf`'s E2E and
dry-run suites. Cross-module eval suites live under the `eval` crate's
test suite modules and register through the eval integration root.
Pure hosted execution tests live beside their owning `workloads` modules.
Tests that compose the native engine's live transport, capture or diagnostics
with hosted decision state remain in `aiperf::hosted` or the owning engine
integration suite.

`Makefile` owns the exact `test-native-unit-timing-serial` correctness selector.
`test-runtime-calibration-serial` is advisory and
`test-runtime-timing-serial` runs both. Ordinary feature integration ownership is
split between `test-rust-workspace-no-cli` and
`test-cli-native-unit-integration`. The cargo-test-suite checker enforces anchored
nonempty suite membership for exact execution. Nightly `serial-owned` means
compiled but deliberately not executed there, never a passing test receipt.
The unit-test real-time baseline ratchet records real-time calls in unit code;
it is not a latency budget or proof of test execution.

## Request execution and record-processing responsibility map

The execution model and
live record processing own the
behavioral contracts. This table locates their implementations.

| Responsibility | Current owner | Source |
| --- | --- | --- |
| Run and worker composition | Runtime entry points, phase sharding, request backend factories and worker-local tasks | `engine::runtime::execute`, `engine::phase::execute::sharding`, `engine::request::turn_execution` |
| Conversations and history | Conversation sources supply sessions; scheduled decisions advance admitted turns | `workloads::multiturn`, `workloads::scheduling::scheduled` |
| Graph placement and execution | Workloads owns graph decisions and placement; engine owns worker-local graph execution | `workloads::graph`, `engine::graph::placement`, `engine::graph::execution` |
| Live agent execution | Workloads owns decisions; engine's runner owns generated actions, history and live model calls | `workloads::agent`, `engine::kernel::agent::runner` |
| Request execution and report values | Shared request/report vocabulary and reduction below the live engine | `core::request_execution`, `engine::request` |
| Open environments and cleanup | Agent environment contracts and graph tools | `workloads::agent::api::environment`, `workloads::graph::tools` |
| Capture and report processing | Engine terminal capture, report pumps and operation settlement | `engine::capture::execute`, `engine::request::turn_execution`, `engine::graph::execution` |
| Record artifacts and selected output | Results record lanes, engine output worker and output supervision | `results::records::record_lane`, `engine::kernel::output_worker`, `engine::runtime::execute::entrypoints::output_supervisor` |
| Finalization barriers | Explicit capture sealing, execution/report reconciliation, output shutdown and sidecar finalization | `engine::capture::execute`, `engine::runtime::execute` |

## Evaluation owners outside the engine

`aiperf-eval` is one L4 package. Its internal module boundaries
are ownership boundaries, not package dependency levels. `aiperf` owns the public
command and process composition; `aiperf-engine` supplies live trial execution
and endpoint preflight services without owning eval policy.

| Module | Path | Owns |
| --- | --- | --- |
| `model` | `eval::model` | Identities, causes, strict wire documents, provider capabilities, observations and report values |
| `source` | `eval::source` | Source acquisition, Harbor import, registry membership, immutable inputs and Hub access |
| `capture` | `eval::capture` | Run configuration, endpoint profiles, execution projections and raw capture |
| `execution` | `eval::execution` | Task binding, provider-neutral execution, environment contracts and semantic comparison |
| `docker` | `eval::docker` | Docker and Compose mechanisms, agent environments and concrete runtime |
| `kubernetes` | `eval::kubernetes` | Native Kubernetes task provider behind the `kubernetes` feature |
| `runs` | `eval::runs` | Trial/run drivers, suite scheduling, preflight, replay, reporting, export, evidence and inspection |
| `oci` | `eval::oci` | OCI registry client |
| CLI composition | `aiperf::eval` | Command surfaces, exact-executable parent/child boundary, presentation and publication tail |
| Detached deployment | `aiperf::kube::deployment` | Detached eval controller, input publication and results egress |

Cross-module eval tests live in the `eval` crate's test suite modules; module-specific
integration tests live in that crate's integration harness.

## aiperf-workloads::streaming (the `workloads` crate)

`streaming`, `streaming::formats` and `streaming::sources` are modules of
`aiperf-workloads`, enabled by the `streaming` feature. They own decoded
events, session and action state, reliability policy, source acquisition and
format registration. They do not own live worker loops or result recording.

Live binding is in `aiperf-engine`:

- `engine::runtime::streaming_execution` assembles the run.
- `engine::request::streaming_pipeline` drives acquisition, session,
  placement, submission and settlement.
- `engine::request::streaming_action_binding` binds actions to live
  scheduled requests.
- `engine::request::streaming_session_lifecycle` owns live-session
  cleanup.
- `engine::graph::streaming_graph_dispatch` binds streaming graph
  execution and its shutdown ordering.

The `streaming-s3` feature adds the S3 source implementation without adding a
package. Cross-owner streaming tests live in the `workloads`, `engine` or
`aiperf` crate according to the highest API they exercise.

## aiperf-engine::distributed (the `engine` crate)

Distributed execution is the `distributed` module of `aiperf-engine`,
implemented as `engine::distributed`. It is a live execution mode, not a separate
product crate. The `distributed` feature carries its transport and role needs.
The binary's rank and role entry points are in
`aiperf::distributed_role` and `aiperf::slurm`.

`core` owns shared topology, environment-name and controller/join/bootstrap wire
vocabulary in `core::model::distributed` and
`core::protocol`. `engine` owns admission sessions, private bootstrap
acquisition, controller and worker-group runtimes, credit transport, hub
services, artifact shipping and live result relay. `workloads` continues to own
what is sent; `results` continues to own metric and record semantics.

## Distributed module inventory

`engine::distributed` declares the module surface. Its principal
owners are:

| Module | Path | Responsibility |
| --- | --- | --- |
| `admitted_session` | `engine::distributed::admitted_session` | Committed-peer attribution and directional token/MAC framing |
| `artifact_shipping` | `engine::distributed::artifact_shipping` | Artifact transfer and pinned-TLS handling |
| `controller` | `engine::distributed::controller` | Controller execution |
| `distributed` | `engine::distributed` | Join, transport, credit, dataset and graph distributed machinery |
| `endpoint_credentials` | `engine::distributed::endpoint_credentials` | Controller projection credentials |
| `hub` | `engine::distributed::hub` | Discovery, dataset, phaser, artifact and SLURM hub services |
| `kind` | `engine::distributed::kind` | Distributed role vocabulary |
| `prepared_corpus` | `engine::distributed::prepared_corpus` | Prepared corpus delivery |
| `run_admission` | `engine::distributed::run_admission` | Controller-private admission handlers |
| `run_bootstrap` | `engine::distributed::run_bootstrap` | Independently delivered private run material |
| `worker_group` | `engine::distributed::worker_group` | Worker-group execution |
| `worker_group_live` | `engine::capture::execute::worker_group_live` | Live state and readiness/commit DTOs |
| extension composition | `engine::distributed::extension`, `engine::distributed::extensions` | Distributed hooks and registration |

Passive budget and marker arithmetic in `core::model::distributed`
does not by itself establish negotiated or enforced production limits.

## worker_group_launcher placement

Always-compiled selection and partition helpers live in
`engine::kernel::worker_group_launcher`: launcher selection,
worker-group count extraction, round-robin owned positions and slot-cap
partitioning. They are available without the distributed transport because
local sharding and mode dispatch use the same arithmetic.

Shared worker identity and ordinal environment names live in
`core::model::distributed`; process-role dispatch stays in
`aiperf::execute_mode` and `aiperf::distributed_role`.

## Eval crate ownership and layering

The only product dependency level for eval is L4. The following table describes
internal direction and cohesion inside `aiperf-eval`, not additional crate
levels. Exact external edges are the manifest edges listed above.

| Internal layer | Modules | Rule |
| --- | --- | --- |
| Values | `model` | Shared eval documents and identities have no provider runtime |
| Acquisition | `source`, `oci` | Produce canonical, locked inputs without executing trials |
| Observation | `capture` | Capture configuration and raw evidence without owning provider policy |
| Execution | `execution`, `docker`, `kubernetes` | Bind tasks and run provider mechanisms behind explicit contracts |
| Lifecycle | `runs` | Compose acquisition and execution into trials, suites, reports and exports |
| Product composition | `aiperf::eval`, `aiperf::kube::deployment` | Parse commands, supervise processes and expose detached roles |

Module-internal readbacks are ordinary Rust module references. Tests that span
multiple eval modules are integration tests of `aiperf-eval`, not reasons to
recreate eval packages. Live benchmark behavior is imported directly from
`aiperf-engine`; eval does not forward or re-export it as an eval API.

## Eval crate seams and placement rules

- **Shared values use their lowest semantic owner.** Run and plan identities
  belong in `eval::model::core`; strict external documents belong in
  `eval::model::wire`; provider-neutral runtime DTOs belong in
  `eval::execution::contracts`.
- **Acquisition is immutable input custody.** `eval::source` owns
  canonical snapshots and locks. Execution consumes that retained snapshot
  rather than rereading a mutable caller origin.
- **Provider mechanisms stay behind execution contracts.** Docker specifics are
  in `eval::docker`; Kubernetes task specifics are in
  `eval::kubernetes`; task binding and provider-neutral orchestration
  are in `eval::execution`.
- **Live trials use the engine.** `eval::runs` owns eval admission,
  scheduling and lifecycle, while `aiperf-engine` owns the live request plane.
- **Redaction and no-follow reads use `core`.** CLI/diagnostic redaction is in
  `core::model::exchange`; bounded artifact access is in
  `core::fsio`.
- **Command and private-process values stay in `aiperf`.** Public command
  handling is in `aiperf::eval`, and the private handoff is in
  `aiperf::eval::handoff`.
- **Test-only providers are feature-gated.** The `fake-container-runtime` and
  `test-util` features are declared in the `eval` crate manifest; they do not
  create a test package or a production provider alias.
- **General benchmark distribution is separate.** Suite scheduling lives in
  `eval::runs::scheduler`; controller/worker-group benchmark execution
  lives in `engine::distributed`.

## Scheduling-kernel boundary

The scheduling decision runtime belongs to `aiperf-workloads`, principally
`workloads::scheduling`, `workloads::timing`,
`workloads::phase_decision` and
`workloads::scheduled_phase`. It owns admission decisions,
reservations, arrival strategies, continuation and settlement decisions through
engine-fillable traits. It does not open connections or depend on results.

`aiperf-engine` supplies the live side:

- `engine::kernel::local_credit` adapts credit submission/reporting.
- `engine::kernel` owns prepared-run state, output and event writers,
  completion records, ledgers and worker-group selection.
- `engine::phase` owns the live scheduled phase runtime, sharding and
  agent request plane.
- `engine::runtime` owns factories, coordination and process-local
  finalization.

### Engine ownership and request reporting

Engine `kernel` code is not a second scheduling-policy owner. A change to arrival
order, pacing, stop decisions or adaptive actuation starts in `workloads`. A
change to physical credit delivery, operation completion, report joining,
record writing or output shutdown starts in `engine`. Shared request/report
values start in `core::request_execution`; metric and record semantics
start in `results::metrics` and `results::records`.

This separation also determines test placement: pure scheduling tests live in
`workloads`, live engine behavior in `engine`, and product-visible protocol or
artifact behavior in `aiperf`'s integration, E2E or dry-run harnesses.
