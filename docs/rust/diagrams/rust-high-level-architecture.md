---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Native Rust Architecture
---

# Native Rust Architecture Atlas

This is a source-derived map of the native product. It is organized around
seams: a process boundary, a frozen implementation boundary, an ownership
handoff, or a different execution contract. Read the sections in order for the
normal profile path; jump to an execution-mode section when working on that
surface.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure. The figures show ownership and flow, not
deployment topology or data volume.

Each section below is a seam map. Six companion documents expand them into full
subsystem detail:

| Atlas sections | Subsystem document |
| --- | --- |
| 4 (dataset half) | [Dataset Pipeline Architecture](rust-dataset-pipeline.md) |
| 4 (graph half), 6 (graph) | [Graph Engine Architecture](rust-graph-engine.md) |
| 5 | [Endpoint and Transport Architecture](rust-transport.md) |
| 6, 7, 8 | [Scheduling and Admission Architecture](rust-scheduling.md) |
| 9, 10, 11 | [Measurement and Output Architecture](rust-observability.md) |
| 12 | [Distributed Execution Architecture](rust-distributed.md) |
| 1, 3 | [Configuration and Sweep Architecture](rust-config-and-sweeps.md) |
| 13 (streaming) | [Streaming Shadow Replay Architecture](rust-streaming.md) |
| 13 (eval) | [Eval and Agentic Benchmarking Architecture](rust-eval.md) |
| 2 | [Extension Registry Architecture](rust-extension-registry.md) |
| 11 (accuracy) | [Accuracy Evaluation Architecture](rust-accuracy.md) |
| 11 (sidecars) | [Telemetry and Ancillary Services](rust-telemetry.md) |
| 7 | [Virtual Time](rust-simulation.md) |
| test ecosystem | [Test and Mock Target Architecture](rust-testing.md) |
| 5 (dialects) | [Endpoint Dialect Architecture](rust-endpoints.md) |
| 4 (tokenization) | [Tokenizer Architecture](rust-tokenizers.md) |
| 4 (interning), 5 (bodies) | [Segment Store and Content-to-Wire](rust-segment-store.md) |
| 6 (adaptive) | [Adaptive Control Architecture](rust-adaptive.md) |
| product surface | [CLI Process and Command Surface](rust-cli-surface.md) |
| 9, 10 (engine) | [Metrics Engine Internals](rust-metrics-engine.md) |
| 7 (phases) | [Phase Orchestration Internals](rust-phase-orchestration.md) |
| 10 (artifacts) | [Records and Exporter Internals](rust-records-and-exporters.md) |
| 10 (live delivery) | [Live View Architecture](rust-live-view.md) |
| 12, 13 (slurm) | [SLURM Distributed Topology](rust-slurm.md) |
| cross-cutting | [Determinism and Reproducibility](rust-determinism.md) |

## Product surface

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
flowchart TB
    accTitle: Flowchart for the aiperf product surface
    accDescr: One native binary routes public commands and intercepts hidden execution modes; only analyze and plot delegate to Python.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ARGV["aiperf argv (input)"]:::src -->|"classifies"| MODE{"Internal execution mode? (decision)"}
    MODE -->|"--execute-v2 / --validate-v2"| EXEC["Direct runner mode over protocol-v2 stdio (stage)"]:::stage
    MODE -->|"--worker-group"| WG["Distributed worker-group role (stage)"]:::stage
    MODE -->|"--capabilities"| CATALOG["Print linked catalog as JSON (result)"]:::out
    MODE -->|"public or hidden command"| ROUTER["Native command router (stage)"]:::stage
    ROUTER -->|"runs"| BENCH["Benchmark and cluster commands: profile · config · cache · kube · slurm (stage)"]:::stage
    ROUTER -->|"runs"| LOCAL["Local inspection commands: graph · eval · playback · compare · chat · validate · analyze-trace · synthesize · metrics · plugins · speed-bench-report (stage)"]:::stage
    ROUTER -->|"runs"| ROLES["Hidden distributed roles: controller · worker-group (stage)"]:::stage
    ROUTER -->|"delegates to Python"| UTILITY["Python utility allowlist: analyze · plot (result)"]:::out
```

The binary (package `aiperf`, library target `aiperf\_cli`) is
both the public CLI and the engine host. `profile` resolves Config v2 and
plans in the native parent, then self-spawns the exact executable with
`--execute-v2` over the protocol-v2 stdio boundary; `--validate-v2` performs
direct static validation of the same envelope, and `--capabilities` prints the
linked distribution's catalog as JSON. `config validate` and the complete
public `kube` surface dispatch natively; `controller`, `worker-group`, and
`slurm` remain native distributed roles.
`analyze` and `plot` are the small, isolated Python utility allowlist:
`delegate::exec_python_utility` invokes `aiperf.analyze` or `aiperf.plot`, not
a general `python -m aiperf` launcher.

## 1. Authoring enters one runner child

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
    accTitle: Flowchart for the authoring-to-runner-child boundary
    accDescr: The parent resolves and plans a complete strict run, then hands it to a fresh runner child over one protocol-v2 envelope.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FLAGS["CLI flags (input)"]:::src -->|"resolve into"| PLAN["Config v2 resolution and planning (stage)"]:::stage
    YAML["Config-v2 YAML (input)"]:::src -->|"resolve into"| PLAN

    subgraph Parent["aiperf profile parent (process)"]
        PLAN
        PLAN -->|"builds"| RUN["Complete strict BenchmarkRun (contract)"]:::store
        RUN -->|"wrapped in"| ENVELOPE["RunRequestV2 envelope, protocol_version 2 (contract)"]:::store
        RENDER["Terminal response rendering (result)"]:::out
    end
    subgraph Child["Fresh aiperf --execute-v2 child (process)"]
        VALIDATE["Bounded decode and static validation (stage)"]:::stage
        EXECUTE["Prepare and execute (stage)"]:::stage
        VALIDATE -->|"validated run"| EXECUTE
    end

    ENVELOPE -->|"one frame on stdin"| VALIDATE
    EXECUTE -->|"one terminal response on stdout"| RENDER
```

The native parent owns Config v2 resolution, planning, sweep and trial
lifecycle, and presentation. The fresh child bounded-reads the complete typed
run, validates it, prepares it, and executes it. Runtime-only prepared state is
not serialized across this boundary. The figure says nothing about where the
child runs; the same envelope crosses to distributed worker groups in section
12.

## 2. A linked distribution freezes capabilities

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
    accTitle: Flowchart for linked distribution capability freezing
    accDescr: A distribution links implementations and factories once; the frozen registry then serves listing, validation, and preparation from the same universe.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    DIST["Linked distribution: stock or custom (input)"]:::src -->|"links implementations"| FACTORIES["Explicit factories: registry, execution, graph/dataset/sidecar adapters (stage)"]:::stage
    FACTORIES -->|"compose once per runner child"| APP["Application composition (stage)"]:::stage
    APP -->|"builds"| COORD["Coordinator (stage)"]:::stage
    COORD -->|"freezes"| REG["Frozen capability registry: workloads, transports, endpoints, datasets, exporters, actuators (store)"]:::store

    REG -->|"serves"| CATALOG["Catalog and plugins view (result)"]:::out
    REG -->|"gates"| GATES["Validation and selection (stage)"]:::stage
    REG -->|"drives"| PREP["Workload-owned preparation (stage)"]:::stage
```

There is no ambient plugin discovery. A distribution links implementations and
passes factories at startup. The same frozen registry serves capability listing,
validation, and execution, so a listed component and an executable component
are always from the same implementation universe.

## 3. Resolution gates before an operation exists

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
    accTitle: Flowchart for resolution gates before an operation exists
    accDescr: Envelope, workload, transport, endpoint-profile, and run-level gates each reject independently; only a fully validated run reaches preparation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ENV["Strict protocol-v2 envelope (input)"]:::src -->|"passes the decoded envelope"| OUTER["Envelope validation (stage)"]:::stage
    OUTER -->|"passes the validated envelope"| SELECT["Workload validation, then transport compatibility (stage)"]:::stage
    SELECT -->|"passes the validated selection"| ENDPOINTS["Endpoint-profile validation (stage)"]:::stage
    ENDPOINTS -->|"assembles"| CONTEXT["Run context: registry + factories + resolved inputs (store)"]:::store
    CONTEXT -->|"feeds"| RUNVALIDATE["Run validation: resources and cross-field rules (stage)"]:::stage
    RUNVALIDATE -->|"admits the validated run"| PREPARE["Workload-owned preparation; resolve transport execution path (stage)"]:::stage
    PREPARE -->|"produces"| OP["Prepared operation execute (stage)"]:::stage

    OUTER -. "validation failure returns here" .-> VALID["Validation response (result)"]:::out
    RUNVALIDATE -. "validation failure returns here" .-> VALID
```

The registry does not own every check. It first validates the workload and its
requirements, then validates the transport against those requirements.
Endpoint profiles and run-level rules are separate gates. Only a fully validated
run reaches workload-owned preparation.

## 4. Input compilation: datasets and graph programs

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
    accTitle: Flowchart for dataset and graph input compilation
    accDescr: Dataset and graph inputs share one immutable segment store but compile into different executable programs.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SOURCE["Dataset source: recorded trace · agent recording · DAG (input)"]:::src -->|"feeds"| ADAPTER["Format-specific adapter (stage)"]:::stage
    TOKENIZER["Tokenizer: tiktoken · Hugging Face · server (input)"]:::src -->|"tokenizes for"| ADAPTER
    ADAPTER -->|"parse, validate, compose"| PARSE["Input compilation (stage)"]:::stage
    PARSE -->|"interns immutable content"| SEGMENTS["Layered segment builder (stage)"]:::stage
    SEGMENTS -->|"freezes into"| STORE["Frozen segment store (store)"]:::store
    PARSE -->|"builds"| DATASET["Dataset conversations and sampler inputs (data)"]:::src
    PARSE -->|"compiles"| GRAPH["Graph programs: traces, channels, timing (data)"]:::src
    STORE -->|"resolves content for"| DATASET
    STORE -->|"resolves content for"| GRAPH
    DATASET -->|"drives"| EXEC["Scheduled execution (result)"]:::out
    GRAPH -->|"drives"| EXEC
```

Dataset and graph inputs share immutable, content-addressed segment storage but
produce different executable programs. Graph lowering is a compilation boundary:
compiled graph and its frozen store become the input to graph execution,
not an object carried across the distributed wire.

## 5. Endpoint preparation, body materialization, and dispatch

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
    accTitle: Flowchart for endpoint preparation and body materialization
    accDescr: Dialects decide how a turn becomes a body plan; one shared materializer turns the plan and stored segments into wire bytes.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PROFILE["Validated endpoint profile (input)"]:::src -->|"looks up in"| LOOKUP["Frozen endpoint registry: ID / alias / descriptor (store)"]:::store
    LOOKUP -->|"resolves implementation"| PREP["Endpoint preparation (stage)"]:::stage
    PREP -->|"registers"| TABLE["Worker-local prepared endpoint table (store)"]:::store

    TURN["Dataset turn or graph node (input)"]:::src -->|"arrives at"| FORMAT["Prepared endpoint formats payload (stage)"]:::stage
    TABLE -->|"supplies prepared endpoint"| FORMAT
    FORMAT -->|"emits"| PLAN["Body plan: raw · fields · prebuilt (data)"]:::src
    STORE["Frozen segment store + dynamic graph values (store)"]:::store -->|"supplies segments"| MATERIALIZE["Shared body materializer (stage)"]:::stage
    PLAN -->|"supplies the plan"| MATERIALIZE -->|"produces"| BODY["Wire request body (result)"]:::out
    BODY -->|"feeds"| SINK["Worker-local request sink (stage)"]:::stage
```

Endpoint dialects decide how a turn becomes a body plan. Shared materialization
turns the plan and stored segments into bytes or a protocol-specific request.
The transport receives the prepared body; it does not re-implement dialect or
segment logic.

## 6. Control plane: policy to admitted work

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
flowchart TB
    accTitle: Flowchart for workload policy to admitted work
    accDescr: Four workload policies decide when a turn may exist and converge on one admission-to-dispatch seam.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    PHASE["Resolved phase configuration (input)"]:::src -->|"configures"| RATE["Request-rate / concurrency policy: intervals + slot pools (stage)"]:::stage
    PHASE -->|"configures"| USERS["User-centric policy: user pool + per-user pacing (stage)"]:::stage
    PHASE -->|"configures"| FIXED["Fixed schedule: recorded absolute targets (stage)"]:::stage
    PHASE -->|"configures"| GRAPH["Graph program: ready-node firing gates (stage)"]:::stage

    RATE -->|"admits turn"| ISSUE["Scheduled runtime issues admitted turn (stage)"]:::stage
    USERS -->|"admits turn"| ISSUE
    FIXED -->|"admits turn"| ISSUE
    GRAPH -->|"fires ready node"| ISSUE
    ISSUE -->|"hands off"| DISPATCH["Dispatch owner (stage)"]:::stage
```

Workload policy determines when a turn can exist; transport does not. Request
rate and concurrency use interval/slot policy, user-centric execution owns
session pacing, fixed schedules preserve recorded targets, and graph execution
fires only ready nodes. They converge at the same admission-to-dispatch seam.

## 7. One clock and one phase lifecycle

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
    accTitle: Flowchart for the run clock and phase lifecycle
    accDescr: All scheduling and measurement time flows through one clock abstraction; stopping is staged from admission stop to drain to forced cancellation after grace.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLOCK["Clock abstraction: now + sleep (stage)"]:::stage -->|"realizes as"| REAL["Real clock: monotonic wall-time execution (stage)"]:::stage
    CLOCK -->|"realizes as"| SIM["Virtual clock: deterministic virtual time (stage)"]:::stage
    CLOCK -->|"drives"| TASKS["Local task scheduler: absolute, relative, immediate work (stage)"]:::stage
    CLOCK -->|"anchors"| UTC["One UTC-to-monotonic anchor per run incarnation (store)"]:::store

    TASKS -->|"emits due work"| ISSUE["Issue work (stage)"]:::stage -->|"triggers"| STOP["Stop bound, controller stop, or SIGINT (stage)"]:::stage
    STOP -->|"prevents new admission"| PENDING["Cancel pending timers (stage)"]:::stage
    PENDING -->|"then"| DRAIN["Drain in-flight requests (stage)"]:::stage
    DRAIN -->|"checks grace expiry"| GRACE{"Grace expired? (decision)"}
    GRACE -->|"no"| FINAL["Finish sidecars and report (result)"]:::out
    GRACE -->|"yes"| FORCE["Cancel active work (stage)"]:::stage -->|"then finishes at"| FINAL
```

All scheduling and measurement time flows through `Clock`, which lets the same
workload policy run under real or virtual time. Stopping is staged: first prevent
future admission, then drain, then force cancellation only after grace.

## 8. Local dispatch modes change admission ownership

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
flowchart TB
    accTitle: Flowchart for local dispatch modes
    accDescr: With more than one worker, admission is owned by a static partition or by one globally ordered issuer that routes credits.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MODE["Workers > 1: dispatch mode (input)"]:::src -->|"selects"| IND["Independent: static per-worker partition (stage)"]:::stage
    MODE -->|"selects"| CENTRAL["Centralized: one globally ordered issuer (stage)"]:::stage

    IND -->|"runs static shares on"| WORKERS["Worker OS threads: current-thread runtime + local task set (stage)"]:::stage
    CENTRAL -->|"identity-only credits, unbounded per-worker queues"| CREDITS["Credit routing (stage)"]:::stage -->|"routes credits to"| WORKERS
    WORKERS -->|"materialize into"| SINKS["Worker-local materializer and transport sink (stage)"]:::stage
    SINKS -->|"produce"| RETURNS["Terminal / first-token credit return (result)"]:::out
    RETURNS -->|"returns credit"| CENTRAL
```

These are local admission strategies, distinct from cross-host worker groups.
Independent workers own static shares; centralized mode has one issuer preserve global order and routes unbounded credits
to worker-local executors. In the normal path the issuer materializes turns;
centralized single-turn credits defer materialization to the worker.

## 9. Transport-neutral observation and record lifetime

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
    accTitle: Flowchart for transport-neutral observation and record lifetime
    accDescr: One observer contract feeds every consumer; each consumer declares whether records may be folded and dropped or must be retained.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    DISPATCH["Request sink dispatch events: arrival, admit, token, usage, terminal (input)"]:::src -->|"emit events to"| OBS["Request observer contract (stage)"]:::stage
    OBS -->|"reports to"| TEE["Observer tee (stage)"]:::stage
    TEE -->|"feeds"| TRACE["Compatibility trace collector (result)"]:::out
    TEE -->|"feeds"| RECORD["Native metrics observer: completed record ingest (stage)"]:::stage
    RECORD -->|"forwards records to"| FANOUT["Live fan-out with per-consumer data demand (stage)"]:::stage

    FANOUT -->|"fold then drop"| FOLD["Metrics accumulator (store)"]:::store
    FANOUT -->|"fold-compatible stream"| LIVE["Live results / adaptive consumer (result)"]:::out
    FANOUT -->|"retained records"| ARTIFACT["Record artifact lane (result)"]:::out
    FANOUT -->|"retention demand"| RETAIN["Retain records when a consumer requires them (store)"]:::store
```

`RequestObserver` is the common transport contract. Completion then reaches
consumers with explicit retention demand: metrics and some live consumers can
fold-and-drop, while per-record artifacts and some consumers require retained
records. This is the memory and ordering seam behind exact-fold execution.

## 10. Report authority, artifacts, and live delivery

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
    accTitle: Flowchart for report authority, artifacts, and live delivery
    accDescr: The committed native-v2 report is the authority; exporters run after commit and the live telemetry stream is released for final drain only after commit.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FACTS["Metrics + records + metadata + telemetry + accuracy (data)"]:::src -->|"assemble into"| REPORT["Report assembly (stage)"]:::stage
    REPORT -->|"writes"| COMMIT["Atomic commit of aiperf-v2.json (result)"]:::out

    RECORDS["Streaming or batch record artifacts (data)"]:::src -->|"stream into"| FILES["Artifact directory (store)"]:::store
    COMMIT -->|"finalizes"| FILES
    COMMIT -->|"then runs"| LOCAL["Local derived writers: console, CSV, timeslices, Parquet, server metrics (result)"]:::out
    LOCAL -->|"feed"| UPLOAD["Best-effort uploaders: MLflow / W&B (result)"]:::out

    LIVE["Live telemetry service, active during execution (stage)"]:::stage -->|"completes into"| SEAL["Seal at completion (stage)"]:::stage
    COMMIT -->|"unblocks"| RELEASE["Release after report commit: bounded final drain (stage)"]:::stage
    SEAL -->|"marks ready for"| RELEASE -->|"drains to"| COLLECTOR["OTLP collector (result)"]:::out
```

`aiperf-v2.json` is the authority. Record artifacts have their own streaming or
retained-batch lifecycle. Registered exporters run after report commit; native
OTLP is different: it streams during execution, is sealed at completion, and is
only released for final drain after the report is committed.

## 11. Phase sidecars and accuracy join the result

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
flowchart TB
    accTitle: Flowchart for phase sidecars and accuracy joining the result
    accDescr: Telemetry sidecars sample around phase boundaries and accuracy grades after dispatch drains; both join the same native report.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PHASE["Phase lifecycle (stage)"]:::stage -->|"starts and stops"| GPU["GPU telemetry sidecar: DCGM / NVML / AMD-SMI (stage)"]:::stage
    PHASE -->|"starts and stops"| SERVER["Server metrics sidecar: Prometheus / OpenMetrics (stage)"]:::stage
    GPU -->|"emits"| GBOUNDARY["Opening + cadence + closing samples (stage)"]:::stage
    SERVER -->|"emits"| SBOUNDARY["Opening + cadence + closing samples (stage)"]:::stage
    GBOUNDARY -->|"join"| REPORT["Native report + telemetry artifacts (result)"]:::out
    SBOUNDARY -->|"join"| REPORT

    DATA["Accuracy dataset, immutable revision (input)"]:::src -->|"loads into"| SCHED["Native scheduler + transport (stage)"]:::stage
    SCHED -->|"returns responses to"| CAPTURE["Terminal response capture (stage)"]:::stage
    CAPTURE -->|"batches outputs for"| GRADE["Evaluator batch grading after dispatch drains (stage)"]:::stage
    GRADE -->|"joins scores into"| REPORT
```

GPU and server metrics are phase sidecars, not request observers. Accuracy
reuses the request path, captures terminal outputs, then grades after transport
drain and joins scores/failures into the same native report.

## 12. Distributed placement, roles, and merge contracts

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
flowchart TB
    accTitle: Flowchart for distributed placement, roles, and merge contracts
    accDescr: The controller coordinates roles but each result kind has its own merge contract: ordered re-ingest, deterministic concatenation, or store append.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    RUN["Resolved BenchmarkRun (contract)"]:::store -->|"decides placement for"| LOCAL{"Local one-group run? (decision)"}
    LOCAL -->|"yes"| EXEC["Prepare and execute in runner child (stage)"]:::stage
    LOCAL -->|"no or cross-host"| CTRL["Controller: register, preflight, start phases (stage)"]:::stage
    CTRL -->|"partitions work"| WG["Worker groups: partitioned execution (stage)"]:::stage
    WG -->|"fold into"| FOLD["Folded store partitions (store)"]:::store
    WG -->|"emit"| SRAW["Scheduled raw records with global dispatch ordinals (data)"]:::src
    WG -->|"emit"| GRAW["Graph raw records in worker-local order (data)"]:::src

    FOLD -->|"append via"| SMERGE["Append stores in worker-group order (stage)"]:::stage
    SRAW -->|"reorder via"| OMERGE["Validate dense ordinal permutation, re-ingest in global order (stage)"]:::stage
    GRAW -->|"concatenate via"| GMERGE["Concatenate by worker-group ID, renumber dense slots (stage)"]:::stage
    SMERGE -->|"merge into"| FINAL["Final controller report (result)"]:::out
    OMERGE -->|"merge into"| FINAL
    GMERGE -->|"merge into"| FINAL
```

The controller coordinates roles and phases but cannot use one generic merge.
Scheduled retained records reproduce global order after ordinal validation;
graph records use deterministic concatenation because their order is local;
folded stores follow a third path. Server metrics merge per worker group, and
records carry per-group network-RTT adjustments in the final report; a group
with no measured RTT is warned about and excluded from the adjusted view.

## 13. Alternative execution and deployment surfaces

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
flowchart TB
    accTitle: Flowchart for alternative execution and deployment surfaces
    accDescr: Graph inspection, eval, streaming replay, Kubernetes, and SLURM each reuse selected seams under their own contracts.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    CLI["Native CLI (input)"]:::src -->|"dispatches"| GRAPH["Graph validate / explain / visualize: local lowering and inspection, no endpoint run (stage)"]:::stage
    CLI -->|"dispatches"| EVAL["Eval: import task package (stage)"]:::stage
    EVAL -->|"runs under"| SANDBOX["Programmatic sandbox execution (stage)"]:::stage
    EVAL -->|"runs under"| NATIVE["Canonical task and trial lifecycle: preflight, agent stage, verifier (stage)"]:::stage

    CLI -->|"dispatches"| STREAM["Streaming shadow replay: source to decode to sessions to actions to settlement (stage)"]:::stage

    CLI -->|"dispatches"| KUBE["Kubernetes: native command, CRD/RBAC, results, dashboard, and workload-role surface (stage)"]:::stage
    KUBE -->|"deploys"| OPERATOR["In-cluster reconciliation loop: native operator (stage)"]:::stage
    CLI -->|"dispatches"| SLURM["SLURM: native rank-0 controller and native worker groups (stage)"]:::stage
```

These surfaces reuse selected seams but have distinct contracts. Graph
inspection is local-only. Eval imports a package and runs it under the canonical task and
trial lifecycle or the retained programmatic sandbox path. Streaming is a bounded source/session/action pipeline.
SLURM establishes native controller/worker roles before distributed execution.
Kubernetes has a native command and workload-role control plane, while the
in-cluster reconciliation loop is the native operator (`aiperf --kube-operator`).
The operator does not own public CLI dispatch,
Config v2 resolution, benchmark execution, or sweep lifecycle. This is a
control-plane view; it says nothing about cluster topology or placement.

## Test ecosystem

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
    accTitle: Flowchart for the test ecosystem
    accDescr: Harnesses test the public binary and its artifacts; the mock server is a standalone target outside runtime composition.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    E2E["End-to-end harness (stage)"]:::stage -->|"spawns"| BIN["Fresh aiperf subprocess (stage)"]:::stage
    E2E -->|"targets"| MOCK["Mock server: HTTP / gRPC / UDS target (stage)"]:::stage
    BIN -->|"sends requests"| MOCK
    MOCK -->|"exports telemetry to"| RECEIVERS["In-memory OTLP / MLflow / W&B receivers (result)"]:::out
    DRY["Dry-run harness: pinned binary + virtual clock (stage)"]:::stage -->|"drives"| BIN
    BIN -->|"writes"| ARTIFACTS["Artifacts inspected by harness (result)"]:::out
```

The mock server is deliberately outside runtime composition: it is a standalone
target and exporter-observability receiver. The E2E and dry-run harnesses test
the public binary and artifacts rather than calling runtime internals directly.

## Code evidence

- CLI router and internal modes: the binary entry point, its dispatch module,
  and the execute-mode entry.
- Native authoring and runner boundary: canonical-plan resolution, the profile
  authoring path, the protocol-v2 runner, and the execute-mode entry.
- Linked extensions and frozen application: the runtime extension registry, the
  frozen application, and the coordinator's application handoff.
- Selection and preparation gates: the coordinator's selection and preparation
  stages and the runtime registry.
- Input and graph compilation: graph input decoding, graph lowering, and the
  tokenizers.
- Endpoint/body seams: the endpoint registry and the segment-store body plan.
- Workload policy, clock, dispatch modes, and lifecycle: request-rate,
  user-centric, and fixed-schedule scheduling; arrival and scheduler timing;
  the phase runtime; and turn execution.
- Request observation and record demand: the core exchange seam, live capture
  fan-out, and the execute plan's observation seams.
- Report, artifacts, and OTLP lifecycle: runtime report assembly, the
  coordinator's finalization, the record lane, and the OTLP stream exporter.
- Telemetry and accuracy: GPU telemetry capture, server-metrics capture, and
  accuracy capture.
- Distributed roles and merge: execute-mode role dispatch, the distributed
  module, and the SLURM role surface.
- Kubernetes command and role surface: the kube command and role modules and the
  kube client; the reconciliation owner is the operator engine module, with its
  handlers in the operator handlers module.
- Test seams: the mock-server package manifest and app module, and the e2e and
  dry-run harness helpers.
