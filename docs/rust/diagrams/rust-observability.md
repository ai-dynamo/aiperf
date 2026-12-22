---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Measurement and Output Architecture
---

# Measurement and Output Architecture

This is the subsystem detail behind sections 9, 10, and 11 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): what happens
between a transport's terminal event and a committed artifact on disk.

The organizing constraint is memory. A run can produce more records than fit in
memory, so retention is *demanded* rather than assumed: consumers declare what
they need from each completed record, and anything nobody declared is folded and
dropped mid-run.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. From observation to one record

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
    accTitle: Flowchart for the observation-to-record path
    accDescr: One observer contract tees every dispatch event to the compatibility trace and to a worker-local metrics observer that accumulates one record per request.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    EV["Dispatch observation events: arrival, admission, token, classified token, batched output tokens, usage, endpoint metric, terminal (input)"]:::src -->|"emits every dispatch event"| TEE["Observer tee (stage)"]:::stage
    TEE -->|"feeds"| TRACE["Compatibility trace collector (result)"]:::out
    TEE -->|"feeds"| NMO["Native metrics observer: one per worker thread (stage)"]:::stage
    NMO -->|"accumulates one record per request"| RI["Completed record ingest (data)"]:::src
```

Each worker owns exactly one `NativeMetricsObserver`, constructed with the run
origin at `Configure` time, and every measured task on that worker accumulates
into it. It is drained once at end of run — no per-request cross-thread traffic,
no shared mutex on the token path.

## 2. Declared demand decides what survives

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
    accTitle: Flowchart for declared record demand
    accDescr: Each live consumer receives a view scoped to its own declared demand, and the union of attached demands decides whether the completed record is folded and dropped or retained.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    RV["Completed record view: ingest scalars, output, raw exchange, dispatch ordinal, identity (data)"]:::src -->|"delivers each completed record"| FAN["Live fan-out: one call per completed record (stage)"]:::stage

    FAN -->|"demand-scoped view"| C1["Live results sink (result)"]:::out
    FAN -->|"demand-scoped view"| C2["Record artifact lane (result)"]:::out
    FAN -->|"demand-scoped view"| C3["Adaptive window sampler (stage)"]:::stage
    FAN -->|"demand-scoped view"| C4["Live metrics publisher (result)"]:::out
    FAN -->|"demand-scoped view"| C5["Shard live aggregator (result)"]:::out
    FAN -->|"demand-scoped view"| C6["Worker-group live observer (result)"]:::out

    FAN -->|"unions the attached demands"| RET{"Retained record demanded? (decision)"}
    RET -->|"no"| FOLD["Exact fold: ingest the scalars, drop the record (store)"]:::store
    RET -->|"yes"| KEEP["Retain the full record (store)"]:::store
```

`Demand` has five flags — `ingest`, `output_text`, `raw_exchange`,
`dispatch_ordinal`, `retained_record` — and the fan-out's effective demand is
their union. `Demand::INGEST_ONLY` and `Demand::RETAINED` are the two named
corners: the live results sink and the record artifact lane declare `RETAINED`,
while the adaptive sampler, the live metrics publisher, the shard live
aggregator, and the worker-group live observer declare `INGEST_ONLY`.

The scoping is enforced, not advisory: reading a field a consumer did not
declare returns an error naming the consumer and the missing flag, *even when
another consumer declared it and the union happened to retain it*. Without that,
a consumer would silently start depending on another consumer's demand, and
removing that other consumer would break it at run time instead of at the seam.

The fan-out's effective demand is one computed value, not a set of
per-consumer predicates.

## 3. Streaming record artifacts under an exact fold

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
    accTitle: Flowchart for streaming record artifacts
    accDescr: The record artifact lane appends one row per record through the same shared row builders the batch writers use, so the exact fold never holds records until end of run.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REC["Completed record (input)"]:::src -->|"streams each completed record"| LANE["Record artifact lane: writers held open for the whole run (stage)"]:::stage
    LANE -->|"appends one row per record"| W1["records.jsonl (artifact)"]:::out
    LANE -->|"appends one row per record"| W2["raw.jsonl (artifact)"]:::out
    LANE -->|"lazy header, skip-empty"| W3["per-record CSV (artifact)"]:::out
    LANE -->|"appends per record"| W4["outputs.json (artifact)"]:::out
    LANE -->|"always"| W5["per-record Parquet sidecar (artifact)"]:::out
    LANE -->|"then the fold releases its copy"| FOLD["Exact fold (store)"]:::store
```

The exact-fold path cannot hold every record until end of run, which is exactly
what the batch writers need. The lane resolves that by appending one row per
record as it completes, using the *same shared row builders* the batch writers
use — so a lane that sees the same record sequence emits byte-identical files.
The CSV keeps the batch writer's lazy header and skip-empty rules for the same
byte-parity reason.

## 4. Metric applicability is a single write gate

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
    accTitle: Flowchart for the metric capability gate
    accDescr: A metric is written only when the run and the record provide the capabilities its catalog row declares; otherwise the metric is absent from the report.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CAT["Metric catalog row: display contract plus capability requirements (data)"]:::src -->|"declares capability requirements"| GATE["Metrics store write gate (stage)"]:::stage
    RUNCAP["Run capabilities (input)"]:::src -->|"what the run provides"| GATE
    RECCAP["Record capabilities (input)"]:::src -->|"what the record provides"| GATE
    GATE -->|"capabilities provided"| WRITE["Metric value written (store)"]:::store
    GATE -->|"capability not provided"| ABSENT["Metric absent from the report (result)"]:::out
    ABSENT -->|"for example, on a non-streaming run"| EX["time_to_first_token · time_to_second_token · inter_token_latency · inter_chunk_latency · decode_duration (result)"]:::out
```

Each catalog row declares its whole display and applicability contract in one
place, and `aiperf_core::config` projects console header/group/display order out of
the same `CATALOG` rather than keeping a second copy.

The concrete failure `applies:` forecloses: the observer sets `first_token_ns`
on a non-streaming run's single whole-response frame, so any guard that merely
asks "is there a first-token timestamp?" would emit `time_to_first_token` as the
full request latency under a name that means something else. Those metrics are
therefore absent from a non-streaming run rather than wrong.

## 5. Exact fold versus sketch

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
    accTitle: Flowchart for exact fold versus sketch metrics
    accDescr: The exact path is the default and keeps order-independent percentiles; sketch trades per-record output and exact percentiles for bounded memory, and combining it with --steady-state is accepted but silently yields no window.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MODE{"--sketch-metrics / AIPERF_METRICS_SKETCH=1 (decision)"}
    MODE -->|"off (default)"| EXACT["Exact accumulator: order-independent percentiles, per-record output available (store)"]:::store
    MODE -->|"on"| SKETCH["Mergeable t-digest store (store)"]:::store

    SKETCH -->|"counts and extrema stay exact in any merge order"| S1["Exact scalars (data)"]:::src
    SKETCH -->|"sums and rates keep float reduction-order sensitivity"| S2["Reduced scalars (data)"]:::src
    SKETCH -->|"percentiles and standard deviation become streaming estimates"| S3["Digest estimates: deterministic at fixed topology, only approximately reproducible across topologies (data)"]:::src
    SKETCH -->|"suppresses per-record artifacts after overlays"| S4["No per-record output (result)"]:::out
    SKETCH -->|"accepted with no conflict check or warning"| S5["--steady-state silently yields no window (result)"]:::out

    EXACT -->|"derives the window from the per-record concurrency curve"| SS["--steady-state summary available (result)"]:::out
```

t-digest re-clustering depends on the weights already merged, so a distributed
sketch run can report a percentile that shifts with the order worker-group
partitions arrived in. Runs that need order-independent percentiles use the
exact path, which is the default.

`--steady-state` derives its window from the in-flight concurrency sweep-line
curve — it opens when the curve first rises to a configured fraction of the
target and closes when it last falls below, excluding ramp and drain. The steady
summary is then computed by the ordinary accumulator over a half-open
`[start, end)` range, reusing the same record timestamps and summary code as the
whole-run summary. No second metrics engine exists, which is why the feature can
be gated off with no behavioral change.

The sketch combination is unguarded: `materialize_metrics`/`materialize_config`
apply the sketch and steady-state overlays with no conflict check, and no
warning fires. Because sketch mode harvests and clears
each record row, the end-of-run concurrency curve is empty and the steady
summary silently comes out absent.

## 6. Report commit, then everything else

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
    accTitle: Flowchart for report commit and exporter order
    accDescr: aiperf-v2.json commits write-once and atomically; exporters then emit in canonical order, and the sealed live OTLP stream is released for its bounded final drain only after the commit.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FACTS["Metrics · records · metadata · telemetry · accuracy (data)"]:::src -->|"feeds report assembly"| NR["Native report assembly (stage)"]:::stage
    NR -->|"commits write-once and atomically"| COMMIT["aiperf-v2.json (result)"]:::out

    COMMIT -->|"then runs in canonical emit order"| REG["Exporter registry (stage)"]:::stage
    REG -->|"emits first"| E1["genai-perf JSON (result)"]:::out
    E1 -->|"then"| E2["server metrics (result)"]:::out
    E2 -->|"then"| E3["timeslice (result)"]:::out
    E3 -->|"then"| E4["accuracy CSV and accuracy JSONL (result)"]:::out
    E4 -->|"then"| E5["server-metrics Parquet (result)"]:::out
    E5 -->|"then"| E6["console txt, ending with the accuracy prints (result)"]:::out
    E6 -->|"then"| E7["MLflow uploader, feature-gated (result)"]:::out
    E7 -->|"then"| E8["W&B uploader, feature-gated (result)"]:::out

    LIVE["Live OTLP stream, active during execution (stage)"]:::stage -->|"sealed at completion"| SEAL["Sealed stream (store)"]:::store
    COMMIT -->|"releases after commit"| RELEASE["Bounded final drain (stage)"]:::stage
    SEAL -->|"awaits release"| RELEASE
    RELEASE -->|"exports telemetry to"| COLLECTOR["OTLP collector (result)"]:::out
```

`aiperf-v2.json` is the authority and its commit is write-once and atomic.
Exporters run *after* it, ordered by an explicit `order` value with the exporter
name as a deterministic tie-break. One exporter's failure never short-circuits
its siblings; a failed primary local-file writer affects the terminal run
status, while advisory network-upload failures (the MLflow and W&B uploaders)
remain diagnostic-only. A feature-off exporter is simply unregistered rather
than registered-and-skipped. The accuracy console table is not a separate
exporter: its prints end the `console_txt` document, which is the only place it
renders.

Native OTLP is not in that list because it is not a post-report exporter: it is
a live streaming service registered as the `otel_live` capability, streaming
during execution, sealed at completion, and released for its bounded final drain
only after the report is committed.

## 7. Sidecars and accuracy join the same report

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
    accTitle: Flowchart for sidecars and accuracy joining the report
    accDescr: Telemetry sidecars take opening, cadence, and closing samples around phase boundaries, and accuracy grades captured responses after dispatch drains; both join the same native report.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PH["Phase lifecycle (stage)"]:::stage -->|"starts and stops"| GPU["GPU telemetry sidecar: DCGM · NVML · AMD-SMI (stage)"]:::stage
    PH -->|"starts and stops"| SM["Server metrics sidecar: Prometheus / OpenMetrics scrape (stage)"]:::stage
    GPU -->|"takes"| GB["Opening, cadence, and closing samples (data)"]:::src
    SM -->|"takes"| SB["Opening, cadence, and closing samples (data)"]:::src
    GB -->|"join"| NR["Native report and telemetry artifacts (result)"]:::out
    SB -->|"join"| NR

    DS["Accuracy dataset at an immutable revision (input)"]:::src -->|"drives requests"| RUN["Native scheduler and transport (stage)"]:::stage
    RUN -->|"captures"| CAPT["Terminal response capture (stage)"]:::stage
    CAPT -->|"grades after dispatch drains"| GRADE["Evaluator batch grading: nine native graders (stage)"]:::stage
    GRADE -->|"joins scores and failures into"| NR
```

Sidecars are phase-scoped samplers, not request observers: they take boundary
samples plus a cadence, so their coverage is defined by the phase window rather
than by which requests happened to complete. Accuracy reuses the ordinary
request path and grades after drain, so grading latency never contaminates
measured request latency.

## Code evidence

- Worker-local measurement: per-request execution measurement in the core
  crate, with the metrics observer in the results crate.
- Demand, scoping, and fan-out: the live-fanout capture executor.
- Streaming record lane and byte parity: the record lane in the results crate.
- Capability gate on metric writes: the metrics capabilities and catalog
  modules in the core crate.
- Fold tolerances and store merge: the metrics fold and storage modules, and
  the store merge in the results crate.
- Metrics config resolution (sketch storage mode, t-digest compression,
  steady-state): the dataset-build phase in the engine.
- Sketch fold-and-clear and the empty concurrency curve: the metrics
  accumulator and the steady-state module.
- Unguarded sketch/steady-state combination: the canonical-plan resolution in
  the workloads crate.
- Steady-state window: the steady-state module in the results crate.
- Report authority: the runtime report in the engine.
- Exporter plane, order, and failure discipline: the export module in the
  results crate.
- OTLP live service: the OTLP stream in the capture executor.
- Telemetry sidecars and accuracy: the GPU telemetry, server-metrics, and
  accuracy capture modules.
