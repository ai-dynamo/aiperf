---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Metrics Engine Internals
---

# Metrics Engine Internals

`aiperf_core::model::metrics` owns the pure metrics vocabulary (definitions, catalog,
ingest facts, kernels, analysis, accuracy, and the report projection);
`aiperf_results::metrics` is the IO-free accumulation engine over it (column store,
folds, sweep-lines, t-digest sketches, steady-state detection, and the observer). This is the
interior of the pipeline that
[Measurement and Output Architecture](rust-observability.md) describes from the
outside.

Each figure names elements by architectural role; the code symbols behind
them are in the prose, never in the figure.

Two themes run through the whole crate. **Absence is typed** — every missing
value carries a reason rather than being an `Option` a consumer can misread. And
**every cross-worker-group quantity declares its merge law** rather than
providing a `merge` method whose associativity is anyone's guess.

## 1. Typed absence and classified outcomes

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
    accTitle: Flowchart for typed absence and classified terminal outcomes
    accDescr: Absence is a typed observation carrying an explicit reason, and terminal outcomes are classified once, so consumers cannot quietly misread either.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MEAS["Measured value or missing input (source)"]:::src -->|"folded as"| OBS["Typed observation: a value or a reasoned absence (stage)"]:::stage
    TERM["Request termination (source)"]:::src -->|"classified once"| OUTC["Terminal-outcome classification (stage)"]:::stage
    OBS -->|"read by"| CONS["Report and live consumers (result)"]:::out
    OUTC -->|"matched exhaustively by"| CONS
    OUTC -->|"a new terminal state breaks"| CONS
```

Both are the same defensive move applied to different data. The alternative —
`Option<f64>` plus a pair of boolean predicates — fails quietly, and quiet
failure in a measurement tool is the worst kind.

## 2. Ingest: raw facts in, decisions later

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
    accTitle: Flowchart for record ingest and the frame log
    accDescr: Producers fill a raw-fact ingest shape and never decide computability; the per-request frame log is folded once and then dropped with its request, keeping per-request memory bounded.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PROD["Transport producers (source)"]:::src -->|"fill raw measurement facts and optional metric overrides"| ING["Record-ingest shape (data)"]:::src
    FRAME["Per-request frame log (data)"]:::src -->|"rides with"| ING
    ING -->|"compute runs once at fold"| ACC["Accumulator fold (stage)"]:::stage
    ACC -->|"decides computable rows against"| CAT["Metric catalog (store)"]:::store
    ACC -->|"drops the frame log with its owning request"| BOUND["Bounded per-request memory (result)"]:::out
```

Keeping the frame log off the serialized store is what keeps per-request memory
bounded while still allowing frame-level computation — the trace exists exactly
long enough to be folded.

## 3. The catalog is the single declaration point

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
    accTitle: Flowchart for the metric catalog as the single declaration point
    accDescr: One catalog row declares identity, kind, dependencies, applicability, and display metadata; applicability gates store writes, validated dependencies propagate absence, and console display projects from the catalog instead of copying it.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ROW["Catalog row (store)"]:::store -->|"declares"| IDENT["Identity, units, flags, kind, aggregation (contract)"]:::store
    ROW -->|"declares validated"| DEPS["Dependency graph (contract)"]:::store
    ROW -->|"declares"| APPLIES["Applicability to run capabilities (contract)"]:::store
    ROW -->|"declares"| DISPLAY["Display metadata: header, group, order, visibility (contract)"]:::store
    APPLIES -->|"gates every"| WRITE["Store write path (stage)"]:::stage
    DEPS -->|"propagates absence through"| ABSENT["Derived metric with a gated-out dependency (result)"]:::out
    DISPLAY -->|"projected, never copied, into"| CONSOLE["Console display configuration (result)"]:::out
```

Dependency validation matters because derived metrics form a graph: a row that
depends on a row that was gated out must itself be absent, not computed from
missing inputs.

## 4. Columnar storage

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
    accTitle: Flowchart for columnar metric storage
    accDescr: Numeric columns stay aligned to the absolute request index with explicit absence sentinels and categoricals get dense first-appearance codes, so a distributed merge can re-ingest in global dispatch order and reproduce single-process summation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REC["Ingested records (source)"]:::src -->|"indexed by absolute request slot"| STORE["Columnar store (store)"]:::store
    STORE -->|"absence sentinels keep absolute alignment"| NUM["Numeric columns (store)"]:::store
    STORE -->|"dense first-appearance codes"| META["Categorical metadata dimensions (store)"]:::store
    STORE -->|"sparse columns with exact list replay"| LISTS["List columns (store)"]:::store
    STORE -->|"partitions re-ingested in global dispatch-ordinal order"| MERGE["Distributed merge (stage)"]:::stage
    MERGE -->|"reproduces"| SINGLE["Single-process summation (result)"]:::out
```

Dense first-appearance coding for categoricals keeps the store compact while
preserving deterministic ordering: the code assignment depends on ingest order,
which the distributed merge already makes deterministic.

## 5. Accumulation, phases, and timeslices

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
    accTitle: Flowchart for accumulation over phases and timeslices
    accDescr: Dispatch order, phase masks, sweep injection, and half-open timeslicing are one accumulator pipeline, and steady-state windowing reuses the same summary machinery instead of a separate engine.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ING["Ingested records (source)"]:::src -->|"enter in dispatch order"| PHASE["Authoritative phase masks and sweep injection (stage)"]:::stage
    PHASE -->|"partitioned into half-open [start, end) ranges"| TS["Timeslicing (stage)"]:::stage
    TS -->|"a boundary record lands in exactly one slice"| SUM["Accumulator summary (result)"]:::out
    SS["--steady-state window detection (stage)"]:::stage -->|"reuses the same summary machinery over the detected window"| SUM
```

Half-open intervals are the detail that makes adjacent timeslices partition the
run exactly once: a record on a boundary belongs to precisely one slice.

## 6. Distribution kernels and infinity discipline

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
    accTitle: Flowchart for distribution kernels and infinity discipline
    accDescr: Organically occurring infinities stay in the working set so rank statistics see the true dataset, while a statistic that computes to a non-finite value is reported as absent; the reserved +inf report value belongs to the error-adjusted family alone.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    VALS["Recorded values, including organic infinities (source)"]:::src -->|"routed by kernel family"| KERNEL{"Distribution kernel (decision)"}
    KERNEL -->|"report kernel"| LIN["Manual linear interpolation over the fixed percentile band (stage)"]:::stage
    KERNEL -->|"error-adjusted adj_* family"| NR["Nearest-rank (stage)"]:::stage
    LIN -->|"keeps organic infinities: count, sort, and rank see the true dataset"| TRUE["Unshrunk working set (result)"]:::out
    NR -->|"a finite-to-infinite boundary never computes inf − inf"| SAFE["Honest boundary statistics (result)"]:::out
    LIN -->|"evaluates each statistic"| NONFIN{"Statistic itself non-finite? (decision)"}
    NONFIN -->|"avg, min, max, sum, or a percentile across an infinite endpoint"| ABS["Reported absent (result)"]:::out
    NONFIN -->|"standard deviation with any infinite value"| NONE["Reported as no value (result)"]:::out
    ABS -. "the reserved +inf report value belongs to" .-> NR
```

This is the most carefully reasoned section of the crate and worth reading in
full before touching it. The distinction being preserved: an infinity that
*occurred in the data* must not change the rank statistics, but an infinity that
*results from a computation* must not be reported as if it were a measurement.

## 7. Sweep-line curves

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
    accTitle: Flowchart for sweep-line load curves
    accDescr: Start and end events become right-continuous step functions whose explicit cancellation returns totals to exactly zero, feeding concurrency, throughput, KV-cache load, and steady-state window detection.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    EV["Request start and end events (source)"]:::src -->|"ordered deterministically"| CURVE["Right-continuous step curves (stage)"]:::stage
    CURVE -->|"explicit cancellation returns the total to exactly zero"| ZERO["Drift-free totals (result)"]:::out
    CURVE -->|"drives"| USES["In-flight concurrency · throughput · KV-cache load (result)"]:::out
    USES -->|"concurrency curve feeds"| SS["--steady-state window detection (stage)"]:::stage
```

Explicit floating-point cancellation is required because a naive running sum of
`+delta` then `-delta` drifts; the curve has to return to exactly zero when the
last request completes.

## 8. Inter-token latency accounting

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
    accTitle: Flowchart for inter-token latency accounting
    accDescr: One shared decode-token accounting excludes terminal usage-only and [DONE] frames, and the applicability gate keeps inter-token latency out of non-streaming runs entirely.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    TOK["Token observations (source)"]:::src -->|"counted after the first content chunk"| DEC["Shared decode-token accounting (stage)"]:::stage
    DEC -->|"excludes terminal usage-only and [DONE] frames"| ITL["Generated-token inter-token latency (result)"]:::out
    ITL -->|"applicability gate removes it from"| NONSTREAM["Non-streaming runs (result)"]:::out
```

Shared ITL accounting exists so the sweep-line curves, the record metrics, and
the report all count decode tokens the same way — a discrepancy there would make
throughput and ITL mutually inconsistent.

## 9. The fold law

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
    accTitle: Flowchart for the declared merge law
    accDescr: Every cross-worker-group quantity declares its merge exactness — bit-for-bit reassociation or reassociation within a stated relative bound — replacing undeclared merges whose associativity was only an accident.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    INHERENT["Inherent merge methods with no shared contract (source)"]:::src -->|"associative only by accident"| RISK["Report values depend on worker-group arrival order (result)"]:::out
    RISK -. "replaced by" .-> LAW["Declared merge law on every cross-worker-group quantity (stage)"]:::stage
    LAW -->|"classified by exactness"| CLASS{"Exactness class (decision)"}
    CLASS -->|"exact"| EXACT["Reassociates bit-for-bit in any worker-group order (result)"]:::out
    CLASS -->|"bounded"| BOUNDED["Reassociates within a stated relative epsilon (contract)"]:::store
```

Two honest cases, declared. This is the machinery behind the
reproduces/doesn't-reproduce table in
[Determinism and Reproducibility](rust-determinism.md).

## 10. Report construction and the exporter view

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
    accTitle: Flowchart for report construction and the exporter view
    accDescr: The accumulator summary becomes a typed, deterministic native-v2 report without IO; the read-only exporter view, unit vocabulary, and open metric identity live in the shared core so plugin exporters never depend on the runtime.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SUM["Accumulator summary (source)"]:::src -->|"translated without IO"| RPT["native-v2 report construction (stage)"]:::stage
    RPT -->|"metrics-first, type-specific series"| SHAPE["Committed report (result)"]:::out
    SHAPE -->|"read through"| VIEW["Narrow read-only exporter view (contract)"]:::store
    CORE["Shared core: exporter view, unit vocabulary, open metric identity (store)"]:::store -->|"named without depending on the runtime"| EXP["Application-layer plugin exporters (stage)"]:::stage
    VIEW -->|"implemented by"| EXP
    EXP -->|"decide where to write"| OUT["Export destinations (result)"]:::out
```

Anything a plugin author must *name* lives in `aiperf-core`, so writing an
exporter never requires depending on the runtime.

## 11. Side channels and counters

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
    accTitle: Flowchart for telemetry side channels and phase counters
    accDescr: GPU, server, and network collectors populate a domain-neutral series representation without reverse dependencies, and cumulative counters are barrier-sampled and reset-clamped so a restarted exporter cannot produce a negative delta.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    GPU["GPU collector (source)"]:::src -->|"populates"| SC["Domain-neutral sidecar series (data)"]:::src
    SRV["Server collector (source)"]:::src -->|"populates"| SC
    NET["Network collector (source)"]:::src -->|"populates"| SC
    SC -->|"joins the report with no reverse dependency"| RPT["Native report (result)"]:::out
    CTR["Cumulative GPU and server counters (source)"]:::src -->|"sampled synchronously at start and end barriers"| DELTA["Phase delta (stage)"]:::stage
    DELTA -->|"reset-clamped: a backwards counter yields no negative delta"| SAFE["Energy, throughput, and cache-hit rollups (result)"]:::out
```

Reset clamping handles the counter that went backwards because the exporter
restarted mid-run — without it, a negative delta would silently corrupt an
energy, throughput, or cache-hit rollup.

## 12. Dataset analysis and live projection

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
    accTitle: Flowchart for dataset analysis and live metric projection
    accDescr: The --dry-run dataset report reuses one distribution summarizer across every section, and terminal records project into live metric observations without allocating on the hot path.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    DS["Dataset records and turns (source)"]:::src -->|"transport-neutral per-record and per-turn observations"| AN["--dry-run dataset analysis (stage)"]:::stage
    AN -->|"one distribution summarizer across every section"| RPT["Dataset report: structural, length, per-turn, prefix-cache (result)"]:::out
    TERM["Terminal records (source)"]:::src -->|"allocation-free projection per completed request"| LIVE["Live metric observations (result)"]:::out
```

The live projection being allocation-free is a hot-path requirement: it runs per
completed request while the benchmark is still generating load.

## Code evidence

The vocabulary lives in `aiperf_core::model::metrics` — typed absence and
outcomes, the ingest facts and frame log, the catalog and definitions, kernels,
ITL and derived metrics, the report views and units, sidecar series and
counters, and analysis. The accumulation engine lives in
`aiperf_results::metrics`: the columnar store, the accumulator, the sweep-line
curves, the fold law and its exactness classes, and steady-state detection.
