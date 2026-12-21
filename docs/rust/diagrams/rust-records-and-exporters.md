---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Records and Exporter Internals
---

# Records and Exporter Internals

Two `aiperf-results` modules turn a finished run into files: `aiperf_results::records` writes per-request
artifacts, and `aiperf_results::export` fans the finalized report out to every configured
sink. This is the interior of section 10 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

The rule that shapes both: **the native-v2 report is the committed authority,
and everything here runs after it.** Exporters are isolated once the report is
committed and never short-circuit sibling sinks — but failures are not all
equal: a failed primary local writer affects the terminal run status, while an
advisory network uploader failure is logged and diagnostic-only.

## 1. Capture requirements are validated before any effects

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
    accTitle: Flowchart for capture-requirement validation before any effects
    accDescr: Every configured exporter declares the per-record fields and histogram projections it needs; the merged plan is checked against the run's metrics mode before any effect, failing closed with the demanding exporters named.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    EXPS["Configured exporter set (input)"]:::src -->|"each declares its needs"| PLAN["Capture-requirements plan: per-record fields and histogram projections, each annotated with its driving exporter (stage)"]:::stage
    PLAN -->|"merged and checked against the metrics mode (exact vs sketch)"| VAL["Plan validation before any effect (stage)"]:::stage
    VAL -->|"compatible"| RUN["Run proceeds; capture failures surfaced before sockets or files open (result)"]:::out
    VAL -->|"sketch mode with exact-record demands"| FAIL["Fail closed, naming every demanding exporter (result)"]:::out
```

This is the mechanism behind rules like "`--sketch-metrics` makes per-record
output unavailable": the plan asks for something the sketch mode cannot provide,
and the run refuses at setup rather than producing an empty file at the end.

Annotating each requirement with its driving exporter is what makes the error
message actionable — you learn *which* sink demanded the field you cannot
supply.

## 2. Two writing paths, one byte contract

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
    accTitle: Flowchart for the two record-writing paths sharing one byte contract
    accDescr: Retained records are written by batch writers at end of run; the exact-fold path streams one row per completion through the same shared row builders, so an identical record sequence yields byte-identical files.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    MODE{"Records retained? (decision)"}
    MODE -->|"yes, held to end of run"| BATCH["Batch writers at end of run: records.jsonl · raw.jsonl · per-record CSV (stage)"]:::stage
    MODE -->|"no, exact fold"| LANE["Streaming record-artifact lane: writers held open, one row appended per completion (stage)"]:::stage
    LANE -->|"fold then releases the record copy"| DROP["No whole-run record retention (result)"]:::out
    BATCH -->|"builds rows with"| SHARED["Shared row builders: one builder per row format (stage)"]:::stage
    LANE -->|"builds rows with"| SHARED
    SHARED -->|"same record sequence yields"| PARITY["Byte-identical artifact files (result)"]:::out
```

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
    accTitle: Flowchart for record-file ordering across the two writing paths
    accDescr: Batch metric JSONL sorts by completion order while batch raw, CSV, and Parquet keep the supplied order, and the lane appends in completion-arrival order; row bytes always match, whole-file order only when the sequences match.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    B["Batch writers (stage)"]:::stage -->|"metric JSONL in completion order; raw, CSV, Parquet in supplied order"| BATCHORDER["Batch row sequence (data)"]:::src
    L["Streaming lane (stage)"]:::stage -->|"appends in completion-arrival order"| LORD["Lane row sequence (data)"]:::src
    BATCHORDER -->|"supplies batch sequence"| EQ{"Same record sequence? (decision)"}
    LORD -->|"supplies lane sequence"| EQ
    EQ -->|"serial or completion order equals supplied order"| SAME["Whole files byte-identical (result)"]:::out
    EQ -->|"concurrent reordering"| DIFF["Row bytes identical; file order can differ (result)"]:::out
```

Stating the ordering difference explicitly is what keeps the byte-parity claim
honest. Parity holds for the same *sequence* — the shared builders pin row
bytes, not whole-file ordering across the two paths — and the canonical
single-turn parity scenario is serial precisely so the two paths can be
compared directly.

## 3. Two shared CSV rules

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
    accTitle: Flowchart for the two shared per-record CSV rules
    accDescr: The file and header appear only at the first non-skipped row, and a record with no projected metric and no error contributes no row, so an all-skipped run writes no file; the streaming lane keeps both rules so its CSV matches the batch writer.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    LAZY["Lazy-header rule (stage)"]:::stage -->|"file and header created at the first non-skipped row"| LANE["Streaming lane keeps both rules (stage)"]:::stage
    SKIP["Skip-empty rule (stage)"]:::stage -->|"a record with no projected metric and no error contributes no row"| NONE["An all-skipped run writes no file at all (result)"]:::out
    SKIP -->|"also kept by"| LANE
    LANE -->|"produces"| MATCH["CSV identical to the batch writer's (result)"]:::out
```

## 4. Per-record artifact set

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
    accTitle: Flowchart for the per-record artifact set
    accDescr: The artifacts.records selection chooses which of the six per-record formats the run writes.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    SRC["artifacts.records format selection (input)"]:::src -->|"selects formats for"| R["Per-request records (data)"]:::src
    R -->|"writes"| A1["records.jsonl (result)"]:::out
    R -->|"writes"| A2["raw.jsonl (result)"]:::out
    R -->|"writes"| A3["per-record CSV (result)"]:::out
    R -->|"writes"| A4["inputs.json (result)"]:::out
    R -->|"writes"| A5["outputs.json (result)"]:::out
    R -->|"writes"| A6["Parquet sidecar (result)"]:::out
```

## 5. Exporter emit order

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
    accTitle: Flowchart for the canonical exporter emit order
    accDescr: After the native-v2 report commits, the registry emits in ascending emit order with the exporter name breaking ties — every local file writer before any network uploader — and a failed local writer affects terminal run status while a failed uploader is advisory only.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    COMMIT["Committed aiperf-v2.json report (store)"]:::store -->|"finalized report fans out to"| REG["Exporter registry: ascending emit order, exporter name breaks ties (stage)"]:::stage
    REG -->|"emits in order"| O1["0 — genai-perf v1 (result)"]:::out
    O1 -->|"then"| O2["1 — server metrics (result)"]:::out
    O2 -->|"then"| O3["2 — timeslice (result)"]:::out
    O3 -->|"then"| O4["3 — accuracy CSV and accuracy JSONL, name tie-break (result)"]:::out
    O4 -->|"then"| O5["4 — server-metrics Parquet (result)"]:::out
    O5 -->|"then"| O6["5 — console text, ending with the accuracy prints (result)"]:::out
    O6 -->|"then"| U1["1000 — MLflow uploader, mlflow feature (result)"]:::out
    U1 -->|"then"| U2["1001 — W&B uploader, wandb feature (result)"]:::out
    REG -.->|"failure isolation"| FAIL["Sibling sinks never short-circuit: a primary local failure affects terminal run status; an uploader failure is logged, advisory only (result)"]:::out
```

File writers run before uploaders so an uploaded artifact bundle observes the
on-disk files. Console output comes near the end so it is the last thing a user
sees. Network exporters must bound their own shutdown latency, driving any
async I/O on a short-lived runtime of their own.

## 6. What each sink guarantees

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
    accTitle: Flowchart for what each report sink guarantees
    accDescr: Each sink pins a distinct contract — golden fixtures pin genai-perf v1 shapes, server metrics pin schema-versioned JSON and CSV with re-inferred units, the accuracy prints pin a fixed-width table at the end of the console document, and dry-run dataset analysis reuses the primary metrics schema.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    GP["genai-perf v1 exporter (result)"]:::out -->|"guarantees"| GP1["The primary metrics export; golden fixtures pin streaming and non-finite shapes (result)"]:::out

    SM["server metrics exporter (result)"]:::out -->|"guarantees"| SM1["JSON: schema 1.1, insertion-ordered fields, two-space indent, absent values omitted (result)"]:::out
    SM -->|"guarantees"| SM2["CSV: schema 1.0, LF comment headers, CRLF records, per-type stat columns, union-find label ordering, vertical clustering, transposed info section (result)"]:::out
    SM -->|"re-infers"| SM3["Units inferred from metric names and descriptions; the report's stored unit is intentionally ignored (result)"]:::out

    AC["Accuracy prints, tail of the end-of-run console document (result)"]:::out -->|"guarantees"| AC1["Fixed-width table: per-task rows in alphabetical task-id order, then one OVERALL row (result)"]:::out
    AC -->|"columns"| AC2["Task · Correct · Total · Unparsed · Accuracy, values in percent (result)"]:::out
    AC -->|"empty when"| AC3["No output when neither an overall population nor per-task rows exist (result)"]:::out

    DA["Dataset analysis sink, from --dry-run (input)"]:::src -->|"guarantees"| DA1["JSON: the full dataset analysis, pretty (result)"]:::out
    DA -->|"guarantees"| DA2["CSV: one row per distribution metric on the genai-perf stat-key columns, loading with the same schema as the primary metrics export (result)"]:::out
```

The server-metrics unit rule is a deliberate inversion worth remembering: the
exporter re-infers units from names and descriptions rather than trusting the
stored unit, because the exposition's own naming convention is the more reliable
signal for a foreign server's metrics. The accuracy prints are not their own
exporter: they are rendered as the tail of the end-of-run console document,
which is the only place the table appears.

## 7. Dry-run analysis rendering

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
    accTitle: Flowchart for dry-run analysis rendering
    accDescr: The dataset analysis renders as heavy-header plain-text tables through the shared console document renderer and as a self-contained static single-page HTML report; compact Unicode block bars keep the shape legible with no plotting dependency.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    AN["Dataset analysis result, from --dry-run (input)"]:::src -->|"rendered by"| TXT["Plain-text analysis renderer: heavy-header tables through the shared console document renderer (stage)"]:::stage
    TXT -->|"covers"| S1["Dataset shape (result)"]:::out
    TXT -->|"covers"| S2["Sequence lengths (result)"]:::out
    TXT -->|"covers"| S3["Turn-by-turn breakdown (result)"]:::out
    TXT -->|"covers"| S4["Prefix-cache reuse, including the realized-capacity sweep (result)"]:::out
    TXT -->|"covers"| S5["Execution timeline (result)"]:::out
    S4 -->|"drawn with"| BARS["Compact fixed-width Unicode block bars (result)"]:::out
    S5 -->|"drawn with"| BARS
    BARS -->|"so"| WHY["The shape reads at a glance with no plotting dependency (result)"]:::out

    AN -->|"rendered by"| HTML["Self-contained static single-page HTML report (result)"]:::out
```

Unicode block bars instead of a chart library is the right trade for a terminal
report: the shape of a concurrency timeline is legible immediately, and the
binary gains no plotting dependency.

## 8. Where the heavy sinks live

The exporter plane lives in the `aiperf-results` crate's `export` module. The
lightweight sinks (genai-perf, console text, timeslice, accuracy CSV, server
metrics, dataset analysis, capture) and the Parquet sink compile unconditionally.
The sinks with heavy dependency trees sit behind opt-in Cargo features of
`aiperf-results`: `mlflow` (the MLflow run sink), `wandb` (the Weights & Biases
sink) and `otel` (the OTLP live metrics sink). A build that does not select a
feature carries none of its HTTP, TLS or protobuf dependencies.

Native OTLP has no post-report exporter to register: its only registration is
the `otel_live` streaming service, which streams during execution, is sealed at
completion, and is released for a bounded final drain after the report commits.

## Code evidence

The records crate defines the record surface and a streaming lane that carries
byte parity and CSV rules; batch completion ordering is the
`(end_ns, global_dispatch_index, uuid)` tuple. Capture plans are validated
before any effect is applied. The exporter plane owns failure discipline and
registry ordering, with each sink declaring its canonical emit order — pinned
by a test — and the empty-registry failure policy stated as an explicit
contract. Sink-specific behavior lives in the server-metrics,
accuracy-console, dataset-analysis, analysis-text, and analysis-HTML modules,
with the genai-perf sink and golden fixtures alongside them. Native OTLP has
no post-report exporter, so its only registration is the `otel_live` streaming
service, which streams during execution.
