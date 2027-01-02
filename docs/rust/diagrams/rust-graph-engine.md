---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Graph Engine Architecture
---

# Graph Engine Architecture

The `graph` module of `aiperf-workloads` is an async-dataflow workload driver: a DAG of requests with
fan-out/fan-in dependencies, where a node fires when its input channels are
ready rather than when a scheduler says so. This page is the subsystem detail
behind the graph half of section 4 and the graph policy of section 6 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

The crate stays independent of application backends. Live over-the-wire sinks
live in `aiperf-engine` over the prepared-endpoint seam, so neither the graph
engine nor its clock/measurement leaves acquire a backend dependency.

## 1. Compilation: authored input to graph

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
    accTitle: Flowchart for authored graph input compilation
    accDescr: Each authored source is acquired once and adapted into a graph catalog; lowering replaces the branch vocabulary with edges and channels and freezes one bundle of graph programs over a shared segment store.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    IN["Authored graph source: dag_jsonl · conditional_graph · weka_trace · dynamo_trace · aiperf_trace · tracelab · agent_recording · otel_genai · generated_agent (input)"]:::src -->|"opened once into private storage"| ACQ["Source acquisition (stage)"]:::stage
    ACQ -->|"hands the validated source to"| ADAPT["Format-specific adapter (stage)"]:::stage
    TOK["Tokenizer (input)"]:::src -->|"tokenizes content for"| ADAPT
    ADAPT -->|"builds"| CAT["Graph catalog: conversations, roots, interned segments (data)"]:::src
    CAT -->|"feeds"| LOWER["Lowering (stage)"]:::stage

    LOWER -->|"rewrites with"| L1["Post-turn branch becomes an out-edge from the declaring turn (rule)"]:::stage
    LOWER -->|"rewrites with"| L2["Pre-session SPAWN becomes a START entry before the root (rule)"]:::stage
    LOWER -->|"rewrites with"| L3["FORK child receives the parent's ordered prompt program (rule)"]:::stage
    LOWER -->|"rewrites with"| L4["SPAWN child starts with fresh context (rule)"]:::stage
    LOWER -->|"rewrites with"| L5["SPAWN_JOIN becomes a static requirement on every selected child's terminal channel (rule)"]:::stage

    L1 -->|"lowers into"| BUNDLE["Graph bundle: trace programs + shared frozen segment store + metadata (contract)"]:::store
    L2 -->|"lowers into"| BUNDLE
    L3 -->|"lowers into"| BUNDLE
    L4 -->|"lowers into"| BUNDLE
    L5 -->|"lowers into"| BUNDLE
```

Each adapter acquires its source exactly once; recorded-agent import retains
no-follow descriptors until the selected contents are copied into private
scratch. Lowering deletes the credit protocol and replaces it with edges and
channels. `SPAWN_JOIN` becoming a static requirement on each selected child's
terminal channel is the specific reason fan-in cannot be satisfied early: the
channel store owns the join, so there is no separate join bookkeeping to get
wrong.

Every static prompt item keeps the dense `aiperf_core::model::exchange::endpoint::Handle` from
the input adapter's one shared store. No graph-private content arena and no
alternate `Dataset` conversion is built, which is what lets graph and dataset
execution share interning and body materialization.

## 2. Validation gates before execution exists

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
    accTitle: Flowchart for graph validation gates before execution exists
    accDescr: Execution validation refuses graph cycles and unsafe timing while inspection validation refuses unsafe timing only, so a cycle stays inspectable; scheduler construction then admits anchored fan-in except a START edge anchored on an event START cannot produce.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    B["Graph bundle (contract)"]:::store -->|"feeds"| V{"Consumer (decision)"}
    V -->|"execution"| VE["Execution validation: refuses graph cycles and non-finite or out-of-range timing (stage)"]:::stage
    V -->|"graph validate · explain · visualize"| VI["Inspection validation: refuses unsafe timing only, cycles stay inspectable (stage)"]:::stage

    VE -->|"admits a valid graph to"| SCH["Scheduler construction (stage)"]:::stage
    SCH -->|"checks"| AF{"Edge anchor (decision)"}
    AF -->|"START anchored on dispatch or first token"| R1["Refused: no completion event exists to anchor on (result)"]:::out
    AF -->|"any anchored fan-in shape with real events"| OK["Adjacency view over static edges, shared by every trace (stage)"]:::stage

    VI -->|"reports"| REPORT["Structural finding reported to the user (result)"]:::out
```

The two validation entry points differ on purpose. Execution refuses a cycle
outright; inspection keeps it so `graph validate` can report *where* the cycle
is instead of failing with a generic parse error. Both refuse timing values
that cannot survive a serialization boundary — anchors must be finite and fit
signed `i64` nanoseconds.

`Scheduler` holds no per-trace state. It is a pure adjacency view over static
edges, split by anchor kind, so one instance is shared by every concurrently
executing trace; mutable state lives on `TraceContext`. A target may combine
anchor kinds, or receive several dispatch-anchored edges. Construction admits
them; the executor, not construction, guarantees that every one of their
deadlines is measured from an event that actually happened.

## 3. Execution: firing gates and channel state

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
    accTitle: Flowchart for graph firing gates and channel state
    accDescr: A node fires only when its input channels are ready, a dispatch-anchored target has every in-edge event, and its edge-delay gate has elapsed; the reply is appended to a versioned per-channel log, so successors splice it in a deterministic write order.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    subgraph Trace["One trace on one owning worker thread (ownership boundary)"]
        CTX["Per-trace mutable state: single-threaded, lock-free (store)"]:::store
        STORE["Channel store: append-only versioned log linearized by one sequence counter (store)"]:::store
    end

    READY["Input channels ready (data)"]:::src -->|"signals readiness to"| BARRIER["In-edge event barrier: a dispatch-anchored target waits for every dispatch, completion and first-token event (stage)"]:::stage
    BARRIER -->|"hands the complete event set to"| GATE["Firing gate (stage)"]:::stage
    GATE -->|"honors"| G1["Completion-anchored edge delay (gate)"]:::stage
    GATE -->|"honors"| G2["Start-anchored edge delay (gate)"]:::stage
    GATE -->|"honors"| G3["First-token-anchored edge delay (gate)"]:::stage
    GATE -->|"honors"| G4["Minimum-start edge delay (gate)"]:::stage
    GATE -->|"honors"| G5["Node-level minimum start with compress / ignore overrides (gate)"]:::stage

    G1 -->|"releases"| FIRE["Node fires (stage)"]:::stage
    G2 -->|"releases"| FIRE
    G3 -->|"releases"| FIRE
    G4 -->|"releases"| FIRE
    G5 -->|"releases"| FIRE

    FIRE -->|"materializes the prompt with"| MAT["Prompt materializer: static segment content plus dynamic replies cloned from channels (stage)"]:::stage
    MAT -->|"dispatches through"| SINK["Dispatch sink: dialect body encoding and reply parsing (stage)"]:::stage
    SINK -->|"writes the reply to"| REPLY["Node output channel append (data)"]:::src
    REPLY -->|"appends to"| STORE
    STORE -->|"serves ordered writes to"| SUCC["Successors splice the reply (stage)"]:::stage
    SINK -->|"reports dispatch measurements to"| MEAS["Trace measurement collector (result)"]:::out
```

Channel values are cloned `ChanVal`s appended to a versioned log, never
mutated in place. Readers capture per-channel versions and reducers consume
them in `(write_seq, writer_node_id)` order, which is what makes a fan-in
deterministic regardless of the order replies actually arrived.

The in-edge event barrier matters because a node's scheduling event and its
firing-gate deadlines can come from different edge anchors. A completion-
triggered sibling can schedule a target before a dispatch-triggered predecessor
dispatched. The target parks on that predecessor's dispatch — and on every
completion-anchored predecessor's finish — so the gate's maximum is taken over
recorded events, never over the subset that happened to exist when the node
woke.

Materialization splices segment and channel message wires as stored bytes; a
raw message array is split by a validating parse that preserves each entry's
original bytes. Neither path re-serializes content that was already
serialized.

## 4. Placement: the trace is the unit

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
    accTitle: Flowchart for whole-trace placement
    accDescr: The coordinator places one complete trace program on a single worker, which owns every firing gate, branch, join, channel version, and reply splice for that trace; node turns never cross the boundary.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    COORD["Coordinator (stage)"]:::stage -->|"submits one complete trace program"| SUBMIT["Placement boundary (stage)"]:::stage
    SUBMIT -->|"executes on"| P1["Local execution (stage)"]:::stage
    SUBMIT -->|"places on"| P2["Thread-per-core worker (stage)"]:::stage
    SUBMIT -->|"serializes commands to"| P3["Remote worker (stage)"]:::stage

    P1 -->|"assigns the trace to"| OWN["One selected worker owns the whole trace: firing gates, branches, joins, channel versions, reply splices (stage)"]:::stage
    P2 -->|"assigns the trace to"| OWN
    P3 -->|"assigns the trace to"| OWN
    OWN -->|"guarantees"| NEVER["Node turns never cross the placement boundary (result)"]:::out
```

Placing whole traces rather than nodes is the design decision that keeps the
channel store single-threaded and lock-free. A node-level placement would have
to synchronize channel versions across threads on the hot path; a trace-level
placement means each trace's tasks all run on one thread, so `RefCell` is
sufficient and correct.

Driver specifications that travel with a program at a placement boundary are
serializable DTOs describing a driver or environment recipe. They deliberately
carry no opened process, host path, or trait object.

## 5. Workload policy around the executor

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
    accTitle: Flowchart for workload policy around the graph executor
    accDescr: Arrival pacing, root-session admission, phase observation, node policy, and failure behavior are independent policies, and every admitted trace dispatches through the one trace executor.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ARRIVAL["Arrival pacing: first trace at run start, late targets keep their absolute schedule (stage)"]:::stage -->|"paces"| ADMIT["Root-session admission (stage)"]:::stage
    ADMIT -->|"admits the trace to"| EXEC["Trace executor (stage)"]:::stage
    POLICY["Node policy (stage)"]:::stage -->|"governs"| EXEC
    OBS["Phase observation (stage)"]:::stage -->|"observes"| EXEC
    FAIL["Run-failure behavior (stage)"]:::stage -->|"bounds"| EXEC
    EXEC -->|"produces"| ART["Replay artifacts and graph raw records (result)"]:::out
```

Arrival pacing, admission, phase observation, node policy, and failure
behavior are independent traits, and every admitted trace still dispatches
exclusively through the one `TraceExecutor`. The module implements no second
benchmark or backend path — that constraint is what keeps graph runs
measurable by the same metrics pipeline as scheduled runs.

The graph arrival policy is the `AtStart` + `KeepAbsolute` corner of the
shared arrival seam: a trace's first turn arrives at run start, and a late
target is honored with a catch-up burst because the recorded schedule is the
plan.

## 6. Local inspection, without an endpoint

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
    accTitle: Flowchart for local graph inspection without an endpoint
    accDescr: The graph inspection commands lower the selected built-in input exactly once and inspect the retained resolved graph, so what is inspected is exactly what would execute.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLI["aiperf graph validate · explain · visualize (input)"]:::src -->|"lowers once"| LOWER["Lowering of the selected built-in input (stage)"]:::stage
    LOWER -->|"retains"| RETAIN["Resolved graph (store)"]:::store
    RETAIN -->|"inspected by"| INSPECT["Inspection seam (stage)"]:::stage
    INSPECT -->|"renders"| OUT["Structural findings · explanation · visualization (result)"]:::out

    CLI -. "needs none of" .-> NO["Python, endpoint, server, or graph execution (absent)"]:::out
```

`graph validate|explain|visualize` are local-only surfaces over the same
lowering the profile path uses. They are not a second parser: the inspection
contract is that what you inspect is exactly what would execute.

## Code evidence

The crate contract and its backend independence live in the `graph` module of
`aiperf-workloads`, which also owns the source input adapters and their
single-acquisition behavior, including recorded-agent import. The sibling
format adapters live in the same crate, and the built-in graph format set is
defined in the core crate's workload-kind configuration.

Bundle, config, and warning facts, together with the two validation entry
points, live in the core crate's graph input model. Lowering rules, catalog
shape, and shared handles live in the workloads graph lowering, and graph shape
with edge anchors lives in the core graph model. Scheduler adjacency with its
START-anchor admission check, executor firing gates, channel store
linearization and per-trace context, materialization over stored bytes, the
dispatch seam, the placement boundary, and workload policy composition all live
in the workloads graph module, as does the inspection seam. The `aiperf graph`
CLI surface lives in the `aiperf` crate.
