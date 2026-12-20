---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Virtual Time
---

# Virtual Time

AIPerf can run a benchmark with no sockets at all: the same workload loop,
observers, and report, driven by an integer-nanosecond virtual clock. This is
the virtual-time machinery the graph executor and dry-run harness share.

The reason virtual time is built the way it is: **`tokio::time` is 1 ms-granular
and would destroy the microsecond/nanosecond firing gates.** So time is not
tokio's timer wheel — it is a ns-exact `SimClock` advanced by an idle pump.

## 1. The discrete-event pump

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
    accTitle: Flowchart for the virtual-time discrete-event pump
    accDescr: The driver drains every task that can run at the current instant before advancing the virtual clock to the next scheduled event, and ends the run when no events remain.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    Driver["Virtual-time driver (stage)"]:::stage -->|"starts"| Drain["Poll the task set to quiescence: drain all same-instant work (stage)"]:::stage
    Drain -->|"checks the ready set"| Ready{"Any ready task? (decision)"}
    Ready -->|"yes"| Drain
    Ready -->|"no"| Advance["Fast-forward the clock to the next scheduled event (stage)"]:::stage
    Advance -->|"wakes"| Wake["Heap-ordered sleepers due at the new instant (stage)"]:::stage
    Wake -->|"re-polls"| Drain
    Advance -->|"checks the event heap"| Exhausted{"No further events? (decision)"}
    Exhausted -->|"yes"| Complete["Run complete (result)"]:::out
```

This is the offline discrete-event-simulation loop with tokio owning task
scheduling. Draining to quiescence before advancing is what makes "same instant"
mean something: every task that could run at time *T* runs before *T* becomes
*T+1*.

The dataflow itself is genuinely async — nodes are `spawn_local` tasks on a
current-thread runtime plus `LocalSet`. Each trace runs single-threaded, so its
state stays `Rc`/`RefCell` with no locks on the hot path; parallelism comes from
running many traces across threads, not from making one trace concurrent.

## 2. The obligation virtual time places on every body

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
    accTitle: Flowchart for the parking obligation under virtual time
    accDescr: A task that cannot proceed must park on the clock; spinning on a bare yield self-wakes the pump so time never advances, and the driver converts that hang into a clock-starved error.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    Park["A task that cannot proceed parks on the clock (rule)"]:::stage -->|"leaves the pump no ready work"| Advances["Pump advances virtual time (stage)"]:::stage
    Spin["Spinning on a bare yield (violation)"]:::stage -->|"self-wakes"| Repoll["Pump sees ready work and re-polls the same instant (stage)"]:::stage
    Repoll -->|"time never advances"| Wedge["A retry loop waiting on a timer it never lets mature wedges the run (stage)"]:::stage
    Wedge -->|"bounded by"| Bound["Clock-starved error instead of a hang (result)"]:::out
    Bound -->|"points at the fix"| Fix["Park on the clock, racing the expected notification (stage)"]:::stage
```

This is the single most important rule for anyone writing code that might run
under `SimClock`. `ClockStarved` is a diagnostic, not a remedy — it converts a
hang into an error so the offending body can be found.

## 3. Where else virtual time shows up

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
    accTitle: Flowchart for where virtual time is reused
    accDescr: One virtual clock serves graph execution, the dry-run harness, and transport tests; each clock carries its own driver discipline, and only virtual clocks accept an authored UTC epoch.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ClockAbs["Clock abstraction: now, sleep, drive (stage)"]:::stage
    ClockAbs -->|"selects"| Discipline{"Clock discipline (decision)"}
    Discipline -->|"virtual"| Sim["Virtual clock: deterministic event pump (stage)"]:::stage
    Discipline -->|"real"| Real["Real clock: monotonic wall-time reactor (stage)"]:::stage
    Sim -->|"paces"| Graph["Graph dataflow execution: nanosecond-exact firing gates (stage)"]:::stage
    Sim -->|"paces"| DryRun["Dry-run harness: socket-free virtual-clock runs (stage)"]:::stage
    Sim -->|"paces"| TransportTests["Transport tests: real transport over an injected in-memory carrier (stage)"]:::stage
    ClockAbs -->|"captures"| Anchor{"Authored UTC epoch? (decision)"}
    Anchor -->|"virtual: accepted with zero uncertainty"| VAnchor["Authored-epoch run anchor (store)"]:::store
    Anchor -->|"real: refused"| RAnchor["Real clock calibrates its own anchor from wall-time reads (result)"]:::out
```

Every transport exposes a connection-injection point above its dial
(`ConnectionManager`, `ChannelConnector`, `SocketProvider`), so a test can
substitute an in-memory carrier and run the **real** transport on virtual time —
see [Endpoint and Transport Architecture](rust-transport.md). That is the
difference between testing the transport and testing a mock of it.

## Code evidence

- Pump, granularity rationale, and the parking obligation: the core crate's
  clock driver.
- Clock seam and UTC anchor: the core crate's clock seam; the real clock's
  refusal of an authored epoch.
- Dry-run harness: the `aiperf` crate's dry-run test harness.
