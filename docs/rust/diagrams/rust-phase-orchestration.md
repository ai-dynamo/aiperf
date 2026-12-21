---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Phase Orchestration Internals
---

# Phase Orchestration Internals

The `timing` module's `phase` submodule in `aiperf-workloads` drives warmup and profiling to completion. This
is the interior of the lifecycle summarized in
[Scheduling and Admission Architecture](rust-scheduling.md), plus the timing
policies that surround it.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

The invariant that makes it testable: transport, workload, scheduler, and ramp
ownership all sit behind `PhaseExecution`, so **the same driver works with real
HTTP, an HTTP mock, or an in-process simulated sink.**

## 1. Orchestrator: what survives a phase boundary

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
    accTitle: Flowchart for phase-boundary state ownership
    accDescr: A fresh runner per phase owns that phase's counters and lifecycle, while the shared runner factory owns long-lived execution state, so debt-draining capacity and deterministic sampler position survive phase boundaries without IPC.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ORCH["Phase orchestrator: ordered warmup then profiling, optional seamless overlap (stage)"]:::stage
    RUNNER["Fresh runner per phase (stage)"]:::stage
    PERPHASE["Per-phase state: counters and lifecycle (state)"]:::store
    FACTORY["Shared runner factory (stage)"]:::stage
    LONG["Long-lived execution state: conversation source, slot pools, cancellation policy, endpoint selector (state)"]:::store
    SURV["Debt-draining capacity and deterministic sampler position survive the boundary without IPC (result)"]:::out
    ORCH -->|"creates one per phase"| RUNNER
    RUNNER -->|"owns and resets"| PERPHASE
    FACTORY -->|"builds"| RUNNER
    FACTORY -->|"keeps"| LONG
    LONG -->|"carries across the boundary"| SURV
```

The split is the whole design. Per-phase state must reset (counters, lifecycle);
cross-phase state must not (a slot pool mid-drain, a sampler's position). Putting
the second group on the factory means the boundary is a fresh runner, not a
fresh world.

## 2. Runner: the exact ordering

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
    accTitle: Flowchart for the phase driver ordering
    accDescr: The phase driver runs one fixed order from configure to force completion, with transport, workload, scheduler, and ramp ownership behind one injected execution strategy.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    SEAM["Injected execution strategy: transport, workload, scheduler, and ramp ownership (seam)"]:::stage
    A["configure (driver step)"]:::stage -->|"then"| B["setup (driver step)"]:::stage
    B -->|"then"| C["start (driver step)"]:::stage
    C -->|"then"| D["progress (driver step)"]:::stage
    D -->|"then"| E["ramps (driver step)"]:::stage
    E -->|"then"| F["issuance (driver step)"]:::stage
    F -->|"then"| G["sending timeout / freeze (driver step)"]:::stage
    G -->|"then"| H["return grace (driver step)"]:::stage
    H -->|"then"| I["cancel (driver step)"]:::stage
    I -->|"then"| J["drain (driver step)"]:::stage
    J -->|"then"| K["force completion (driver step)"]:::stage
    SEAM -->|"injected once, used by every step"| A
```

Ramps start before issuance and progress reporting starts before ramps, so a
ramp's first step is already observable when the first request goes out.

## 3. Progress: synchronous mutation, async waits only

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
    accTitle: Flowchart for phase progress mutation and observation
    accDescr: Mutations apply synchronously on one single-threaded executor and republish a cross-thread counter mirror with plain atomic stores; only event waits are async, and one typed stats snapshot serves online and simulated runs.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    MUT["Counter and lifecycle mutations (input)"]:::src -->|"apply synchronously"| EXEC["One single-threaded phase executor (stage)"]:::stage
    EXEC -->|"republishes with plain atomic stores, single writer, no read-modify-write"| MIRROR["Cross-thread live-counter mirror (state)"]:::store
    WAIT["Event waits (input)"]:::src -->|"the only async path"| ONESHOT["One-shot notifications (stage)"]:::stage
    EXEC -->|"snapshots"| STATS["Typed phase-stats snapshot shared by online and simulated runs (contract)"]:::store
```

"Lock-free by serialization" describes the mutation path: correctness comes
from everything running on one executor, not from locks. The cross-thread
live-counter mirror is the one place atomics appear — the owning executor is
the only writer and republishes with plain stores, so readers on other threads
never take a lock or a read-modify-write.

## 4. Configuration stays a policy layer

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
    accTitle: Flowchart for the phase-configuration policy boundary
    accDescr: Phase configuration carries only lifecycle policy — durations, counts, grace, progress interval — while workload-specific arrival and dataset knobs stay behind the injected execution strategy.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    PC["Per-phase lifecycle configuration (input)"]:::src -->|"carries"| HAS["Durations, counts, grace, progress interval (state)"]:::store
    KNOBS["Workload-specific arrival and dataset knobs (input)"]:::src -->|"live behind, not in, the policy layer"| STRAT["Injected execution strategy (stage)"]:::stage
```

This is why adding a workload does not add a variant to a phase-config enum: the
strategy carries its own knobs.

## 5. Stop conditions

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
    accTitle: Flowchart for the ordered stop-condition chain
    accDescr: An ordered chain of pure predicates — lifecycle, DAG-child cancellation, then the configured request-count, session-count, and duration caps — decides whether the load generator may send more; the first refusal wins.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CANCEL["Controller stop or SIGINT, arriving as cancellation (input)"]:::src
    L["Lifecycle gate: blocks once cancelled or sending complete (condition)"]:::stage
    DAG["DAG-child cancellation gate (condition)"]:::stage
    RC["Request-count cap: --request-count (condition)"]:::stage
    SC["Session-count cap: --num-conversations (condition)"]:::stage
    DU["Duration cap (condition)"]:::stage
    Q{"May the load generator send more? (decision)"}
    STOP["Stop (result)"]:::out
    SEND["Send more (result)"]:::out
    CANCEL -->|"sets the cancelled flag checked by"| L
    L -->|"consulted first"| DAG
    DAG -->|"then"| RC
    RC -->|"then"| SC
    SC -->|"then"| DU
    DU -->|"all applicable conditions allow"| Q
    Q -->|"yes"| SEND
    Q -->|"first refusal wins"| STOP
```

Each condition is a pure, read-only predicate over a run-state snapshot and the
current time, and a cap joins the chain only when its limit is configured.
Controller stop and SIGINT are not separate conditions: they arrive as
cancellation, which the lifecycle gate checks. Two decisions share the chain —
may any turn be sent (every applicable condition must allow it), and the
stricter may a new session start.

## 6. Ramping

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
    accTitle: Flowchart for clock-driven ramp modes and curves
    accDescr: Discrete ramps ask the curve when to step and continuous ramps sample it on a fixed cadence; both force the exact authored target on natural completion, and every elapsed-time read and sleep goes through the injected clock.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    MODE{"Ramp mode (decision)"}
    D["Discrete: the curve says when to apply its next step (stage)"]:::stage
    C["Continuous: sample the curve on a fixed cadence (stage)"]:::stage
    EXACT["Force the exact authored target on natural completion (stage)"]:::stage
    FREEZE["Frozen last applied value (state)"]:::store
    CLK["Injected clock: same code path on real and virtual time (stage)"]:::stage
    CURVE["Authored ramp strategy (input)"]:::src
    LIN["linear (curve)"]:::stage
    EXP["exponential (curve)"]:::stage
    POI["poisson: the only stochastic curve (curve)"]:::stage
    MODE -->|"discrete"| D
    MODE -->|"continuous"| C
    D -->|"on natural completion"| EXACT
    C -->|"on natural completion"| EXACT
    MODE -->|"dropped or aborted"| FREEZE
    CLK -->|"every elapsed-time read and sleep"| D
    CLK -->|"every elapsed-time read and sleep"| C
    CURVE -->|"selects"| LIN
    CURVE -->|"selects"| EXP
    CURVE -->|"selects"| POI
```

Forcing the exact target on completion prevents a ramp from ending one step
short because the last interval was truncated — the authored endpoint value is
what the run should actually reach. The driver never reads a wall clock
directly, so real and virtual clocks share one code path.

## 7. Cancellation policy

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
    accTitle: Flowchart for per-request cancellation policy
    accDescr: One Bernoulli decision per request returns a fixed delay that the transport consumes only after the complete body is sent; warmup returns before any random draw, so it cannot perturb the reproducible profiling sequence.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ISSUE["Profiling request issuance (input)"]:::src -->|"one Bernoulli draw"| DECIDE["Cancellation decision (stage)"]:::stage
    DECIDE -->|"returns a fixed delay scalar"| TIMER["Post-send cancellation timer (stage)"]:::stage
    TIMER -->|"consumed only after the complete request body is sent"| TRANS["Transport send path (stage)"]:::stage
    TRANS -->|"preserves"| INV["Full-send timer invariant (result)"]:::out
    WARMUP["Warmup request issuance (input)"]:::src -->|"returns before any random draw"| PURE["Reproducible profiling sequence unperturbed (result)"]:::out
```

The warmup rule is a reproducibility guarantee hiding in a cancellation policy:
drawing during warmup would advance the RNG stream by a warmup-dependent amount
and change every profiling draw.

## 8. Multi-URL selection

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
    accTitle: Flowchart for multi-URL selection and session stickiness
    accDescr: The issuer advances the endpoint selector on turn zero only, and session state pins that index for every continuation turn, so a multi-turn conversation stays on one URL.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ISSUER["Turn issuer (stage)"]:::stage -->|"advances on turn zero only"| SEL["Endpoint selector policy: round-robin today, deliberately ignorant of turns and sessions (stage)"]:::stage
    SEL -->|"selected index"| SESS["Session state (state)"]:::store
    SESS -->|"pins the index for every continuation turn"| STICKY["One URL per multi-turn conversation (result)"]:::out
```

Keeping the selector ignorant of sessions is what lets further policies be added
behind the same seam without any of them re-implementing session stickiness —
stickiness lives in the session, once.

## 9. User-centric virtual history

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
    accTitle: Flowchart for user-centric virtual history
    accDescr: Deterministic virtual history spreads users across the session lifetime so cache pressure begins at steady state instead of averaging a cold-cache start against a warm-cache finish.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    T0["Run start (input)"]:::src -->|"deterministic virtual history"| AGES["Users placed at different session ages across the session lifetime (stage)"]:::stage
    AGES -->|"assigns the oldest age"| OLDEST["Oldest user: virtually done, replaced by a fresh user firing at run start (stage)"]:::stage
    AGES -->|"assigns the youngest age"| YOUNGEST["Youngest user: most turns remaining (stage)"]:::stage
    OLDEST -->|"fires at run start"| STAG["Staggered firing: users start and finish throughout the run (stage)"]:::stage
    YOUNGEST -->|"finishes last"| STAG
    STAG -->|"begins cache pressure at"| STEADY["Cache pressure begins at steady state (result)"]:::out
    KNOBS["Timing knobs: they set the cache pressure, so the exact formulas matter (input)"]:::src -->|"sets"| K1["stagger = 1 / rate: smallest gap between two users' first turns (rule)"]:::store
    KNOBS -->|"sets"| K2["turn gap = users / rate: per-user inter-turn gap (rule)"]:::store
    PURE["Pure math: no randomness, no clock, integer nanoseconds (stage)"]:::stage -->|"computes"| AGES
```

Starting every user at turn zero would produce a run whose first minutes measure
a cold KV cache and whose later minutes measure a warm one — two different
systems averaged together. Virtual history removes that transient by
construction.

## 10. Local task scheduling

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
    accTitle: Flowchart for clock-backed local task scheduling
    accDescr: Absolute, relative, and immediate tasks stay on the caller's single-threaded local task set, scheduled on an injected clock that supports real and deterministic execution.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    SCHED["Local task scheduler (stage)"]:::stage -->|"accepts"| KINDS["Absolute, relative, and immediate tasks (input)"]:::src
    KINDS -->|"stay on"| LOCAL["The caller's single-threaded local task set (stage)"]:::stage
    SCHED -->|"scheduled against"| CLK["Injected clock: real or deterministic execution (stage)"]:::stage
```

## Code evidence

- Orchestrator and factory-owned state: the phase orchestrator module.
- Runner ordering and the execution seam: the phase runner module.
- Progress and stats: the phase progress module (including the cross-thread
  live-counter mirror), plus the phase stats and observer modules.
- Phase config policy boundary: the phase configuration module.
- Lifecycle states and completion reasons: the phase lifecycle module.
- Stop chain: the timing stop module, which carries the canonical condition order.
- Ramping: the timing ramping module.
- Cancellation and the warmup RNG rule: the timing cancellation module.
- URL selection: the timing URL-selection module.
- User-centric math: the timing user-centric module.
- Local scheduler: the timing scheduler module.
