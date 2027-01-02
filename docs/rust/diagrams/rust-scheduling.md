---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Scheduling and Admission Architecture
---

# Scheduling and Admission Architecture

This is the subsystem detail behind sections 6, 7, and 8 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): how a
resolved phase configuration becomes admitted, dispatched, and eventually
drained work, and which component owns each decision.

Two rules make the rest of the design follow. First, workload policy decides
when a turn may exist; transport never does. Second, every time value —
arrival targets, think time, grace deadlines, measurement stamps — flows
through the injected `Clock`, so the same policy code runs on wall time and on
deterministic virtual time.

## 1. The timing plane's trait families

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
    accTitle: Flowchart for the timing plane's policy families
    accDescr: Every scheduling decision is computed from an injected clock; the timing plane owns policy only, and the interval and slot admission primitives belong to the adaptive-control leaf.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLOCK["Clock abstraction: now + sleep (stage)"]:::stage

    subgraph Plane["Timing plane: injected policy, no wall-time reads (ownership boundary)"]
        ARR["Arrival policy: first arrival + when-behind (stage)"]:::stage
        GATE["Shared rate-admission gate (stage)"]:::stage
        RAMP["Clock-driven ramping (stage)"]:::stage
        RAMPSERIES["Rate-ramp progression series (stage)"]:::stage
        STOP["Run stop conditions (stage)"]:::stage
        CANCEL["Per-request cancellation policy (stage)"]:::stage
        URL["Endpoint URL selection (stage)"]:::stage
        UC["Per-user schedule math (stage)"]:::stage
        SCHED["Phase-local task scheduler (stage)"]:::stage
        PHASE["Phase lifecycle, progress, execution, orchestration (stage)"]:::stage

        subgraph Leaf["Adaptive-control leaf owns these primitives (ownership boundary)"]
            INT["Inter-arrival interval generation (store)"]:::store
            SLOT["Concurrency slot pools (store)"]:::store
        end
    end

    RUNTIME["Workload runtime policies (result)"]:::out

    CLOCK -->|"supplies now + sleep"| Plane
    Plane -->|"paces and admits work for"| RUNTIME
```

`intervals` and `slots` physically live in the `adaptive` module alongside the
actuator that turns them; the `timing` module neither declares nor re-exports them,
and consumers import `IntervalGenerator` / `SlotPool` from
the `adaptive` module directly. That co-location is deliberate: the thing
that adjusts a rate and the thing that generates arrivals from it are one
concern.

## 2. Absolute arrival policy, named rather than reimplemented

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
    accTitle: Flowchart for absolute arrival policy
    accDescr: Two pacing loops compute the same next absolute target and differ only on when the first arrival is due and on what to do when a target is already past.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    PREV["Previous target or run start (input)"]:::src -->|"paces the next draw from"| DRAW["Inter-arrival draw (stage)"]:::stage
    DRAW -->|"produces"| TARGET["Next absolute target (data)"]:::src

    FA{"First-arrival policy (decision)"} -->|"graph trace: arrival 0 due at run start"| T0["First arrival at start (data)"]:::src
    FA -->|"scheduled: arrival 0 due one interval in"| T1["First arrival one interval in (data)"]:::src

    TARGET -->|"checks the target against now"| LATE{"Target already in the past? (decision)"}
    LATE -->|"graph trace: keep absolute"| BURST["Honor the schedule; burst to catch up (stage)"]:::stage
    LATE -->|"request rate: bounded re-anchor"| BOUND["Keep absolute inside the catch-up window; re-anchor beyond it (stage)"]:::stage
```

Two live loops pace arrivals — the scheduled request-rate workload and the
graph interval arrival — and both compute the same quantity. They differ on exactly two axes, so those axes are named
types rather than three subtly divergent loop shapes.

The scheduled loop refines the second axis: wake-up lag inside
`AIPERF_TIMING_MAX_CATCHUP_SECONDS` (default 0.01s, finite `0..=10`) keeps the
absolute target so pacing does not drift, and lag beyond it re-anchors so a
stalled thread cannot fire a burst.

Draw timing is observable when a generator is shared with a live ramp actuator,
so a loop must preserve whether it draws at the head or the tail of an iteration
and whether closed-loop backpressure peeks the next target. That is a real
coupling, not an implementation detail.

## 3. Four workload policies, one admission seam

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
    accTitle: Flowchart for workload-policy admission convergence
    accDescr: Four workload policies each own a different scarce resource and converge on one admission seam that hands admitted turns to the dispatch owner.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    subgraph RR["Request-rate policy: continuation priority (ownership boundary)"]
        TICK["One interval tick (stage)"]:::stage -->|"admits at most one turn"| Q{"Continuation queued? (decision)"}
        Q -->|"yes"| CONT["FIFO continuation wins; may wait for prefill capacity (stage)"]:::stage
        Q -->|"no"| NEW["Cached first turn of a new sampled session; nonblocking admission (stage)"]:::stage
        CONT -->|"held under"| SG["Session guard: turn 0 through final return (store)"]:::store
        NEW -->|"held under"| SG
        SG -->|"then under"| PG["Prefill guard: issue through first meaningful token; terminal return is the no-token fallback (store)"]:::store
    end

    subgraph UCW["User-centric policy: per-user open loop (ownership boundary)"]
        PLAN["User-centric plan with virtual-history steady-state seeding (stage)"]:::stage -->|"seeds"| HEAP["Deterministic absolute spawn heap (store)"]:::store
        HEAP -->|"spawns each user at its absolute time"| PACE["Continuation pacing: max(now, previous send + turn gap) (stage)"]:::stage
        PACE -->|"optionally holds"| USLOT["Session slot: turn 0 through final response (store)"]:::store
    end

    subgraph FS["Fixed-schedule policy: trace timing with integrated phase bounds (ownership boundary)"]
        SORT["Validate and stable-sort first-turn timestamps (stage)"]:::stage -->|"anchors"| ZERO["Schedule zero: auto-offset or explicit start offset (store)"]:::store
        ZERO -->|"schedules"| SEQ["Sequential first-turn issue in schedule order (stage)"]:::stage
        SEQ -->|"paces continuations by"| PREC["Continuation precedence: absolute timestamp_ms, then relative delay_ms, then immediate (stage)"]:::stage
    end

    subgraph GW["Graph policy: firing gates (ownership boundary)"]
        READY["Node fires when its input channels are ready (stage)"]:::stage
    end

    RR -->|"admits turn"| ISSUE["Admission seam: the scheduled runtime issues the turn (stage)"]:::stage
    UCW -->|"admits turn"| ISSUE
    FS -->|"admits turn"| ISSUE
    GW -->|"fires ready node"| ISSUE
    ISSUE -->|"hands off"| DISPATCH["Turn dispatch owner (stage)"]:::stage
```

Each policy owns a different scarce thing. Request rate rations arrivals and
protects prefill; user-centric rations users and paces each one's own session;
fixed schedule rations nothing itself because the trace already specifies
arrival — it enforces no stop bounds locally, though the shared phase dispatch
tracker still refuses a turn once a stop bound (requests, duration) is reached;
graph execution rations nothing globally because readiness is structural.

The continuation-priority rule in the request-rate workload is worth stating
plainly: a returned request's queued continuation always beats a new session's
first turn. A continuation already owns a session slot, so it may block on
prefill capacity; a new session's admission must not, or the arrival process
itself would be distorted by downstream backpressure.

## 4. Phase lifecycle, stop bounds, and staged drain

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
stateDiagram-v2
    accTitle: State diagram for the phase lifecycle
    accDescr: A phase moves from creation through issuing and closed issuance to completion; stopping never skips a state.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    state "Created: not yet issuing (stage)" as CREATED
    state "Started: issuing and reporting progress (stage)" as STARTED
    state "Sending complete: issuance closed (stage)" as SENT
    state "Complete: returns finalized (result)" as DONE
    [*] --> CREATED: phase created
    CREATED --> STARTED: issuance and progress reporting begin
    STARTED --> SENT: stop bound, duration deadline, controller stop, or SIGINT
    SENT --> DONE: returns handled and finalized
    DONE --> [*]: phase finalized
    class CREATED,STARTED,SENT stage
    class DONE out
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
    accTitle: Flowchart for staged phase drain
    accDescr: Stopping is staged from closed admission to drained returns to forced cancellation after grace, and the completion reason records which stage ended the phase.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    STOP["Sending closed (stage)"]:::stage -->|"prevents future admission"| CANCELT["Cancel pending timers (stage)"]:::stage
    CANCELT -->|"then"| DRAIN["Drain in-flight requests (stage)"]:::stage
    DRAIN -->|"checks the return grace deadline"| G{"Return grace deadline elapsed? (decision)"}
    G -->|"no"| DONE["Completed cleanly (result)"]:::out
    G -->|"yes"| CANCELR["Cancel active work (stage)"]:::stage
    CANCELR -->|"checks the cancellation-drain deadline"| D2{"Cancellation-drain deadline elapsed? (decision)"}
    D2 -->|"no"| GT["Grace timeout (result)"]:::out
    D2 -->|"yes"| FC["Forced completion: stuck-request backstop (result)"]:::out
    DONE -->|"summarized as"| STATS["Phase statistics and completion reason (result)"]:::out
    GT -->|"summarized as"| STATS
    FC -->|"summarized as"| STATS
```

`PhaseCompletionReason` distinguishes `Completed`, `GraceTimeout`, `Cancelled`,
`ForceCompleted`, and `Failed`, and the lifecycle snapshot carries separate
`timeout_triggered`, `grace_period_timeout_triggered`, and
`cancel_drain_timeout_triggered` flags. That granularity exists so a report can
never present a user cancellation as a grace timeout, or a forced completion as
a clean drain.

Stopping is staged rather than atomic. Preventing future admission, draining,
and force-cancelling are three separate steps with their own deadlines, because
collapsing them would either truncate in-flight measurement or let one stuck
request hold the run open indefinitely.

## 5. Local dispatch modes: who owns admission across worker threads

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
    accDescr: With more than one worker, admission is owned by a static partition or by one globally ordered issuer, trading throughput for fidelity to the authored load.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    W{"Worker count (decision)"}
    W -->|"one"| CO["Co-located worker sink on the coordinator's current-thread runtime and local task set (stage)"]:::stage
    W -->|"more than one: runtime.dispatch selects"| MODE{"Dispatch mode (decision)"}

    MODE -->|"independent"| IND["Static 1/W partition of budget, concurrency, and rate (stage)"]:::stage
    MODE -->|"centralized (default)"| CEN["One issuer stamps global order and routes identity-only credits (stage)"]:::stage

    IND -->|"aggregate is approximate"| AGG1["Union of W renewal processes (result)"]:::out
    CEN -->|"aggregate is exact and faithful"| AGG3["Authored inter-arrival distribution reproduced (result)"]:::out
```

The two modes trade fidelity against throughput. `independent` is fastest and
diverges further from the authored arrival pattern as worker count grows.
`centralized` recovers exact aggregate concurrency and rate and the authored
inter-arrival distribution, because a single issuer needs no cross-thread
admission gate at all — it enforces the whole worker-group-local cap directly.

`centralized` is a router, not a shared queue workers pull from: the issuer
picks a specific worker and sends to it. Least-loaded sticky routing is the
sole worker-assignment policy (there is no `WorkerRouting` knob), so which
worker a NEW session lands on is a load-balancing choice, not a deterministic
one — only a session's continuations are deterministic, via the sticky
binding its first turn creates.

## 6. Credit routing and the worker thread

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
    accTitle: Flowchart for centralized credit routing and the worker thread
    accDescr: One issuer routes identity-only credits through unbounded per-worker channels; each worker materializes inline, runs the turn on its local task set, and reports first token and credit return out of band.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ISSUER["Single issuer (stage)"]:::stage -->|"selects a worker: least-loaded with sticky session binding"| PICK["Credit router (stage)"]:::stage
    PICK -->|"reserves"| LEASE["Credit lease lifecycle: accepted, then running, then terminal (store)"]:::store
    LEASE -->|"routes the credit through"| CH["Unbounded per-worker channel (stage)"]:::stage

    subgraph Worker["Worker OS thread (ownership boundary)"]
        RT["Current-thread runtime with I/O and time enabled (stage)"]:::stage -->|"hosts"| LS["Local task set (stage)"]:::stage
        LS -->|"applies"| CFG["Configure: anchor the run origin and build one metrics observer on the same origin (stage)"]:::stage
        LS -->|"materializes the credit inline first"| MATINLINE["Inline credit materialization: routed order, never raced (stage)"]:::stage
        MATINLINE -->|"then spawns"| SPAWN["Turn job on the worker-local sink (stage)"]:::stage
        LS -->|"stops accepting; finalizes when the spawned-job set empties"| DRAINW["Worker drain (stage)"]:::stage
    end

    CH -->|"delivers credit"| Worker
    Worker -->|"reports first token and credit return out of band on one shared stream"| REPORTS["Credit reports (result)"]:::out
    REPORTS -->|"returns credit"| ISSUER
```

Two details in the worker loop are load-bearing. Materialization runs inline
before the job is spawned, because a conversation's session is stateful and its
turns must be built in routed order rather than raced by concurrent tasks. And
`Configure` sets the sink's run origin and constructs the observer with the same
`origin_ns`, because the sink is built with a placeholder origin of 0 — the true
origin is not known until after backend startup, and a mismatch would offset
every TTFT and ITL by the setup duration.

The least-loaded sticky router keeps a sticky binding per correlation id, created only for
a non-final turn and evicted on the final turn. Without the eviction the map
grows one entry per session for the life of the run and each worker's
`active_sessions` ratchets upward, permanently biasing placement toward whichever
worker took fewest sessions early.

## 7. Adaptive feedback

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
    accTitle: Flowchart for the adaptive feedback loop
    accDescr: The adaptive kernel is a closed loop that turns the same interval and slot admission primitives the static path uses rather than introducing a parallel scheduling path.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    RECORDS["Completed records from the live fan-out (data)"]:::src -->|"feeds"| SAMPLER["Shared assessment-window sampler (stage)"]:::stage
    SAMPLER -->|"assesses windows for"| SLA["SLA tracking and step detection (stage)"]:::stage
    SLA -->|"drives"| ACT["Control actuators (stage)"]:::stage
    ACT -->|"retargets"| IG["Inter-arrival interval generator (store)"]:::store
    ACT -->|"resizes"| SP["Concurrency slot pool and user target (store)"]:::store
    IG -->|"paces"| LOOP["Live workload loop (stage)"]:::stage
    SP -->|"admits into"| LOOP
    LOOP -->|"produces"| RECORDS
```

The adaptive kernel is a closed loop over the same admission primitives the
static path uses: it turns the interval generator and slot pool rather than
introducing a parallel scheduling path. That is why `intervals` and `slots` live
with the actuator, and why a workload can expose a passive user-control snapshot
without knowing whether anything is actually driving it.

## Code evidence

- Timing plane seam inventory: the timing module's public seam surface.
- Absolute arrival policy and bounded re-anchor: the arrival policy's
  bounded re-anchor and the request-rate scheduler.
- Request-rate continuation priority and guards: the request-rate scheduler's
  continuation priority and its admission guards.
- User-centric pacing: the user-centric scheduler's pacing and share
  reconstruction.
- Fixed-schedule replay: the fixed-schedule scheduler path.
- Workload and admission seams: the scheduled workload's admission and
  completion seams.
- Phase lifecycle states and completion reasons: the timing phase lifecycle.
- Dispatch-mode contracts: the dispatch configuration model.
- Worker placement, credit lease, and worker loop: the centralized router's
  placement and credit-lease logic, the turn-execution worker loop, and its
  report lifecycle.
- Worker sink and builder seams: the turn-execution worker sink and builder
  seams.
