---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Adaptive Control Architecture
---

# Adaptive Control Architecture

The `adaptive` module of `aiperf-workloads` is an SLA-driven closed loop that finds the load a server
can sustain. It expands the adaptive-feedback section of
Scheduling and Admission Architecture.

The controller is transport-neutral: observations enter through `WindowSampler`,
time comes from `Clock`, and every mutable load knob sits behind
`ControlActuator`. The same controller drives live HTTP, a socket-backed mock,
or an in-process simulated sink **without branching on execution mode** — which
is what makes an adaptive run testable under virtual time.

Each figure names elements by architectural role; the code symbols behind them
are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. Why `slots` and `intervals` live here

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
    accTitle: Flowchart for admission-primitive ownership
    accDescr: The slot pool and interval generator live beside the adaptive actuator that turns them; consumers import both directly from the adaptive kernel instead of through a timing-plane re-export.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    subgraph KERNEL["Adaptive control kernel (ownership)"]
        ACT["Rate and concurrency actuator (stage)"]:::stage
        SLOTS["Concurrency slot pool, debt-draining (store)"]:::store
        INTS["Inter-arrival interval generator, seeded (stage)"]:::stage
        ACT -->|"turns"| SLOTS
        ACT -->|"turns"| INTS
    end
    CONSUMERS["Timing-plane and runtime consumers (stage)"]:::stage
    CONSUMERS -->|"imports directly"| SLOTS
    CONSUMERS -->|"imports directly"| INTS
```

Co-locating the actuator with what it actuates is the reason these two modules
are not in the `timing` module with their siblings. Consumers import `SlotPool` and `IntervalGenerator` directly from the `adaptive`
module, and the engine reaches the module's shared types through its private
`crate::adaptive` alias.

## 2. The closed loop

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
    accTitle: Flowchart for the adaptive closed control loop
    accDescr: Each assessment period the controller takes a tumbling window of completed requests, evaluates the SLA filters, moves one load knob through the actuator, and asks the issuer to stop once terminal.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    OBS["Live measurement observer (stage)"]:::stage -->|"tees returned-request observations into"| WS["Tumbling window sampler (store)"]:::store
    CLOCK["Run clock (stage)"]:::stage -->|"paces one assessment period"| TASK["Assessment task (stage)"]:::stage
    WS -->|"supplies completed aggregates, retains in-flight state"| EVAL["SLA filter evaluation (stage)"]:::stage
    TASK -->|"takes the next tumbling window"| EVAL
    EVAL -->|"window verdict"| CTRL["Adaptive controller (stage)"]:::stage
    CTRL -->|"adjusts one knob through"| ACT["Control actuator (stage)"]:::stage
    ACT -->|"moves"| KNOB["Live load knobs: session concurrency · prefill concurrency · request rate · target users (stage)"]:::stage
    KNOB -->|"changes the load under measurement"| OBS
    CTRL -->|"checks termination"| TERM{"Terminal? (decision)"}
    TERM -->|"yes"| ASK["Ask the issuer to stop (result)"]:::out
    TERM -->|"no: next assessment period"| TASK
```

Two window rules carry weight. Admitting a request only at terminal return means
a window describes *completed* work, not optimistic in-flight work. Retaining
in-flight state across `take` means a request straddling a window boundary is
counted once, in the window it finishes in, rather than dropped or
double-counted.

## 3. The controller state machine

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
    accTitle: State diagram for the adaptive controller lifecycle
    accDescr: Discovery finds the SLA boundary, sustain holds load at it with one recovery allowance, and either phase reaches complete on a terminal verdict.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    state "Discover (stage)" as Discover
    state "Sustain (stage)" as Sustain
    state "Complete (result)" as Complete
    [*] --> Discover: run starts
    Discover --> Sustain: SLA boundary found
    Sustain --> Complete: terminal
    Discover --> Complete: terminal
    Complete --> [*]: run ends
    class Discover stage
    class Sustain stage
    class Complete out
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
flowchart TB
    accTitle: Flowchart for window verdict handling
    accDescr: A passing window advances and records the boundary candidate; a failing window fixes the boundary at the last passing value in discovery or spends the single recovery in sustain; an inconclusive window changes nothing.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    W{"Window verdict (decision)"}
    W -->|"pass"| P["Advance; record the last passing value (stage)"]:::stage
    W -->|"fail"| F{"Controller phase (decision)"}
    F -->|"discover"| B["Boundary is the last passing value (result)"]:::out
    F -->|"sustain"| R["Spend the one allowed recovery (stage)"]:::stage
    R -->|"judges the next window"| NEXT{"Next window (decision)"}
    NEXT -->|"pass"| RESET["Recovery allowance resets (stage)"]:::stage
    NEXT -->|"fails again"| TERM["Controller terminates (result)"]:::out
    W -->|"inconclusive"| NC["No control state changes (result)"]:::out
```

An inconclusive window changing nothing is the important rule: a window with too
few samples to judge must not be read as a pass (which would ramp into a wall) or
as a fail (which would stop early at a phantom boundary).

The single recovery in `sustain` acknowledges that a server near its limit will
occasionally miss a window without having actually degraded; requiring two
consecutive failures avoids terminating on noise.

## 4. SLA filters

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
    accTitle: Flowchart for SLA filter evaluation
    accDescr: Metric families with aliases, unit conversion, defined empty-TTFT and empty-ITL behavior, goodput quality gates, and comparison operators combine into one pass, fail, or inconclusive verdict per window.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    F["Configured SLA filters (input)"]:::src -->|"name"| M["Metric families and aliases (stage)"]:::stage
    F -->|"convert units with"| U["Nanosecond-to-millisecond conversion (stage)"]:::stage
    F -->|"define"| E["Empty-TTFT and empty-ITL behavior (stage)"]:::stage
    F -->|"gate on"| G["Goodput quality gates (stage)"]:::stage
    F -->|"compare with"| O["Comparison operators (stage)"]:::stage
    M -->|"feed"| EVAL["Window evaluation (stage)"]:::stage
    U -->|"feed"| EVAL
    E -->|"feed"| EVAL
    G -->|"feed"| EVAL
    O -->|"feed"| EVAL
    EVAL -->|"yields"| V["pass / fail / inconclusive (result)"]:::out
```

Empty TTFT and ITL need defined behavior because a non-streaming or fully-failing
window legitimately has none — and "no samples" must not silently evaluate as
"zero latency, passes".

## 5. Step policies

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
    accTitle: Flowchart for adaptive ramp step policies
    accDescr: Fixed-percent steps never round to zero; SLA-margin steps scale by the tightest filter's headroom and clamp at both ends.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    S{"Step policy (decision)"}
    S -->|"fixed percent"| FP["Step = max(1, ceil(current × percent / 100)) (stage)"]:::stage
    S -->|"SLA-margin scaling"| MS["Step = base_step × clamp(floor(margin × max_step_multiplier), 1, max_step_multiplier) (stage)"]:::stage
    HEADROOM["Tightest filter's normalized headroom (input)"]:::src -->|"sets the margin for"| MS
    FP -->|"never rounds to zero"| PROGRESS["Forward progress at small current values (result)"]:::out
```

Scaling by the tightest filter's headroom is what makes the ramp fast while far
from any limit and cautious as the first constraint approaches. Clamping at both
ends keeps a single noisy margin from producing either a zero step or a wild
jump.

## 6. `SlotPool`: a semaphore whose limit moves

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
    accTitle: Flowchart for the debt-draining concurrency slot pool
    accDescr: Increasing the limit cancels debt first; decreasing it drains available slots and records the shortfall as debt that absorbs later releases, so in-flight holders retire without negative capacity.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    INC["Limit increase (input)"]:::src -->|"cancels first"| DEBT["Outstanding debt (store)"]:::store
    INC -->|"then adds the remainder as"| C2["Newly added slots (stage)"]:::stage
    C2 -->|"yields"| IMM["Immediate extra capacity (result)"]:::out

    DEC["Limit decrease (input)"]:::src -->|"drains immediately"| D1["Currently available slots (store)"]:::store
    D1 -->|"records the undrained shortfall as"| DEBT
    DEBT -->|"absorbs each release while positive"| D3["Held slots retire without freeing capacity (stage)"]:::stage
    D3 -->|"keeps"| SAFE["Effective capacity never negative (result)"]:::out
```

This is the mechanism that makes a concurrency ramp-down safe. Naively lowering
a semaphore's limit below the number of currently held permits either
underflows or requires cancelling in-flight work; debt does neither — it simply
declines to hand back permits until the excess has retired.

## 7. Interval generators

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
    accTitle: Flowchart for inter-arrival interval generation
    accDescr: Seeded generators yield integer-nanosecond intervals for bit-reproducible runs, and the pacer turns each interval into an absolute clock deadline shared by real and virtual time.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    G["Seeded interval generator (stage)"]:::stage -->|"yields inter-arrival intervals in integer nanoseconds"| NS["Clock-native intervals (data)"]:::src
    NS -->|"reproduces bit-exactly from the run seed"| SEED["Bit-reproducible run (result)"]:::out
    G -->|"branches on the configured pattern"| K{"Arrival pattern (decision)"}
    K -->|"Constant"| CN["Deterministic fixed period (stage)"]:::stage
    K -->|"Poisson / Gamma"| VR["Varies around the average rate (stage)"]:::stage
    K -->|"ConcurrencyBurst"| CB["Always zero: concurrency, not rate, bounds throughput (stage)"]:::stage
    NS -->|"feeds each interval to"| PACER["Pacer: interval to absolute target time (stage)"]:::stage
    PACER -->|"sleeps until the target on the injected clock"| IDENT["Same code path on real and virtual clocks (result)"]:::out
```

`rate` is the average requests per second; only `Constant` is deterministic.
`ConcurrencyBurst` yielding zero is how a pure closed-loop concurrency run is
expressed through the same generator seam as an open-loop rate run.

## 8. Artifacts and the configuration split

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
    accTitle: Flowchart for adaptive artifacts and the configuration split
    accDescr: Typed adaptive events serialize through one artifact sink that isolates file I/O, while the configuration vocabulary stays transport-neutral and actuator construction remains in the runtime composition layer.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    EV["Typed adaptive events (data)"]:::src -->|"serialize as"| SCHEMA["Schema-v2 event, candidate, and summary fields (contract)"]:::store
    SCHEMA -->|"are written through"| SINK["Adaptive artifact sink, sole file-I/O owner (result)"]:::out

    CFG["Adaptive run configuration (input)"]:::src -->|"resolves through"| NEUTRAL["Transport-neutral configuration vocabulary and shared controller builder (stage)"]:::stage
    CFG -. "actuator construction stays with" .-> RT["Runtime composition layer: actuator registry and factories (stage)"]:::stage
```

Isolating file I/O behind a sink is what lets the whole controller be tested
without a filesystem. Keeping actuator construction in the engine is what keeps
the `adaptive` module free of the timing and registry modules while still
defining the actuator trait they implement.

## Code evidence

The crate contract and the co-located admission primitives are defined in the
`adaptive` module of the workloads crate, which also owns the tumbling window
sampler and the live measurement observer that tees completed requests into it.
Sibling modules of that kernel hold the assessment runtime, the controller state
machine, the SLA filters, the step formulas, and the control actuator seam, as
well as the debt-draining slot pool and the seeded interval generators with
their pacer. Typed adaptive events and the transport-neutral configuration split
round out the module. Consumers import the slot pool and interval
generator directly from the adaptive kernel.
