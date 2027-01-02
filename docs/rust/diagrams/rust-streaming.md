---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Streaming Shadow Replay Architecture
---

# Streaming Shadow Replay Architecture

The `shadow_replay` workload (`streaming` feature; `streaming-s3` adds the `s3`
source) replays an unbounded external stream against a live endpoint. It is the
one execution surface where the input has no known size, which changes almost
every design decision relative to the dataset path.

This is the subsystem detail behind one node in section 13 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

The organizing constraint: **an unbounded input must produce a bounded resident
footprint.** Everything below — the nested permit chain, the eviction watermark,
the freeze cadence — exists to make that true without dropping data.

## 1. One current-thread future owns the whole pipeline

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
    accTitle: Flowchart for the single-threaded streaming pipeline stages
    accDescr: One fused current-thread future owns every stage from discovery to shutdown; there is no thread pool and no channel fan-out between stages.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153

    subgraph PLANE["One fused current-thread future (ownership)"]
        DISC["Discovery (stage)"]:::stage -->|"publishes discovered partitions"| ACQ["Acquisition (stage)"]:::stage
        ACQ -->|"hands off immutable snapshots"| DEC["Decode (stage)"]:::stage
        DEC -->|"emits canonical events"| SESS["Session coordination (stage)"]:::stage
        SESS -->|"emits session actions"| ORD["Action ordering (stage)"]:::stage
        ORD -->|"presents causally ready actions"| PLACE["Placement (stage)"]:::stage
        PLACE -->|"binds prepared placements"| SUB["Submission (stage)"]:::stage
        SUB -->|"reports execution events"| SETTLE["Settlement (stage)"]:::stage
        SETTLE -->|"drains to completion"| SHUT["Shutdown (stage)"]:::stage
    end
```

There is no thread pool and no channel fan-out between stages. One fused future
owns everything, which is what makes the permit nesting below expressible at all:
a stage cannot proceed past a suspension point holding a borrow, and the borrow
checker enforces it at run time rather than by convention.

## 2. The permit chain is strictly nested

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
    accTitle: Flowchart for the strictly nested streaming permit chain
    accDescr: A new unit is pulled only when every downstream stage already owns the permits that unit will consume, so a saturated downstream pins every upstream stage instead of merely slowing it.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PULL["Unit admission (stage)"]:::stage -->|"pulls a unit only when the whole nest below is held"| LEASE["Acquisition lease (permit)"]:::store
    LEASE -->|"nests"| CHARGE["Session state charge (permit)"]:::store
    CHARGE -->|"nests"| ROUTE["Placement route reservation (permit)"]:::store
    ROUTE -->|"nests"| SLAB["Placement slab entry (permit)"]:::store
    SLAB -->|"nests"| ACTIVE["Active-execution lease (permit)"]:::store
    ACTIVE -->|"nests"| TERMINAL["Terminal-lane permit, innermost and released last (permit)"]:::store
    TERMINAL -->|"saturation here pins every stage above"| PINNED["Downstream saturation pins the source (result)"]:::out
```

This is the difference between backpressure that works and backpressure that
looks like it works. If permits were acquired stage-by-stage as a unit advanced,
a saturated terminal lane would let units accumulate in every stage above it —
bounded per stage, unbounded in aggregate. Acquiring the whole nest before
pulling means saturation propagates immediately to the source.

The innermost permit being the terminal-lane one is deliberate: the terminal lane
is the last thing to release, so it is the correct choke point.

## 3. Sources and formats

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
    accTitle: Flowchart for streaming sources and formats
    accDescr: Three registered sources and three registered formats converge on one canonical event stream decoded under an explicit batch budget.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    SRC["Stream selection (input)"]:::src -->|"local"| LOCAL["Local files (source)"]:::src
    SRC -->|"hf_rows"| HF["Hugging Face rows (source)"]:::src
    SRC -->|"s3 · streaming-s3 feature"| S3["S3 (source)"]:::src

    LOCAL -->|"discovers, acquires immutably, declares stop contracts"| ACQ["Source acquisition (stage)"]:::stage
    HF -->|"discovers, acquires immutably, declares stop contracts"| ACQ
    S3 -->|"discovers, acquires immutably, declares stop contracts"| ACQ

    ACQ -->|"format.id selects"| FMT{"Registered format (decision)"}
    FMT -->|"baseten_trace"| BTRACE["Baseten trace format (stage)"]:::stage
    FMT -->|"streaming_dynamo_trace"| DYNTRACE["Dynamo trace format (stage)"]:::stage
    FMT -->|"synthetic_prompts"| SYNTH["Synthesis format (stage)"]:::stage

    BTRACE -->|"decodes partitions under an explicit batch budget"| EV["Canonical event stream (data)"]:::src
    DYNTRACE -->|"decodes partitions under an explicit batch budget"| EV
    SYNTH -->|"decodes partitions under an explicit batch budget"| EV
```

The registered format IDs are `baseten_trace` (a built-in; Parquet is an
unconditional dependency), `streaming_dynamo_trace`, and `synthetic_prompts`. Decoding
runs under an explicit batch budget rather than draining a partition, so a
single large partition cannot monopolize the pipeline's one thread.

## 4. Finite `requests` fences admission without needing a seal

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
    accTitle: Flowchart for finite-request admission fencing
    accDescr: A finite phase request count fences source and decode admission at that many accepted actions and drains exactly that prefix, without ever requiring the source to seal.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PHASE["Phase request count N, finite (input)"]:::src -->|"fences admission at N accepted actions"| FENCE["Source and decode admission fence (stage)"]:::stage
    FENCE -->|"drains exactly the admitted prefix"| DRAIN["Prefix drain (stage)"]:::stage
    DRAIN -->|"completes the run"| DONE["Run complete (result)"]:::out
    SOURCE["Unbounded live source (input)"]:::src
    DONE -. "never waits for a seal from" .-> SOURCE
```

An unbounded source may never seal — a live-tailing stream simply keeps going.
A finite `requests` value therefore cannot mean "read until the end and stop"; it
means "stop admitting at N and drain that prefix." Without this the run would
hang waiting for an end that does not exist.

## 5. Session policy decides whether the model's reply is kept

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
    accTitle: Flowchart for the streaming session target policy
    accDescr: The session target policy decides whether the endpoint reply is discarded after divergence comparison or folded into the state later requests are built from.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REPLY["Endpoint reply (input)"]:::src -->|"arrives for a keep-or-discard decision"| POL{"Session target policy (decision)"}

    POL -->|"recorded inputs"| RI["Compare the reply against the recording for divergence reporting, then discard it (stage)"]:::stage
    RI -->|"emits every later request exactly as recorded"| SCRIPT["Fixed script: no live target output enters retained state (result)"]:::out

    POL -->|"target closed loop"| CL["Fold the reply into retained session state (stage)"]:::stage
    CL -->|"builds later requests from what the model actually said"| LOOP["Retained state never leaves the process (store)"]:::store
```

This is the whole point of the streaming plane's policy module. Under
`RecordedInputs` the stream is a fixed script and the run is a true shadow replay;
under `TargetClosedLoop` the run diverges from the recording deliberately, because
the point is to exercise the model's own outputs.

## 6. Turn closure has exactly one trigger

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
    accTitle: Flowchart for streaming turn closure triggers and the in-flight close gate
    accDescr: A turn closes on the terminal action-execution event and nothing else, and a pending session close waits while any of the conversation's turns is in flight.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    TERM["Terminal action-execution event (input)"]:::src -->|"is the one closure trigger"| CLOSE["Turn closes (stage)"]:::stage

    EXH["Partition exhaustion (input)"]:::src -.->|"says nothing about an in-flight request"| NOX["Not a closure trigger (result)"]:::out
    SEAL["Source seal (input)"]:::src -.->|"says nothing about an in-flight request"| NOX
    WMK["Watermarks (input)"]:::src -.->|"says nothing about an in-flight request"| NOX

    CLOSE -->|"clears one entry from the conversation's in-flight set"| GATE["In-flight turn gate (store)"]:::store
    GATE -->|"holds while any turn is in flight"| PEND["Pending session close (stage)"]:::stage
    PEND -->|"settles once the gate is clear"| RETIRE["Session retirement (result)"]:::out
```

The pipeline forwards every execution event to the session program, which owns
both sides of this figure. The live binding emits admitted, first-token, and
terminal events, and the turn settles on the terminal event alone; the terminal
receipt carries no reply payload, only the disposition. Endpoint-reply folding
is implemented in the session program and covered by the session conformance
tests, but no live producer emits a session update.

Session closure is a different unit with different proofs, owned by the
session-closure policy's five-proof ladder. The two units meet at exactly one
gate: a conversation with a turn still in flight cannot settle a pending
close. No per-turn readiness fact is published to the policy owner.

## 7. Bounded memory: eviction watermark and freeze cadence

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
    accTitle: Flowchart for the streaming eviction watermark
    accDescr: Every open action pins its minimum reachable layer from before admission through terminal disposition, so any frozen layer below the resulting run-wide frontier is provably unreachable and eviction cannot strand a parent chain.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    OPEN["Action opened before admission, as soon as its content handle is known (lifecycle event)"]:::src -->|"adds a pin at its minimum reachable layer"| WM["Open-layer watermark: minimum pin across open actions (store)"]:::store
    TERMEV["Terminal disposition (lifecycle event)"]:::src -->|"removes the pin"| WM
    FAIL["Admission failure (lifecycle event)"]:::src -->|"closes the entry again"| WM
    ROOTS["Retained coordinator roots and not-yet-drained sink actions (lifecycle state)"]:::src -->|"contribute additional pins"| FRONTIER["Run-wide eviction frontier (store)"]:::store
    WM -->|"sets the floor of"| FRONTIER
    WM -->|"implemented as"| IMPL["Ordered per-layer refcount multiset: minimum in O(log n), no decrease-key (store)"]:::store
    FRONTIER -->|"every frozen layer strictly below is provably unreachable"| EVICT["Evict frozen layers below the frontier (stage)"]:::stage
    EVICT -->|"cannot strand a parent chain"| SAFE["Bounded resident footprint (result)"]:::out
```

`LayeredSegmentBuilder::evict_below` is mechanical — its only built-in guard
refuses to cross the publication frontier — so the caller must still prove no
live reference needs an evicted layer. The watermark is that proof, and it is
computed from real action lifecycle events rather than a parallel tracker that
could drift. Canonical coordinator roots and not-yet-drained sink actions
contribute additional pins; the freeze tick folds them with the open-action
watermark into one run-wide frontier and applies it to both the content and
program owners (`evict_with_programs`).

Opening the entry before `admit_action` (not after) is the subtle part: the whole
drained batch is opened synchronously, so there is no `.await` in the admission
path at which a freeze-scheduler tick could observe the content as unpinned.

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
    accTitle: Flowchart for the streaming freeze scheduler
    accDescr: The freeze scheduler owns the shared content writer, the program writer, and the clock, and publishes both owners together on its own tick cadence, independent of the recorded trie's window.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CLOCKSRC["Run clock (input)"]:::src -->|"drives the tick cadence"| FS["Freeze scheduler: owns the content writer, program writer, and clock (stage)"]:::stage
    FS -->|"publishes content and program owners together; failure leaves both unchanged"| SNAP["Frozen store and program snapshot (store)"]:::store
    FS -. "cadence independent of" .-> TRIE["Recorded-trie window, a lowering-cost knob (input)"]:::src
    FS -->|"a tick costs a pool-ownership move, never a copy or re-lowering pass; empty content consumes no layer"| CHEAP["Cheap mid-window, between windows, or on an idle live-tailing source (result)"]:::out
```

The freeze scheduler explicitly never calls into the session trie, conversation,
or agent-graph modules, and they never reference it. That isolation is what lets
the freeze cadence be tuned independently of lowering granularity.

## 8. Ordering, sequence, and reliability authority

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
    accTitle: Flowchart for streaming ordering and reliability authority
    accDescr: The pipeline mints neither sequence numbers nor reliability verdicts: the action host numbers an action at submission, and only the reliability reporter's private classifier can fail the run.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    HOST["Action host (stage)"]:::stage -->|"numbers each action as part of submitting it"| SEQ["Dense global sequence (store)"]:::store
    SEQ -->|"bound back onto the prepared placement afterwards"| PIPE["Streaming pipeline (stage)"]:::stage
    PIPE -->|"hands the numbered action to"| PLACE["Placement, split into five halves so a capacity wait never holds a borrow of the route map (stage)"]:::stage
    PLACE -->|"owns"| HALF1["Admission waits (half)"]:::stage
    PLACE -->|"owns"| HALF2["Policy decides (half)"]:::stage
    PLACE -->|"owns"| HALF3["Submitter prepares (half)"]:::stage
    PLACE -->|"owns"| HALF4["Driver reports (half)"]:::stage
    PLACE -->|"owns"| HALF5["Control fences (half)"]:::stage
    HALF2 -->|"routes against the causally ready action, not a globally ordered one"| CAUSAL["Causal readiness (stage)"]:::stage

    PIPE -->|"submits issue sequence updates"| REL["Reliability reporter (stage)"]:::stage
    REL -->|"returns the applied issue outcome"| PIPE
    REL -->|"only its private classifier answers"| FAILRUN["Fail-run decision (result)"]:::out
```

Placement never needs to mint an order of its own, because the dense
`GlobalSequence` belongs to the action host and is assigned at submission. Routing
against causal readiness rather than global order is what allows placement to
proceed while earlier sequence numbers are still in flight.

The reliability authority split is the same pattern: ordinary owners construct
closed facts, but only the host can construct a live decision or a terminal
failure outcome. A quarantine acknowledgement is bound to the exact barrier and
receipt root it was minted against, so the acknowledgement and the detailed
receipt set can only commit together.

## 9. Truthful progress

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
    accTitle: Flowchart for streaming progress horizons
    accDescr: The streaming plane reports six typed horizons, each carrying the event-time and session-causal completeness it is proven against, so a consumer can distinguish decoded from admitted from settled.
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    HOR["Streaming progress horizons (store)"]:::store -->|"publishes"| H1["Discovery horizon (store)"]:::store
    HOR -->|"publishes"| H2["Acquisition horizon (store)"]:::store
    HOR -->|"publishes"| H3["Decode horizon (store)"]:::store
    HOR -->|"publishes"| H4["Ordering horizon (store)"]:::store
    HOR -->|"publishes"| H5["Admission horizon (store)"]:::store
    HOR -->|"publishes"| H6["Terminal settlement horizon (store)"]:::store
    H1 -->|"carries its completeness proof"| PROOF["Event-time and session-causal completeness (store)"]:::store
    H2 -->|"carries its completeness proof"| PROOF
    H3 -->|"carries its completeness proof"| PROOF
    H4 -->|"carries its completeness proof"| PROOF
    H5 -->|"carries its completeness proof"| PROOF
    H6 -->|"carries its completeness proof"| PROOF
```

Reporting "N processed" without saying what that number is proven against is how
a streaming pipeline lies. Each horizon publishes its own completeness proof, so
a consumer can distinguish "decoded" from "admitted" from "settled".

## Code evidence

- Fused pipeline, permit nesting, and borrow discipline:
  the engine's request-side streaming pipeline module.
- Sources and formats: the workloads crate's streaming source and format
  modules, its per-source and per-format submodules, and the feature gating
  that selects them.
- Session target policy: the workloads crate's streaming policy module.
- Turn closure: the workloads crate's streaming session conversation module (a
  turn settles only on the terminal event, and the in-flight close gate holds a
  pending close).
- Eviction watermark: the workloads crate's streaming eviction module, with the
  frontier assembly and paired eviction in the engine's request-side streaming
  pipeline.
- Freeze scheduler: the workloads crate's freeze-scheduler module.
- Placement split and sequence binding: the workloads crate's streaming
  placement module.
- Reliability authority: the workloads crate's streaming reliability module.
- Progress horizons: the workloads crate's streaming progress module and the
  run-level horizons wrapper in its observability module.
- Budgets, blocking work, identity, and units: the workloads crate's streaming
  budget, blocking, identity, and unit modules.
