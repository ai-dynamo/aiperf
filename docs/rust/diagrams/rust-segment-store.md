---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Segment Store and Content-to-Wire
---

# Segment Store and Content-to-Wire

`aiperf_core::segment_store` owns the content-addressed arena every request body is
built from, and the declarative body plan endpoints fill at lowering time. It is
the substrate under both
[Dataset Pipeline Architecture](rust-dataset-pipeline.md) and
[Graph Engine Architecture](rust-graph-engine.md).

The performance claim this crate exists to make: **zero content re-serialize on
the hot path.** Content is serialized once at composition time and thereafter
only cloned as ref-counted `Bytes` and concatenated.

## 1. Why it is its own crate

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
    accTitle: Flowchart for the content arena crate boundary
    accDescr: The arena is its own crate because the wire crates depend on the shared kernel while a body plan closes over the run's arena and cannot leave the runtime, which is what the single transport projection seam is for.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    QUESTION{"Why not fold the arena into the shared kernel? (decision)"}
    QUESTION -->|"first reason"| GRABBAG["Decomposition: folding the arena and body-plan logic into the kernel makes it a grab-bag, not a boundary (stage)"]:::stage
    QUESTION -->|"second reason"| DEPENDENCY["The wire-format crates depend on the shared kernel (stage)"]:::stage
    DEPENDENCY -->|"while"| CLOSURE["A body plan closes over the run's arena and so cannot leave the runtime (data)"]:::src
    CLOSURE -->|"so a kernel-resident arena"| VISIBLE["Would be visible in exactly the crates the design keeps it out of (stage)"]:::stage
    DEPENDENCY -->|"and"| HASHER["Would pull the content hasher into every kernel dependent (stage)"]:::stage
    CLOSURE -->|"which is why"| PROJECTION["One transport projection seam converts runtime turns into plugin-bound dispatch turns (stage)"]:::stage
    QUESTION -->|"so the arena sits"| POSITION["Its own crate, between the shared kernel and the benchmark runtime (store)"]:::store
```

This is one of the clearest statements in the codebase of why a crate boundary
sits where it does, and it explains the projection seam described in the
transport document.

## 2. Content addressing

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
    accTitle: Flowchart for content addressing in the segment store
    accDescr: Canonical identity is a parentless BLAKE3 digest over one node's own kind, metadata, and bytes; intern-time dedup confirms exact content, so identical content reuses one dense handle regardless of row order.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CONTENT["Content to intern (input)"]:::src -->|"classifies by kind, metadata, and bytes into"| CLASSIFY["Classify into one of six disjoint BLAKE3 domains: message · text-only · raw · token-ids · media · trace-hash-ids (stage)"]:::stage
    CLASSIFY -->|"frames kind, metadata, and bytes into"| IDENTITY["Canonical content identity: parentless, derived on demand (store)"]:::store
    IDENTITY -->|"depends on the node's own content, never its position or an ancestor"| STABLE["Identity survives differently-ordered rows (result)"]:::out
    CONTENT -->|"fingerprints, then confirms full metadata and bytes against"| CANDIDATES["Dedup candidates: the open layer plus every frozen layer's sorted index (store)"]:::store
    CANDIDATES -->|"an exact match reuses"| HANDLE["Dense public handle: layer plus local position (contract)"]:::store
```

Identity is parentless: the canonical digest is derived on demand from one
node's own kind, metadata, and bytes — never from its position, and never from
an ancestor's hash. Order-independence is the property the dataset pipeline
relies on when the same content appears across differently-ordered rows:
identical content interns to the same handle no matter which row arrived first,
because intern-time dedup fingerprints a candidate set and then confirms full
metadata and bytes before reusing a handle. Shared conversation prefixes are
expressed one level up, by prompt programs that reference the shared content;
ancestry is not part of content identity.

Disjoint domains prevent a text segment and a raw segment with identical bytes
from colliding into one identity, which would be wrong: they materialize
differently.

## 3. Layers for unbounded content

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
    accTitle: Flowchart for time-windowed content layering
    accDescr: Content interns into one open layer and dedups against every frozen layer; sealing a window freezes the open layer into an append-only immutable overlay, and one read seam spans the frozen layers and the open layer alike.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    INCREMENTS["Content in time-windowed increments (input)"]:::src -->|"interns each increment into the open layer at"| WRITER["Content writer: intern into the open layer (stage)"]:::stage
    WRITER -->|"dedups by exact content across"| LAYERS["The open layer plus every frozen layer (store)"]:::store
    LAYERS -->|"identical content reuses the existing handle in"| WRITER
    WRITER -->|"window boundary seals"| FREEZE["Freeze the open layer into an immutable overlay and start a fresh one (stage)"]:::stage
    FREEZE -->|"publishes into"| LAYERS
    FREEZE -->|"next window feeds"| WRITER
    LAYERS -->|"stays readable through"| READER["One read seam over frozen layers and the open layer (stage)"]:::stage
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
    accTitle: Flowchart for layered handle encoding
    accDescr: A public handle is one 64-bit word splitting into a 32-bit layer ordinal and a 32-bit local position, so first-layer handles stay bitwise identical to plain pre-layering handles.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    HANDLE["Public handle: one 64-bit word (contract)"]:::store -->|"high 32 bits"| LAYER["Layer ordinal (data)"]:::src
    HANDLE -->|"low 32 bits"| LOCAL["Local position within the layer (data)"]:::src
    LAYER -->|"at layer zero"| UNCHANGED["First-layer handles are bitwise identical to plain pre-layering handles (result)"]:::out
    LOCAL -->|"at layer zero"| UNCHANGED
```

Layer-0 handles are bitwise identical to plain handles, so the non-streaming
path is unaffected by layering.

The writer answering the same read seam as the frozen store is the subtle
enabler: interning a new segment dedups against candidates that may already be
frozen in an earlier layer, so confirming a candidate means reading it through
one seam that spans the immutable layers and the open layer alike. In the
streaming plane, content layers freeze and evict in lockstep with the
prompt-program arena that references them, so a layer never outlives the
programs that point into it.

## 4. Declarative body plans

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
    accTitle: Flowchart for declarative body plans
    accDescr: An endpoint declares body shape with segment slots; one shared materializer plays the plan into a wire-format emitter that splices pre-serialized content into a single contiguous request body.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    LOWERING["Endpoint lowering declares a body plan (stage)"]:::stage -->|"declares the plan as one of three kinds in"| KIND{"Plan kind (decision)"}
    KIND -->|"named fields"| FIELDS["Ordered named fields: literals, stored-segment slots, or inline pre-serialized wires (data)"]:::src
    KIND -->|"recorded raw payload"| RAWPLAN["Preserved recorded raw payload (data)"]:::src
    KIND -->|"fully static body"| PREBUILT["Fully static body, collapsed to inline bytes once (data)"]:::src
    FIELDS -->|"is played by"| MATERIALIZE["Shared materializer pushes the plan into a wire-format emitter (stage)"]:::stage
    RAWPLAN -->|"is played by"| MATERIALIZE
    PREBUILT -->|"is played by"| MATERIALIZE
    ARENA["Frozen content arena (store)"]:::store -->|"resolves segment slots for"| MATERIALIZE
    MATERIALIZE -->|"one emitter per wire format"| EMITTER["JSON emitter for JSON endpoints (stage)"]:::stage
    EMITTER -->|"splices pre-serialized content into"| BODY["One contiguous request body (result)"]:::out
```

`Fields([("messages", Segments(handles))])` produces
`{"messages":[...],<override tail>}` byte-identically to the direct message-body
builder. That byte-identity guarantee means body planning does not change any wire output.

Materialization being a *push* into an emitter, rather than a pull that returns
a value, is what makes a second wire format a new emitter rather than a second
traversal.

## 5. The zero-parse hot path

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
    accTitle: Flowchart for the zero-parse dispatch hot path
    accDescr: Static content is serialized once at composition; dispatch clones ref-counted byte handles and concatenates, and an override splices a small serialized tail ahead of a raw body's closing brace without touching authored bytes.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    COMPOSE["Composition (stage)"]:::stage -->|"serializes static messages once"| PREPARED["Pre-serialized message bytes (store)"]:::store
    PREPARED -->|"dispatch clones ref-counted handles and concatenates; it never decodes and re-encodes"| BODY["Request body (result)"]:::out
    RAWBODY["Recorded raw body (input)"]:::src -->|"checked for an override at"| OVERRIDE{"Override present? (decision)"}
    OVERRIDE -->|"no"| PASSTHROUGH["Returned byte-identically (result)"]:::out
    OVERRIDE -->|"yes"| TAIL["Serialize only the small override tail (stage)"]:::stage
    TAIL -->|"splice immediately before the raw object's closing brace"| SPLICED["Authored bytes and key order untouched (result)"]:::out
```

The override-tail trick is what lets AIPerf add fields to an authored raw payload
without reordering its keys or normalizing its formatting — which matters when a
recorded body is being replayed against a server that is sensitive to either.

## 6. The narrow error type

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
    accTitle: Flowchart for the segment store error boundary
    accDescr: The store's error type names only what the segment layer can fail with; shared variants convert into the dataset taxonomy rendering identically, and store-specific variants fold into dataset validation.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    FAILURE["A segment-layer operation fails (input)"]:::src -->|"surfaces as"| NARROW["Store-local error type: no endpoint or dataset taxonomy imports (store)"]:::store
    NARROW -->|"eight shared variants convert by name, rendering identically"| DATASET["Dataset error taxonomy (stage)"]:::stage
    NARROW -->|"unsealed-chunk and archive failures fold into"| VALIDATION["Dataset validation failure (stage)"]:::stage
    VALIDATION -->|"joins"| DATASET
    DATASET -->|"absorbed transparently by"| CALLERS["Every call site expecting the dataset error (result)"]:::out
    NARROW -. "conversion equivalence pinned by" .-> CONTRACT["Rendering-equivalence contract test (result)"]:::out
```

The store's error type names only what the segment layer can fail with, and none
of it imports the endpoint or full dataset taxonomy. The eight variants it
shares with the dataset taxonomy convert by name and render identically; the
store-specific remainder — an unsealed chunk, a malformed archive — folds into
dataset validation. The conversion lives in the dataset crate, because the store
cannot name the dataset error without an upward dependency.

The store's error type is narrower than the dataset error, with a `From` impl
into it, and a test pins the equivalence.

## 7. Who reads the arena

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
    accTitle: Flowchart for frozen arena readers
    accDescr: One frozen arena serves dataset, graph, streaming, and body-plan materialization; workers share the arena by reference, so payload bytes are never copied.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    ARENA["Frozen content arena (store)"]:::store -->|"resolves prepared turn content for"| DATASET["Dataset materialization (stage)"]:::stage
    ARENA -->|"supplies static content and captured replies for"| GRAPH["Graph materialization (stage)"]:::stage
    ARENA -->|"streams windowed layers with watermark eviction through"| STREAMING["Streaming plane (stage)"]:::stage
    ARENA -->|"resolves body-plan segment slots for"| MATERIALIZER["Body-plan materializer (stage)"]:::stage
    ARENA -->|"is shared by reference across"| WORKERS["Worker threads: payload bytes shared, never copied (result)"]:::out
```

The streaming plane is the only reader that also *evicts* — see the open-layer
watermark in
[Streaming Shadow Replay Architecture](rust-streaming.md), which is the proof
obligation `evict_below` does not carry itself.

## Code evidence

The crate placement rationale is documented in the segment-store module header, and
the projection seam is now owned by the request-execution projection module. Content
kinds and their disjoint domains, parentless canonical identity, and the store read
seam with its endpoint reader are all in the segment module; layering, interning,
exact dedup confirmation, freeze, paired program publication, and watermark eviction
are in the layered-store module. Handle encoding is in the exchange module. Body
plans and the emitter push are in the body-plan modules, zero-parse materialization
and the override tail in the materialization module, and the narrow error type, its
conversion, and its contract test in the segment-store error module, the dataset
error taxonomy, and the segment error contract integration test.
