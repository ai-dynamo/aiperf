---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Extension Registry Architecture
---

# Extension Registry Architecture

This is the subsystem detail behind section 2 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): how a linked
distribution becomes a frozen implementation universe, and what a developer
adding a component actually has to implement.

The premise is stated plainly in the source: **Rust does not discover trait
implementations automatically.** A distribution links ordinary Cargo
dependencies, constructs one `AIPerfRegistry`, and explicitly applies their
`AIPerfExtension` implementations before starting any runtime or worker. There
is no manifest scanning, no dynamic import, and no stable-library ABI.

Each figure names elements by architectural role; the code symbols behind them
are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. The two traits an extension author implements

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
    accTitle: Flowchart for the extension authoring surface
    accDescr: An extension author supplies a stable package name and registers implementations; a registry factory builds the one frozen registry that listing, validation, and execution all share.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    EXT["Extension package (author surface)"]:::src -->|"supplies a stable package name for"| DUP["Duplicate detection and diagnostics (stage)"]:::stage
    EXT -->|"registers implementations into typed category registries of"| REG["Frozen capability registry (store)"]:::store
    FAC["Registry factory (composition seam)"]:::stage -->|"builds once per runner process"| REG
    STOCK["Stock distribution factory (built-in)"]:::stage -.->|"implements"| FAC
    CUSTOM["Custom distribution factory (author surface)"]:::src -.->|"implements"| FAC
```

That is the whole authoring surface. A custom runner injects its own factory
and applies an explicit ordered set of extensions **without changing benchmark
execution code** — which is the property the seam exists to provide.

## 2. What the registry holds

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
    accTitle: Flowchart for the frozen registry contents
    accDescr: The frozen registry aggregates typed name- or id-keyed categories plus declarative option metadata, and records only third-party extension names, which feed the native report's extension list.
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REG["Frozen capability registry (store)"]:::store
    REG -->|"resolves by name"| CORE["Core categories: dataset loaders (explicit lookup + structural auto-detection) · samplers · endpoint dialects · exporters (explicitly ordered) · actuators (store)"]:::store
    REG -->|"resolves by name or id"| EXEC["Execution categories: transports · workloads · alternate transport execution paths · distributed hooks (store)"]:::store
    REG -->|"resolves by id"| FEAT["Feature-gated categories: OTLP live services · streaming sources, formats, session programs, action sinks (store)"]:::store
    REG -->|"contributes"| META["Declarative option metadata: constraints, capability facts, category-local rules (store)"]:::store
    REG -->|"records applied third-party names in"| NAMES["Applied extension names (store)"]:::store
    NAMES -->|"feeds"| RPT["Native report extension list (result)"]:::out
```

Transports and workloads each live in their own name-keyed category here; what
deliberately does **not** exist is a central transport/workload compatibility
matrix. Any registered workload runs over any registered transport: each
workload validates and resolves its transport-specific execution path during
preparation. Adding a transport therefore does not require editing a matrix
that every workload shares.

Directly injected seams such as clocks, observers, segment stores, and
materializers intentionally stay out of this name-based catalog and remain
constructor arguments.

## 3. Registration is transactional per extension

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
    accTitle: Flowchart for transactional per-extension registration
    accDescr: Each extension registers against a staged clone and commits atomically; a duplicate name or a mid-registration failure leaves the registry unchanged, and only third-party names are recorded.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    START["Apply one extension (stage)"]:::stage -->|"passes the stable name to"| VN["Validate the stable name; an empty name fails (stage)"]:::stage
    VN -->|"passes the valid name to"| DUP{"Name already applied? (decision)"}
    DUP -->|"yes"| E1["Duplicate-name rejection (result)"]:::out
    DUP -->|"no"| STAGE["Stage registration on a clone (stage)"]:::stage

    STAGE -->|"hands the clone to"| CALL["Run the extension's registration against the clone (stage)"]:::stage
    CALL -->|"registration error"| WRAP["Named registration failure; clone discarded (result)"]:::out
    CALL -->|"success"| RECORD{"Third-party add-on? (decision)"}
    RECORD -->|"yes"| INS["Record the extension name (store)"]:::store
    RECORD -->|"no: built-in"| SKIP["Name stays unrecorded (stage)"]:::stage
    INS -->|"carries the named clone into"| COMMIT["Commit the staged clone (stage)"]:::stage
    SKIP -->|"carries the unnamed clone into"| COMMIT
    WRAP -->|"leaves"| UNCHANGED["Registry unchanged (store)"]:::store
    E1 -->|"leaves"| UNCHANGED
```

Staging on a clone is the point: **a later duplicate cannot leave earlier
entries from the same extension visible.** An extension that registers three
formats and then collides on a fourth contributes nothing at all, rather than
three-quarters of itself. Each extension commits transactionally before the next
is applied.

The built-in/third-party split in name recording is deliberate. Built-in
components are baked into the stock distribution rather than layered on top of
it, so `run.extensions` in the native report stays empty for a stock build and
records only genuine add-ons.

## 4. The stock universe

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
    accTitle: Flowchart for the stock registry universe
    accDescr: The stock factory applies the built-in extension set without recording names; a custom distribution layers add-on extensions on top, and Cargo feature gates remove optional components from both the registry and the derived discovery catalog.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    E["Empty registry: no entries, no extension names (store)"]:::store -->|"seeds"| BI["Apply the built-in extension set without recording names (stage)"]:::stage
    BI -->|"applies"| X1["Loaders · samplers · endpoint dialects · exporters (extensions)"]:::stage
    BI -->|"applies"| X2["Actuators · OTLP live services (feature-gated extensions)"]:::stage
    BI -->|"applies"| X3["Transports · workloads · streaming entries (feature-gated extensions)"]:::stage
    X1 -->|"registers into"| BASE["Stock registry universe (store)"]:::store
    X2 -->|"registers into"| BASE
    X3 -->|"registers into"| BASE
    BASE -->|"serves as the base for"| LAYER["Custom distribution layers additional extensions on top (stage)"]:::stage
    LAYER -->|"records the add-on names in"| RPT["Add-on names recorded in the report extension list (result)"]:::out

    FEAT["Cargo feature selection (input)"]:::src -->|"gates optional components out of"| BASE
    FEAT -->|"gates the same components out of"| CAT["Derived discovery catalog (result)"]:::out
```

Feature gating removes a component from the catalog as well as the registry, so
`aiperf plugins` cannot advertise something the binary cannot execute. A
feature-off exporter is unregistered, not registered-and-skipped.

## 5. One registry serves three consumers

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
    accTitle: Flowchart for the single registry serving three consumers
    accDescr: Listing, validation, and execution borrow the same frozen registry, so a listed component and an executable component always come from one implementation universe.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    APP["Application composition: the executable's only implementation-universe boundary (stage)"]:::stage -->|"supplies once"| FACT["Explicit factories (input)"]:::src
    FACT -->|"compose"| COORD["Coordinator: injected protocol-v2 composition root (stage)"]:::stage
    COORD -->|"builds and freezes"| REG["Frozen capability registry (store)"]:::store

    REG -->|"serves"| U1["Capabilities: catalog and plugins view (result)"]:::out
    REG -->|"gates"| U2["Protocol-v2 validation (stage)"]:::stage
    REG -->|"drives"| U3["Protocol-v2 execution (stage)"]:::stage
```

Because listing, validating, and executing borrow the same registries, a listed
component and an executable component are always from the same implementation
universe. That is what makes `aiperf config validate` meaningful: it checks
against the compiled inventory, not against a separately maintained schema.

The stock binary and statically linked custom distributions use the same
coordinator. Concrete registries meet there exactly once, and transport/workload
pair adapters receive only the frozen `RunContext` and their own validated
configuration.

## 6. Injecting a component above the runtime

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
    accTitle: Flowchart for injecting a component above the runtime
    accDescr: A component whose crate would invert the dependency direction is injected above the runtime: the CLI composes a custom registry factory that layers the extra workload and its evaluator onto the stock registry.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    PROB["Dependency cycle: the runtime cannot depend on the accuracy dataset crate (input)"]:::src -->|"forces"| SOLVE["Inject the factory above the runtime, in the CLI crate (stage)"]:::stage
    SOLVE -->|"composes"| F["Static accuracy evaluator factory (author surface)"]:::stage
    SOLVE -->|"composes"| RF["Custom registry factory (composition seam)"]:::stage
    RF -->|"layers the static-accuracy workload with the evaluator bound onto"| STOCK["Stock registry (store)"]:::store
```

This is the pattern to copy when a component would otherwise invert the
dependency direction: rather than weakening the crate graph, the CLI composes a
custom registry factory that layers the extra workload on. The in-tree example
is the CLI's native accuracy host module: its `NativeAIPerfRegistryFactory`
layers the otherwise-unregistered `static_accuracy` workload onto the stock
registry with a `StaticAccuracyEvaluatorFactory` bound. It is a working example of the "custom
distribution" path, in tree.

## 7. Other registration seams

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
    accTitle: Flowchart for registry and non-registry registration seams
    accDescr: Eight typed categories accept registered implementations with duplicate rejection, while segment storage, materialization, evaluators, media, metrics, and graph or telemetry policy remain constructor-injected seams outside the registry.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    REG["Registry categories (store)"]:::store -->|"registers"| S1["Endpoint dialect factories (stage)"]:::stage
    REG -->|"registers"| S2["Dataset format loader and composer pairs (stage)"]:::stage
    REG -->|"registers"| S3["Sampler factories (stage)"]:::stage
    REG -->|"registers"| S4["Transport execution sink builders and worker sinks (stage)"]:::stage
    REG -->|"registers"| S5["Workloads (stage)"]:::stage
    REG -->|"registers in order"| S6["Exporters, explicitly ordered (stage)"]:::stage
    REG -->|"registers"| S7["Actuator factories (stage)"]:::stage
    REG -->|"registers"| S8["OTLP live-service factory (stage)"]:::stage

    OTHER["Constructor-injected seams, not registry entries (stage)"]:::stage -->|"injects"| O1["Segment store (store)"]:::store
    OTHER -->|"injects"| O2["Prompt materializer and graph sink (stage)"]:::stage
    OTHER -->|"injects"| O3["Accuracy evaluator factories (stage)"]:::stage
    OTHER -->|"injects"| O4["Synthetic media generators and publishers (stage)"]:::stage
    OTHER -->|"injects"| O5["Metric accumulation and reporting (stage)"]:::stage
    OTHER -->|"injects"| O6["Graph policies and telemetry sources (stage)"]:::stage
```

Duplicate identifiers are rejected in every typed category, not only at the
extension level, so two extensions cannot both claim the format name `sharegpt`.

## Code evidence

The claims above are grounded in the engine's runtime extension and registry
modules. The static-composition premise is stated in the extension module's
header comment, and the registry module records that no central
transport/workload compatibility matrix exists, with transports and workloads
held in name-keyed categories. The author-facing traits, the registry contents,
the stock factory with its feature gating, the error taxonomy, and the
transactional staging and duplicate rejection all live in the extension module,
alongside the workloads scheduling module's transactional helper. Built-in
workloads register through the HTTP extension, the native report's extension
list is produced by the core report-output model, and the actuator registry is
the `ActuatorRegistry` type in the workloads actuator module. The application
and coordinator boundary is defined in the engine runtime's application and
coordinator modules; the CLI's native accuracy host module is the in-tree
custom-distribution example that binds `StaticAccuracyEvaluatorFactory`.
