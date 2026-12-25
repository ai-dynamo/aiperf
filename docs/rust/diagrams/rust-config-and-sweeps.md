---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Configuration and Sweep Architecture
---

# Configuration and Sweep Architecture

This is the subsystem detail behind sections 1 and 3 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md): everything
between a YAML file or a flag list and a `BenchmarkRun` that a runner child can
execute, plus the sweep and adaptive-search engines that turn one authored
config into many runs.

The shape to hold onto: **authoring, expansion, and resolution all happen in
the native parent; the runner child only validates, prepares, and executes.**
Anything that needs runtime state belongs on the child side of that line, and
runtime-only prepared state is never serialized across it.

Each figure names elements by architectural role; the code symbols and module
roles behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure.

## 1. Two authoring paths, one canonical plan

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
    accTitle: Flowchart for authoring paths converging on one canonical plan
    accDescr: Flags, Config-v2 YAML, and the environment overlay author typed field operations onto one provenance-ordered plan, which the parent materializes into a strict BenchmarkRun.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    FLAGS["aiperf profile flags (input)"]:::src -->|"author typed field operations"| PLAN["Partial canonical plan: operations ordered by layer (stage)"]:::stage
    YAML["Config-v2 YAML (input)"]:::src -->|"preprocess and decode"| PRE["Source preprocessing and typed decode (stage)"]:::stage
    PRE -->|"decode the base layer"| PLAN
    ENV["AIPERF_* environment overlay (input)"]:::src -->|"overlay between YAML and flags"| PLAN
    PLAN -->|"materialize per field: CLI over env over YAML over default"| RUN["Complete strict BenchmarkRun (contract)"]:::store
    RUN -->|"wrapped in the RunRequestV2 envelope"| CHILD["Runner child over the protocol-v2 stdio boundary (stage)"]:::stage
```

Flag authoring and YAML authoring deliberately converge on one partial
canonical plan *before* materialization, so precedence and wire defaults are
decided once rather than once per authoring surface. Every operation on the
plan carries its layer provenance — YAML, environment, CLI, then the sweep,
trial-identity, and adaptive layers above them — and materialization resolves
each field as CLI over env over YAML over default. The typed Config-v2 wire
model (`BenchmarkConfig`, `BenchmarkRun`) lives in the config crate; the
layer/provenance vocabulary lives in the authoring crate; the plan that
replays operations and materializes the strict run lives in the native CLI
parent, which also owns sweep and trial lifecycle. The runner child receives
only the finished envelope.

## 2. YAML preprocessing runs before typing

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
    accTitle: Flowchart for Config-v2 preprocessing before typing
    accDescr: The source text is parsed into a lossless tree, environment substitution rewrites that tree's string values, the variables block resolves in dependency order, and a bounded template render types each string leaf; two subtrees deliberately render later.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    TEXT["Config-v2 source text (input)"]:::src -->|"parsed into"| PARSE["Parse into the lossless value tree (stage)"]:::stage
    PARSE -->|"value tree"| S1["1. Environment substitution: ${VAR} and ${VAR:default} in string values (stage)"]:::stage
    S1 -->|"substituted tree"| S2["2. variables block resolves in dependency order into the template context (stage)"]:::stage
    S2 -->|"flat template context"| S3["3. Bounded template render of every string leaf; a whole-leaf render coerces to bool / int / float (stage)"]:::stage
    S3 -->|"leaves untouched"| SKIP["Skipped subtrees (data)"]:::src
    SKIP -->|"rendered per request by the endpoint"| K1["template / body / payload_template leaves (data)"]:::src
    SKIP -->|"rendered per run at preparation, once run identity is final"| K2["artifacts.user_files entries (data)"]:::src
    S3 -->|"rendered tree"| TYPED["Typed decode into the partial plan (stage)"]:::stage
```

Preprocessing runs before typed decoding because substitution has to be able
to produce a value of the *right type*: `${WORKERS}` must become an integer,
not the string `"8"`. Environment substitution runs on the parsed tree's
string values, so a whole-string reference takes the substituted text's scalar
type while an embedded reference stays a string; the same whole-leaf coercion
applies to rendered template output. Mapping keys are deliberately left
unsubstituted, matching Python AIPerf.
A missing variable with no
default is a hard error, and credential-shaped names and values are recorded
so diagnostics stay redacted. Operator-owned (Kubernetes) materialization
refuses environment references outright — the operator's environment is not
the tenant author's.

The `variables:` block resolves in dependency order into a flat template
context; a circular reference fails closed. The render runs under a bounded
engine (strict undefined behavior, fuel and size limits, a wall-clock
deadline, no template loader, so `include`/`import`/`extends` cannot read
files). The two skipped subtrees are skipped for opposite reasons: request
templates are rendered later by the endpoint per request, and `user_files`
entries render later still — at run preparation, under their own bounded
budget, because their render context (`artifact_dir`, `job_name`) is final
only once the per-trial identity lands.

## 3. Resolution: replay, materialization, then gates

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
    accTitle: Flowchart for plan resolution stages in the parent
    accDescr: The operation stack replays in layer order, each owner materializes per field, and the closed run passes cross-field, dataset-probe, and registry gates before it is wrapped for the runner child.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    PLAN["Partial canonical plan (input)"]:::src -->|"replays in layer order"| REPLAY["Operation stack replay: YAML, env, CLI, then sweep and trial identity (stage)"]:::stage
    REPLAY -->|"merged per-field view"| MAT["Materialize each owner per field; a named scenario supplies defaults only where unauthored (stage)"]:::stage
    MAT -->|"closed run"| GATES["Cross-field validation, plus a bounded first-record probe for fixed-schedule datasets (stage)"]:::stage
    GATES -->|"validated run"| REG["Registry gates: run-role ownership and option validation (stage)"]:::stage
    REG -->|"seals"| RUN["Complete strict BenchmarkRun (contract)"]:::store
    RUN -->|"wrapped in the RunRequestV2 envelope"| CHILD["Prepare and execute in the runner child (stage)"]:::stage
```

The ordering is not incidental:

- Every surface — the base run, a static sweep coordinate, a trial, an
  adaptive suggestion — converges through the same operation-stack replay, so
  there is exactly one resolution path to keep honest.
- Validation runs on the *closed* run, after materialization, so compile-time
  artifact naming and scheduling metadata reads stay validation-free. An
  authored value that conflicts with a scenario-locked field reaches that
  validation unchanged and fails there.
- Registry-specific validation stays with the composed application the runner
  child will execute against, so a listed component and an executable
  component are always from the same implementation universe.
- The fixed-schedule gate opens the dataset's first record through a bounded,
  no-follow probe; that is the only file the parent reads on the dataset's
  behalf, and it never opens an endpoint socket or stream.

## 4. Static validation against the real registry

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
    accTitle: Flowchart for config validate static checking
    accDescr: config validate materializes the file through the same canonical pipeline execution uses and statically validates every coordinate against the composed registry; no endpoint socket or stream opens.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CFG["aiperf config validate benchmark.yaml (CLI)"]:::src -->|"resolves through"| N["Config-v2 normalization: the same canonical plan execution uses (stage)"]:::stage
    N -->|"round-trips through"| WIRE["The protocol-v2 wire envelope (contract)"]:::store
    WIRE -->|"checked by"| STATIC["Static validation against the composed registry (stage)"]:::stage
    STATIC -->|"checks"| CHECK{"Each named component and selection (decision)"}
    CHECK -->|"unregistered component"| F1["Fail closed (result)"]:::out
    CHECK -->|"incompatible selection"| F2["Fail closed (result)"]:::out
    CHECK -->|"valid"| OK["Validation response (result)"]:::out
    STATIC -. "opens no endpoint socket or stream; a fixed-schedule phase probes only the dataset's first record" .-> BOUND["Side-effect boundary (result)"]:::out
```

`config validate` resolves the file through the same canonical pipeline
execution uses, round-trips the run through the protocol-v2 wire shape, and
statically validates it against the same composed registry execution uses —
including every static sweep coordinate, each materialized and validated the
same way. That is what makes "it validated" mean "the components it names
exist in this binary" rather than "the YAML parsed".

## 5. Sweep expansion: flags and YAML, one contract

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
    accTitle: Flowchart for sweep expansion from flags and YAML
    accDescr: Flags and the YAML sweep block expand through the same declared axes; sorted canonical paths fix combination order, and each variation applies onto its document before its own render.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    A["Comma-list flags: --concurrency, --request-rate, ... (input)"]:::src -->|"bind to"| AX["Declared sweep axes at canonical dotted paths (data)"]:::src
    B["YAML sweep block: type grid / zip / scenarios / sobol / latin_hypercube (input)"]:::src -->|"bind to"| AX
    AX -->|"expanded in"| SORT["Canonical paths sorted alphabetically (stage)"]:::stage
    SORT -->|"sorted axes dispatch by"| TYPE{"Sweep type (decision)"}
    TYPE -->|"grid"| G["Cartesian product (stage)"]:::stage
    TYPE -->|"zip"| Z["Lockstep over equal-length axes (stage)"]:::stage
    TYPE -->|"scenarios"| SC["Named run documents with per-run values (stage)"]:::stage
    TYPE -->|"sobol / latin_hypercube"| QMC["Private SciPy QMC helper: bounded ordered coordinate chunks (stage)"]:::stage
    G -->|"yields"| VAR["Per variation (stage)"]:::stage
    Z -->|"yields"| VAR
    SC -->|"yields"| VAR
    QMC -->|"yields"| VAR
    VAR -->|"applies values at dotted paths"| WRITE["Write the variation onto its document (stage)"]:::stage
    WRITE -->|"re-renders"| RENDER["Per-variation template render (stage)"]:::stage
    RENDER -->|"resolves"| RESOLVE["Resolve as a single run (stage)"]:::stage
```

Alphabetical axis sorting is an **artifact contract**, not a tidiness choice:
directory names and combination order both depend on it, so changing the sort
would silently relocate every artifact from an earlier run of the same sweep. The
resolved (canonical) paths are what sort, so a bare alias and its canonical
spelling cannot double-sweep one field — they collide at expansion and fail
closed.

The private QMC helper request carries only the sampler, sample count,
dimensions, a nullable canonical decimal seed, scramble, and Latin-hypercube
optimization. SciPy owns the numerical kernel; Rust owns sampler-specific
bounds, coordinate volume limits, row ordering, chunk reassembly, typed
mapping, and the terminal digest. Very wide Latin-hypercube designs use
explicit coordinate subchunks, while Sobol uses SciPy's supported dimension
domain. Non-power-of-two Sobol warnings are suppressed in the helper because
Rust emits the product diagnostic.

The rest of the contract is equally load-bearing:

- Labels are comma-joined `<dotted_path>=<value>` pairs; directory names join
  `<last_segment>_<value>` with `__`. Only distinct-value label collision
  groups opt into type-tagged scalar rendering, which preserves authored
  dimension order; value-identical duplicates keep plain labels. Directory
  collision behavior is unchanged, and unresolved collisions fail closed.
  Duplicate-coordinate semantics are not yet defined; no suffix-based
  label, artifact-directory, or trial-seed contract exists. Integer
  sampling ranges that contain no integer remain refused.
- Integer axes render bare; integral float axes retain the trailing `.0`.
- Locally, `sweep_id` is a fresh uuid4 per plan, stamped on every run of a sweep
  or multi-run, and each such run's `benchmark_id` is a fresh 32-hex id. On
  Kubernetes the shared child projection binds an opaque outer ID from the
  admitted parent UID and persisted sweep epoch, shared across coordinates,
  trials and controller recovery. A new UID or epoch denotes a new execution;
  the grouping ID does not replace Kubernetes authority fences.
- `random_seed` defaults to `base + variation index` for a multi-coordinate
  static sweep; `--parameter-sweep-same-seed` reuses the base seed on every
  variation (and requires an authored seed), and `--vary-seed-per-trial`
  derives each trial's seed by SHA-256 over `root:variation-label:trial`.

YAML sweeps accept bare-name aliases for commonly swept phase fields (`rate`
→ `phases.profiling.rate`, plus `concurrency`, `duration`, `requests`,
`sessions`, `users`, `grace_period`, `prefill_concurrency`, `smoothness`, the
three ramp fields, and `rate_series`), while `sweep`, `multi_run`, and
`random_seed` are reserved first segments that target the envelope rather
than a benchmark field, and the redundant `benchmark.` prefix is refused.

The expansion order matters: `${ENV}` substitution runs once on the **base**
source, then each variation's values apply onto the parsed tree and the
document re-renders separately per variation. Rendering before expansion
would collapse every variation to the same values.

## 6. Trials, artifact layout, and confidence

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
    accTitle: Flowchart for trial cells, artifact layout, and confidence aggregation
    accDescr: Each (variation, trial) cell is its own BenchmarkRun with a derived seed and a layout-fixed directory; multiple trials aggregate into per-cell and sweep-level confidence outputs.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    CELL["One (variation, trial) cell (input)"]:::src -->|"becomes"| RUN["BenchmarkRun: variation, trial, artifact_dir, derived seed (contract)"]:::store

    LAYOUT{"Sweep and trial counts (decision)"}
    LAYOUT -->|"no sweep, 1 trial"| L1["&lt;base&gt;/ (artifact layout)"]:::out
    LAYOUT -->|"no sweep, N trials"| L2["&lt;base&gt;/profile_runs/run_NNNN/ (artifact layout)"]:::out
    LAYOUT -->|"sweep, 1 trial"| L3["&lt;base&gt;/&lt;dir_name&gt;/ (artifact layout)"]:::out
    LAYOUT -->|"sweep, N trials, repeated"| L4["&lt;base&gt;/profile_runs/trial_NNNN/&lt;dir_name&gt;/ (artifact layout)"]:::out
    LAYOUT -->|"sweep, N trials, independent"| L5["&lt;base&gt;/&lt;dir_name&gt;/profile_runs/trial_NNNN/ (artifact layout)"]:::out

    RUN -->|"trial results feed"| AGG{"Trials per cell (decision)"}
    AGG -->|"1"| P["Project report summaries directly (result)"]:::out
    AGG -->|"more than 1"| C["Confidence aggregates: per-cell and sweep-level outputs (result)"]:::out
    C -->|"report per (metric, stat)"| STAT["Mean, sample std, CV, SE, and a Student-t interval (result)"]:::out
```

Note the deliberate asymmetry in the layout table: a no-sweep multi-run uses
`run_NNNN`, a sweep multi-run uses `trial_NNNN`. The trial index is
zero-based internally and emitted 1-based, zero-padded to four digits. With
more than one trial, a repeated-mode sweep also publishes its sweep-level
aggregate under an `aggregate/` subdirectory.

The confidence contract reports mean, sample standard deviation, CV, SE, and
a Student-t confidence interval per (metric, stat). The t critical value
comes from exact tables at the common 90/95/99% levels and low degrees of
freedom, and from bisection over a regularized-incomplete-beta CDF otherwise.
Publication validates run accounting — successful plus failed runs must
account for every attempted run, and at least one success is required.

## 7. Adaptive search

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
    accTitle: Flowchart for adaptive search recipes and planners
    accDescr: Static recipes expand log-spaced axes and post-process the sweep; adaptive styles drive a private helper process, one runner child per trial, until budget or convergence.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    R{"--search-recipe / --search-style (decision)"}
    R -->|"static recipes"| GR["Expand log-spaced axes before execution (stage)"]:::stage
    GR -->|"post-process"| H1["SLA breach scan in swept-value order, equal-value rows merged all-pass → sla_breach.json (result)"]:::out
    GR -->|"post-process"| H2["TTFT curve fit: linear, plus quadratic when r² &lt; 0.85 with ≥3 finite points → prefill_curve.json (result)"]:::out
    GR -->|"post-process"| H3["Degradation knee: first metric above the lowest-value baseline × (1 + threshold) → degradation_knee.json (result)"]:::out
    R -->|"monotonic"| MO["Monotonic SLA boundary: probe, bisect, stability window (stage)"]:::stage
    R -->|"smooth_isotonic"| SI["Isotonic fit of signed violations toward the boundary (stage)"]:::stage
    R -->|"bo / optuna"| BO["Optuna ask/tell: seeded samplers, failure sentinels, plateau and patience convergence (stage)"]:::stage
    MO -->|"each trial runs in"| PROBE["One runner child per trial (stage)"]:::stage
    SI -->|"each trial runs in"| PROBE
    BO -->|"each trial runs in"| PROBE
```

Adaptive trials vary only the sampled parameters; the authored base run is
validated in the parent before the search starts, and an append-only journal
makes the search resumable — recovery replays journaled outcomes into the
helper and requires a seeded study to regenerate the journaled suggestions
exactly. The `bo` / `optuna` styles run Optuna ask/tell behind the private
planner helper: an omitted sampler defaults to BoTorch where the optional
stack is installed and falls back to TPE otherwise, and convergence comes
from a plateau window plus an improvement-patience budget. The `monotonic`
style's helper policy is exactly a threshold and `stability_trials` (default
2); feasibility verdicts come from normalized signed constraint violations. The
helper replays Python AIPerf's state machine over the durable history: it probes
exponentially from `lo`, bisects the integer bracket until the gap is one or
the bracket is under the 5% relative precision, and re-asks a swept value until
`stability_trials` observations agree, so a single noisy crossing cannot move
the boundary on its own. Authoring SLA tiers switches the planner to ordered
multi-tier boundaries.

## Code evidence

- Authoring and the canonical plan: the workloads crate's resolution layer owns
  the partial plan and its operation stack (`apply_operation_stack`, `prepare`,
  `materialize_run`) and the declared canonical options; the config crate's
  authoring source owns layer precedence, and the resolution layer's config-env
  module owns the environment overlay.
- YAML preprocessing: the native CLI profile entry point owns
  `substitute_config_v2_environment` and `render_config_v2_template_text`; the
  resolution layer owns the bounded Jinja engine (dependency-order variables,
  skipped subtrees), the lossless value tree, and the deferred per-run user-file
  renders.
- Typed model and schema anchor: the config crate owns the configuration and run
  models and the validation surface.
- Resolution gates: the plan's preparation path, the engine crate's runtime
  application boundary, and its coordinator.
- Config validate: `validate` in the native CLI config module and
  `analyze_config_v2_path` in its profile entry point.
- Sweep axes, aliases, and CLI magic lists: the resolution layer's sweep options
  own the axis table and alias normalization, and the profile entry point owns
  `build_static_coordinates`.
- YAML sweep expansion: the profile entry point's
  `validate_and_classify_config_v2_sweep`, `static_sweep_coordinates`,
  scenario-sweep handling, and
  `materialize_config_v2_static_coordinates_with_design`.
- QMC protocol and native supervision: the planner protocol module, the
  workloads planner, and a private QMC helper script.
- Trial identity, seeds, and artifact layout: the profile entry point's
  `schedule_static_runs`, `derive_trial_seed`, `derive_static_variation_seed`,
  and `assign_static_sweep_trial`, plus the resolution layer's multi-run
  options.
- Aggregation and confidence: the profile entry point's
  `publish_static_sweep_aggregate`, the results crate's aggregate-confidence
  export, and the report aggregate-output and statistics model
  (`student_t_critical`).
- Search recipes, planners, and the adaptive loop: the profile entry point's
  `expand_search_recipe`, recipe post-processors, and
  `run_adaptive_search_async`, plus the private planner helper scripts, the
  workloads planner, and the planner protocol module.
