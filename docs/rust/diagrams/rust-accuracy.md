---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Accuracy Evaluation Architecture
---

# Accuracy Evaluation Architecture

Static accuracy evaluation runs benchmark problems through the **ordinary**
inference path and grades the responses afterwards. This is the subsystem detail
behind section 11 of the
[Native Rust Architecture Atlas](rust-high-level-architecture.md).

The single most important structural fact: accuracy is a **control plane**
around the normal run, not a parallel execution engine. Requests flow through
the same scheduler, endpoint materializer, transport, response parser, observer,
and metrics pipeline as every other online run. Only problem selection and
grading are accuracy-specific.

Each figure names elements by architectural role; the code symbols and file
paths behind them are in the prose and in the [Code evidence](#code-evidence)
section, never in the figure. Benchmark and grader names appear as their
canonical CLI/report selection spellings, which are external contract names.

## 1. Four crates, one direction of dependency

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
    accTitle: Flowchart for accuracy ownership layering
    accDescr: Graders, benchmarks, and dataset acquisition depend downward on one shared contract owner and one metrics vocabulary; nothing depends upward.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    DATA["Dataset acquisition: hub fetch and offline cache (stage)"]:::stage
    BENCH["Benchmark implementations: problem builders over dataset rows (stage)"]:::stage
    GRADERS["Grader implementations: IO-free text and math grading; code grading runs in a sandboxed executor (stage)"]:::stage
    CONTRACTS["Shared accuracy contracts: evaluator seam, worker protocol, report types (store)"]:::store
    METRICS["Shared metrics vocabulary: grading result type (store)"]:::store
    DATA -->|"implements the resolver seam from"| BENCH
    DATA -->|"reports read failures through"| CONTRACTS
    BENCH -->|"builds problems and errors with"| CONTRACTS
    GRADERS -->|"implements the grader seam from"| CONTRACTS
    GRADERS -->|"returns grading results defined by"| METRICS
    CONTRACTS -->|"composes grading results from"| METRICS
```

The layering keeps grading logic testable without a network, a dataset, or a
runtime: a grader takes `(response_text, ground_truth)` and returns a
`GradingResult`. Everything heavier lives in a crate above it. Graders are
IO-free with one exception: the code-execution grader can drive an optional
sandboxed Python executor (`BubblewrapPythonExecutor`) for LiveCodeBench.

## 2. The three seams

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
    accTitle: Flowchart for the three accuracy seams
    accDescr: A resolver turns a benchmark name into rows, a benchmark turns rows into scored problems for the ordinary inference path, and a grader validates its prerequisites before dispatch and grades captured responses with retained diagnostics.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    NAME["Benchmark name (input)"]:::src -->|"resolves the named benchmark"| RESOLVER["Dataset resolver seam (stage)"]:::stage
    RESOLVER -->|"resolves to rows plus immutable source identity"| SOURCE["Dataset source seam (stage)"]:::stage
    SOURCE -->|"serves validation and test split rows"| BENCH["Benchmark seam (stage)"]:::stage
    BENCH -->|"builds preformatted problems: chat messages, generation settings, ground truth"| RUN["Ordinary inference path (stage)"]:::stage
    GRADER["Grader seam (stage)"]:::stage -->|"fails fast on missing backend prerequisites before dispatch"| RUN
    RUN -->|"captured response text plus ground truth"| GRADE["Per-response grading with retained extraction diagnostics (result)"]:::out
    GRADER -->|"grades one response against ground truth"| GRADE
```

The seams, as code: a benchmark exposes `name()` and
`load_problems(&dyn DatasetSource, &BenchmarkConfig) -> Vec<BenchmarkProblem>`;
a dataset source exposes `load_rows(split) -> Vec<Value>`; a resolver exposes
async `resolve(benchmark) -> ResolvedDataset`; and a grader exposes `name()`,
`export_name()`, `check_available()`, and
`grade(response_text, ground_truth) -> GradingResult`.

`Grader::check_available` is the piece worth calling out. A grader that needs a
sandboxed Python executor validates that prerequisite *before any request is
dispatched*, so a missing backend fails immediately rather than after a full run
has already spent time and tokens.

`grade` retains extraction diagnostics rather than returning a bare boolean,
which is what makes a wrong answer distinguishable from an unparseable one.

## 3. Native graders and benchmarks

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
    accTitle: Flowchart for default grader assignment across the native benchmarks
    accDescr: Each of the eleven native benchmarks sends captured responses to a default grader drawn from the nine native graders; only exact-match and expression serve more than one benchmark.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    B_MMLU_PRO["mmlu-pro (benchmark)"]:::stage -->|"sends captured responses to"| G_MMLU_PRO["mmlu-pro (grader)"]:::stage
    B_MMLU["mmlu (benchmark)"]:::stage -->|"sends captured responses to"| G_MC["multiple-choice (grader)"]:::stage
    B_AIME["aime (benchmark)"]:::stage -->|"sends captured responses to"| G_MATH["math (grader)"]:::stage
    B_HS["hellaswag (benchmark)"]:::stage -->|"sends captured responses to"| G_EXACT["exact-match (grader)"]:::stage
    B_BBH["bigbench (benchmark)"]:::stage -->|"sends captured responses to"| G_EXACT
    B_AIME24["aime24 (benchmark)"]:::stage -->|"sends captured responses to"| G_EXPR["expression (grader)"]:::stage
    B_AIME25["aime25 (benchmark)"]:::stage -->|"sends captured responses to"| G_EXPR
    B_M500["math-500 (benchmark)"]:::stage -->|"sends captured responses to"| G_LATEX["latex (grader)"]:::stage
    B_GSM["gsm8k (benchmark)"]:::stage -->|"sends captured responses to"| G_GSM["gsm8k (grader)"]:::stage
    B_GPQA["gpqa-diamond (benchmark)"]:::stage -->|"sends captured responses to"| G_GPQA["gpqa (grader)"]:::stage
    B_LCB["lcb-codegeneration (benchmark)"]:::stage -->|"sends captured responses to"| G_CODE["code-execution (grader)"]:::stage
```

Each native grader is a Rust implementation of the corresponding Python AIPerf
accuracy plugin, covered by pinned regression vectors. An omitted
grading-engine selection resolves per grader: `native` only where the Rust
grader is proven equivalent to Python AIPerf's, otherwise the `python` engine, which
runs the vendored Python AIPerf grader classes in a supervised private helper pool so
those graders score exactly as Python AIPerf does. The explicit `native` engine
carries a "not comparable with Python AIPerf" disclosure label on every output surface
(general math/expression/LaTeX parity with Python AIPerf is not established). A run can also override a
benchmark's default grader with `--accuracy-grader`.

## 4. Dataset resolution, Python-free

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
    accTitle: Flowchart for python-free dataset resolution
    accDescr: One resolver seam selects a live hub fetch or an offline local cache; both yield the same rows-plus-immutable-identity source, and neither needs a Python process.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef store fill:#FFF1DC,stroke:#CC7000,color:#183153
    NAME["Benchmark name (input)"]:::src -->|"selects the resolver for the named benchmark"| RES{"Dataset resolver seam (decision)"}
    RES -->|"default"| HF["Live Hugging Face hub fetch: parquet to in-memory rows (stage)"]:::stage
    RES -->|"offline cache override"| LOC["Offline local cache: JSON files to in-memory rows (stage)"]:::stage
    HF -->|"yields"| SRC["Resolved dataset: rows plus immutable source identity (store)"]:::store
    LOC -->|"yields"| SRC
    SRC -->|"serves validation and test split rows"| SPLIT["Benchmark problem loading (stage)"]:::stage
```

A run can also be pinned to exact local files for reproducibility: the JSON
dataset source builds from explicit validation and test paths. Setting
`AIPERF_ACCURACY_DATASET_DIR` (presence-only) selects the offline cache resolver
over the default hub fetch for deterministic or air-gapped runs. Neither
resolver requires a Python process.

## 5. Native-first, with a supervised fallback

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
    accTitle: Flowchart for native-first evaluator selection
    accDescr: A benchmark covered by the native registry runs the native evaluator — grading in-process under the native engine or through a supervised Python grader pool for the graders whose per-grader default is python; any other benchmark falls back to a supervised Python worker that receives only completed response text and returns only grade results.
    classDef src fill:#E7F7EF,stroke:#23845B,color:#183153
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    REQ["Benchmark requested (input)"]:::src -->|"checks native coverage of the requested benchmark"| COV{"Covered by the native registry? (decision)"}
    COV -->|"yes"| NAT["Native evaluator (stage)"]:::stage
    COV -->|"no"| PY["Supervised Python/Lighteval worker: never contacts an inference server (stage)"]:::stage
    RUN["Ordinary inference path (stage)"]:::stage -->|"hands completed response text only"| PY
    NAT -->|"native grader engine (default for exact-match, code execution and extension graders): grades in-process"| IPG["In-process grading (stage)"]:::stage
    NAT -->|"python grader engine (default for graders not yet verified equivalent to Python AIPerf's): routes grading to a supervised pool started at load"| POOL["Supervised Python grader pool (stage)"]:::stage
    IPG -->|"grading results"| RPT["Accuracy scores and failures joined into the committed native report (result)"]:::out
    POOL -->|"grade results only"| RPT
    PY -->|"grade results over versioned JSONL stdio; ground truth and hidden tests stay in the worker"| RPT
```

The split protects two different things. Keeping ground truth and hidden tests
inside the evaluator means benchmark contamination cannot leak through AIPerf's
own artifacts. Keeping the worker off the network means it cannot accidentally
become a second, unmeasured client.

Because `aiperf-engine` cannot depend on `aiperf_workloads::accuracy` (`dataset` module) without a
cycle, the native evaluator is injected *above* the runtime by the host's native
accuracy glue, which supplies a `StaticAccuracyEvaluatorFactory`
and a `NativeAIPerfRegistryFactory` that layers the otherwise-unregistered
`static_accuracy` workload onto the stock registry. See
[Extension Registry Architecture](rust-extension-registry.md).

## 6. Run lifecycle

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
    accTitle: Flowchart for the accuracy run lifecycle
    accDescr: Problems load and grader prerequisites validate before dispatch; grading waits for dispatch drain, so evaluator latency never contaminates measured request latency.
    classDef stage fill:#E9F0FF,stroke:#3468D4,color:#183153
    classDef out fill:#F0EDFF,stroke:#7254D6,color:#183153
    PREP["Evaluator start and problem loading (stage)"]:::stage -->|"supplies the selected graders"| AVAIL["Grader prerequisite validation for every selected grader (stage)"]:::stage
    AVAIL -->|"releases problems after checks pass"| ISSUE["Problems issued through the ordinary scheduler (stage)"]:::stage
    ISSUE -->|"dispatches through"| TRANSPORT["Ordinary transport, parser, observer, metrics (stage)"]:::stage
    TRANSPORT -->|"terminal responses"| CAPTURE["Terminal response capture (stage)"]:::stage
    CAPTURE -->|"captured responses wait for"| DRAIN["Dispatch drain (stage)"]:::stage
    DRAIN -->|"drained captures"| GRADE["Batch grading (stage)"]:::stage
    GRADE -->|"accuracy scores and failures"| JOIN["Scores and failures joined into the committed native report (result)"]:::out
    JOIN -->|"committed report"| EXPORT["Accuracy CSV, JSONL, and console exporters (result)"]:::out
```

Grading runs after drain, so evaluator latency never contaminates measured
request latency. The report types live in `aiperf_results::accuracy::report` rather
than the runtime specifically so they can be shared without dragging in the
scheduler, transport, and dataset planes — and the runtime re-exports them from
`crate::accuracy` so in-crate paths resolve unchanged.

## Code evidence

- Control-plane framing: the engine's capture-side accuracy control plane.
- Evaluator seam and protocol: the results crate's accuracy seam, its protocol
  types, and its worker.
- Report types: the results crate's accuracy report types.
- Grading engine selection: the core crate's grader-engine selection and the
  model configuration that feeds it.
- Grader trait and implementations: the results crate's accuracy graders, the
  grader trait, and the per-grader implementations; the grader registration
  declarations live alongside them.
- Benchmark trait and implementations: the workloads crate's accuracy
  benchmarks, the benchmark trait, and the per-benchmark suites; the benchmark
  registration declarations live alongside them.
- Benchmark registry with the pre-dispatch prerequisite check: the engine's
  capture-side accuracy registry; benchmark metadata and default-grader
  assignments are declared with the workloads crate's benchmarks.
- Dataset seams: the workloads crate's benchmark source and resolver seams plus
  its accuracy dataset types.
- Native-first injection: the host's native accuracy glue in the aiperf crate.
- Run integration: the engine's capture-side accuracy run integration, with the
  post-drain grading call site in the runtime's sidecar composition step.
