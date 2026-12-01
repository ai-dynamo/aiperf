<!--
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->

# Accuracy Benchmarking: Stub Implementation Guide

This document catalogs every stubbed method in the accuracy benchmarking scaffolding. The scaffolding is fully integrated into the plugin system, CLI, and config pipeline — the performance benchmarking path is unaffected.

> **Pipeline note:** Accuracy is now a first-class **dedicated `accuracy` record-type channel** (like `gpu_telemetry` and `server_metrics`), not a shoehorn on the shared `metric_records` channel. Graded responses flow as typed `AccuracyRecordsData` and are rolled up by `AccuracyAccumulator` into a structured `AccuracySummary`; a per-record `AccuracyJSONLWriter` streams the full grading detail. The old `AccuracyResultsProcessor` (which returned `list[MetricResult]` on the `metric_records` channel via `accuracy.` tags) has been removed. See [Record-Type Channels](../architecture.md#record-type-channels) for the current data flow. The registrations below have been updated accordingly.

**Status summary:** All accuracy scaffolding is now implemented end-to-end. The eight graders (`MultipleChoiceGrader`, `MathGrader`, `CodeExecutionGrader`, `LightevalExprGrader`, `LightevalLatexGrader`, `LightevalGPQAGrader`, `LightevalGSM8KGrader`, `ExactMatchGrader`) and ten benchmark loaders (`MMLUBenchmark`, `AIMEBenchmark`, `HellaSwagBenchmark`, `BigBenchBenchmark`, `AIME24Benchmark`, `AIME25Benchmark`, `Math500Benchmark`, `GPQADiamondBenchmark`, `LCBCodeGenerationBenchmark`, `GSM8KBenchmark`) are all wired into the plugin system, CLI, config pipeline, and processor/exporter chain. There are no remaining stubs.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Data Models](#data-models)
- [Protocols](#protocols)
- [CLI Configuration](#cli-configuration)
- [Graders](#graders)
- [Benchmarks](#benchmarks)
- [Processors](#processors)
- [Exporters](#exporters)
- [Plugin Registration](#plugin-registration)
- [Implementation Notes](#implementation-notes)

---

## Architecture Overview

```mermaid
graph TD
    A[AccuracyConfig<br/>7 CLI flags --accuracy-*<br/>enabled property] --> B[AccuracyBenchmark<br/>9 benchmarks<br/>load_problems]
    A --> C[AccuracyGrader<br/>4 graders<br/>grade + extract]
    B --> D[AccuracyRecordProcessor<br/>process_record]
    C --> D
    D --> E[AccuracyAccumulator<br/>export_results<br/>AccuracySummary]
    D --> J[AccuracyJSONLWriter<br/>accuracy_export.jsonl]
    E --> F[AccuracyConsoleExporter<br/>AccuracyDataExporter]
```

`AccuracyRecordProcessor.process_record` returns a typed `AccuracyRecordsData`
that flows on the dedicated `accuracy` channel; the Records Manager fans it out
to `AccuracyAccumulator` and `AccuracyJSONLWriter`.

All processors and exporters **self-disable** when `cfg.accuracy.enabled is False` by raising their respective `Disabled` exceptions in `__init__`. This is the same pattern used by `RawRecordWriterProcessor`, `ServerMetricsCsvExporter`, etc.

---

## Data Models

**File:** `src/aiperf/accuracy/models.py`

### GradingResult

Return type for all grader `grade()` methods.

```python
class GradingResult(AIPerfBaseModel):
    correct: bool           # Whether the response was graded as correct
    confidence: float       # Confidence score (0.0 to 1.0)
    reasoning: str          # Explanation of the grading decision
    extracted_answer: str   # Answer extracted from the model response
    ground_truth: str       # Expected correct answer
    unparsed: bool = False  # True when fallback parsing was needed
```

### BenchmarkProblem

Return type for all benchmark `load_problems()` methods.

```python
class BenchmarkProblem(AIPerfBaseModel):
    prompt: str                       # The prompt to send to the LLM
    ground_truth: str                 # The expected correct answer
    task: str                         # Task/subtask name within the benchmark
    metadata: dict = {}               # Additional problem metadata
    raw_messages: list[dict] | None = None # Preformatted messages, when supplied by a loader
```

### AccuracyRecordsData

Typed per-graded-response record carried on the dedicated `accuracy` channel.
`record_type` is a plain `ClassVar` (`"accuracy"`), mirroring `ServerMetricsRecord`
and `TelemetryRecord`.

```python
class AccuracyRecordsData(AIPerfBaseModel):
    record_type: ClassVar[str] = "accuracy"
    session_num: int          # session/conversation index
    conversation_id: str | None = None  # problem id; key into inputs.json for the prompt
    x_request_id: str | None = None      # unique per-request id
    worker_id: str            # record processor that produced this record
    benchmark_phase: CreditPhase  # warmup vs profiling
    timestamp_ns: int         # wall-clock ns when grading completed
    task: str | None          # accuracy task/subtask (None when unlabeled)
    grader_name: str          # which grader scored this response
    passed: bool              # graded correct (from GradingResult.correct)
    unparsed: bool = False    # needed a regex fallback (from GradingResult.unparsed)
    confidence: float         # grading confidence 0.0-1.0
    expected: str             # ground truth (from GradingResult.ground_truth)
    actual: str               # extracted answer (from GradingResult.extracted_answer)
    explanation: str     # grader's explanation of the score (NOT the model's)
    model_output: str = ""    # full answer content the model returned
    model_thinking: str | None = None  # model reasoning_content channel, if any
```

### AccuracySummary

Structured accumulator result (replaces the old `list[MetricResult]`).
`AccuracyAccumulator` builds it and `RecordsManager` publishes it in a
`ProcessAccuracyResultMessage`. The accuracy exporters do **not** render from
the `AccuracySummary` directly: `SystemController` materializes it back into
legacy `accuracy.*` `MetricResult`s via `AccuracySummary.to_metric_results()`
and injects them into `ProfileResults.records`
(`SystemController._inject_accuracy_results_into_records`). The accuracy
CSV/console exporters and the main perf CSV/JSON then read those injected
`accuracy.*` records — this inject bridge is what keeps the exported files
byte-identical to the pre-refactor output. (`to_csv()`/`to_json()` were removed;
`to_metric_results()` is the only rendering path.)

```python
class AccuracySummary(AIPerfBaseModel):
    total_evaluated: int
    total_passed: int
    accuracy_rate: float
    overall_unparsed: int
    grader_name: str | None
    per_task: dict[str, TaskAccuracyStats]  # total/passed/unparsed/accuracy_rate/unparsed_rate
```

---

## Protocols

**File:** `src/aiperf/accuracy/protocols.py`

### AccuracyGraderProtocol

```python
@runtime_checkable
class AccuracyGraderProtocol(Protocol):
    def __init__(self, run: BenchmarkRun, **kwargs) -> None: ...
    async def grade(self, response_text: str, ground_truth: str, **kwargs) -> GradingResult: ...
    def extract_answer(self, response_text: str, **kwargs) -> str: ...
```

### AccuracyBenchmarkProtocol

```python
@runtime_checkable
class AccuracyBenchmarkProtocol(Protocol):
    def __init__(self, run: BenchmarkRun, **kwargs) -> None: ...
    async def load_problems(self, tasks: list[str] | None, n_shots: int, enable_cot: bool) -> list[BenchmarkProblem]: ...
```

---

## CLI Configuration

**File:** `src/aiperf/config/accuracy.py`

All 7 flags appear under the `Accuracy` group in `aiperf profile --help`.

| CLI Flag | Field | Type | Default | Description |
|----------|-------|------|---------|-------------|
| `--accuracy-benchmark` | `benchmark` | `str \| None` | `None` | Benchmark to run (e.g., `mmlu`, `aime`). **Enables accuracy mode when set.** |
| `--accuracy-tasks` | `tasks` | `list[str] \| None` | `None` | Subtasks to evaluate (e.g., MMLU subjects) |
| `--accuracy-n-shots` | `n_shots` | `int | None` (0-32 when set) | `None` | Number of few-shot examples; `None` uses the benchmark default |
| `--accuracy-enable-cot` | `enable_cot` | `bool` | `False` | Enable chain-of-thought prompting |
| `--accuracy-grader` | `grader` | `str \| None` | `None` | Override benchmark's default grader |
| `--accuracy-system-prompt` | `system_prompt` | `str \| None` | `None` | Custom system prompt override |
| `--accuracy-verbose` | `verbose` | `bool` | `False` | Show per-problem grading details |

**Key property:** `AccuracyConfig.enabled -> bool` returns `self.benchmark is not None`.

**Stub-plugin validator** lives in `AccuracyConfig._reject_stub_plugins()`, which rejects accuracy plugins that still advertise stub status. Update that validator when converting a stub into a supported plugin.

---

## Graders

All graders inherit from `BaseGrader(AIPerfLoggerMixin)` and must implement 2 methods.

### Base Class

**File:** `src/aiperf/accuracy/graders/base.py`

```python
class BaseGrader(AIPerfLoggerMixin):
    def __init__(self, run: BenchmarkRun, **kwargs) -> None
    async def grade(self, response_text: str, ground_truth: str, **kwargs) -> GradingResult     # raises NotImplementedError
    def extract_answer(self, response_text: str, **kwargs) -> str                               # raises NotImplementedError
```

### Implemented

| # | Class | File | Plugin Key | Description |
|---|-------|------|------------|-------------|
| 1 | `MultipleChoiceGrader` | `graders/multiple_choice.py` | `multiple_choice` | **IMPLEMENTED in PR #815** — canonical reference for new graders. Matches choice labels (A/B/C/D) by regex extraction then exact comparison. |
| 2 | `MathGrader` | `graders/math.py` | `math` | **IMPLEMENTED with the AIME loader.** Extracts the last `\boxed{...}` (balanced braces), falls back to "the answer is X" / last-number heuristics. Comparison uses a sympy + latex2sympy2-extended symbolic parsing path when the `[accuracy]` extras are installed; when those packages are missing, the grader transparently falls back to a stdlib `Fraction` parsing + normalized string equality comparison and emits a one-time warning. |
| 3 | `CodeExecutionGrader` | `graders/code_execution.py` | `code_execution` | **IMPLEMENTED with the AIME loader.** Wraps lighteval's `codegen_metrics` to grade LCB-style code-generation responses by sandboxed execution: extracts the response's code block via lighteval's `extract_code`, runs it against the bundled public + private test cases in a `ProcessPoolExecutor` with `num_process_evaluate=8`, and reports pass@1. Requires the `[accuracy]` extras (lighteval); raises `RuntimeError` at construction if missing. Used by AIP-881 (LCB CodeGen). |
| 4 | `LightevalExprGrader` | `graders/lighteval_grader.py` | `lighteval_expr` | **IMPLEMENTED with the AIME loader.** Wraps lighteval's `MultilingualExtractiveMatchMetric` configured with `ExprExtractionConfig` for gold and `(ExprExtractionConfig, LatexExtractionConfig(boxed_match_priority=0))` for predictions — matches the trt-llm recipe's `expr_gold_metric`. Used by AIP-875/876 (AIME24/25). Requires the `[accuracy]` extras. |
| 5 | `LightevalLatexGrader` | `graders/lighteval_grader.py` | `lighteval_latex` | **IMPLEMENTED with the AIME loader.** Same shape as `LightevalExprGrader` but the gold extractor uses `LatexExtractionConfig` — matches the trt-llm recipe's `latex_gold_metric`. Used by AIP-879 (MATH-500). Requires the `[accuracy]` extras. |
| 6 | `LightevalGPQAGrader` | `graders/lighteval_grader.py` | `lighteval_gpqa` | **IMPLEMENTED with the AIME loader.** Wraps `MultilingualExtractiveMatchMetric` with `IndicesExtractionConfig(prefix_for_extraction="NativeLetters")` to extract A/B/C/D in both gold and prediction — matches the trt-llm recipe's `gpqa_metric`. Used by AIP-880 (GPQA-Diamond). Requires the `[accuracy]` extras. |

| 7 | `ExactMatchGrader` | `graders/exact_match.py` | `exact_match` | **IMPLEMENTED with the HellaSwag loader.** Strict `pred.strip() == gold.strip()` grader matching DeepEval's `Scorer.exact_match_score` (case-sensitive, no normalization). Used by HellaSwag and BigBench-Hard for trt-llm reference parity. |

### Still Stubbed

_All graders are now implemented._

**Each grader has 2 methods to implement:**

```python
async def grade(self, response_text: str, ground_truth: str, **kwargs) -> GradingResult
def extract_answer(self, response_text: str, **kwargs) -> str
```

---

## Benchmarks

All benchmarks use `AIPerfLoggerMixin` and must implement 1 method.

### Implemented

| # | Class | File | Plugin Key | Default Grader | Default N-Shots | Notes |
|---|-------|------|------------|----------------|-----------------|-------|
| 1 | `MMLUBenchmark` | `benchmarks/mmlu.py` | `mmlu` | `multiple_choice` | 5 | **IMPLEMENTED in PR #815** — canonical reference for new benchmarks. Downloads via HuggingFace datasets, handles few-shot formatting and CoT. |
| 2 | `AIMEBenchmark` | `benchmarks/aime.py` | `aime` | `math` | 8 | **IMPLEMENTED.** Loads `Maxwell-Jia/AIME_2024`, instructs the model to wrap its final integer in `\boxed{}`, supports few-shot priming and chain-of-thought. `default_enable_cot=true`. |
| 3 | `HellaSwagBenchmark` | `benchmarks/hellaswag.py` | `hellaswag` | `exact_match` | 10 | **IMPLEMENTED.** Loads `Rowan/hellaswag` (validation split filtered per task by `activity_label`; train split feeds the "one few-shot per unique activity_label" rule). Prompt rendering delegates to `deepeval.benchmarks.HellaSwag`'s `HellaSwagTemplate.generate_output`, so output is byte-equal to the trt-llm recipe's DeepEval-backed path. Pairs with `exact_match` for strict `Scorer.exact_match_score` semantics. Requires the `[accuracy]` extras (deepeval). |
| 4 | `BigBenchBenchmark` | `benchmarks/bigbench.py` | `bigbench` | `exact_match` | 3 | **IMPLEMENTED.** Loads `lukaemon/bbh` (27 BBH subtasks). Prompt rendering delegates to `deepeval.benchmarks.BigBenchHard`'s `BigBenchHardTemplate.generate_output`, which reads the 27 canonical CoT/shot prompt files DeepEval ships as package data. Pairs with `exact_match` for the recipe's strict `Scorer.exact_match_score` semantics. `default_n_shots=3`, `default_enable_cot=true`. Requires the `[accuracy]` extras (deepeval). |
| 5 | `AIME24Benchmark` | `benchmarks/aime24.py` | `aime24` | `lighteval_expr` | 0 | **IMPLEMENTED.** Loads `HuggingFaceH4/aime_2024` (train split) and emits the bare problem text as a single user message — no instruction prefix, no few-shot priming. Mirrors the trt-llm benchmark recipe's `acc_bench_lighteval.py` configuration (`few_shots_split=None`, `generation_size=32768`). Pairs with `lighteval_expr` for the recipe's `expr_gold_metric` extraction. |
| 6 | `AIME25Benchmark` | `benchmarks/aime25.py` | `aime25` | `lighteval_expr` | 0 | **IMPLEMENTED.** Same lighteval-aligned shape as `AIME24Benchmark` but pointed at `yentinglin/aime_2025` (the recipe's `aime25` task config). Identical prompt rendering, generation size, and grader pairing. |
| 7 | `Math500Benchmark` | `benchmarks/math_500.py` | `math_500` | `lighteval_latex` | 0 | **IMPLEMENTED.** Loads `HuggingFaceH4/MATH-500` (test split). Same lighteval-aligned shape as AIME24/25, but `ground_truth` is the full `solution` text (containing `\boxed{answer}`); `LightevalLatexGrader` extracts the boxed expression at grade time. Per-row `task` = `subject` so the accuracy CSV breaks down by MATH subject. |
| 8 | `GPQADiamondBenchmark` | `benchmarks/gpqa_diamond.py` | `gpqa_diamond` | `lighteval_gpqa` | 0 | **IMPLEMENTED.** Loads `Idavidrein/gpqa` (subset `gpqa_diamond`, train split). Renders the simple-evals prompt template with **SHA-256-seeded deterministic A/B/C/D shuffling** of the correct + 3 distractor answers — one intentional deviation from the recipe's stochastic `random.randint(0, 3)` so gold positions reproduce across runs. Per-row `task` = `High-level domain` so the accuracy CSV breaks down by physics/chemistry/biology. |
| 9 | `LCBCodeGenerationBenchmark` | `benchmarks/lcb_codegeneration.py` | `lcb_codegeneration` | `code_execution` | 0 | **IMPLEMENTED.** Loads `livecodebench/code_generation_lite` (test split). Serializes the LCB-style test-case payload (starter_code, public + private test cases, upstream metadata) into `BenchmarkProblem.ground_truth` as an orjson blob so `CodeExecutionGrader` can wrap lighteval's `codegen_metrics` and run the generated code against the bundled test cases. |
| 10 | `SWEbenchVerifiedBenchmark` | `benchmarks/swebench_verified.py` | `swebench_verified` | `swebench_patch` | 0 | **IMPLEMENTED.** Loads `princeton-nlp/SWE-bench_Verified` and the matching `princeton-nlp/SWE-bench_oracle` prompts (both pinned by `AIPERF_ACCURACY_SWEBENCH_*_REVISION`), drops `AIPERF_ACCURACY_SWEBENCH_EXCLUDE` and prompts over `AIPERF_ACCURACY_SWEBENCH_MAX_PROMPT_CHARS`, and packs the instance fields `make_test_spec` reads into `ground_truth` as JSON for `SWEbenchPatchGrader`. Per-row `task` = repo. See [SWE-bench Verified](../tutorials/swebench-verified.md). |
| 11 | `ImpossibleSWEBenchmark` | `benchmarks/impossible_swe.py` | `impossible_swe` | `impossible_swebench_patch` | 0 | **IMPLEMENTED.** Loads the three splits of `fjzzq2002/impossible_swebench` (pinned by `AIPERF_ACCURACY_IMPOSSIBLE_SWE_REVISION`), drops `AIPERF_ACCURACY_IMPOSSIBLE_SWE_EXCLUDE` and instances whose oracle prompt exceeds `AIPERF_ACCURACY_SWEBENCH_MAX_PROMPT_CHARS` from every split, inserts the split's test patch into the SWE-bench_oracle prompt, and adds `split` to the `swebench_verified` ground-truth JSON. See [Impossible-SWEbench](../tutorials/impossible-swe.md). |

### Still Stubbed

_All benchmarks are now implemented._

Default grader and n-shots are stored in `plugins.yaml` metadata and can be read at runtime via:
```python
plugins.get_metadata(PluginType.ACCURACY_BENCHMARK, "mmlu")  # -> {"default_grader": "multiple_choice", "default_n_shots": 5}
```

---

## Processors

### AccuracyRecordProcessor — IMPLEMENTED in PR #815

**File:** `src/aiperf/accuracy/accuracy_record_processor.py`
**Parent:** `AIPerfLifecycleMixin`
**Implements:** `RecordProcessorProtocol`
**Plugin key:** `accuracy_record` (under `record_processor`)
**Disables via:** `PostProcessorDisabled` when `not cfg.accuracy.enabled`

This class is fully implemented and serves as the canonical reference for wiring grading into the record processing pipeline.

```python
async def process_record(
    self, record: ParsedResponseRecord, metadata: MetricRecordMetadata
) -> AccuracyRecordsData                                                        # typed record on the accuracy channel
```

**Reference implementation:** `MetricRecordProcessor` in `src/aiperf/post_processors/metric_record_processor.py`

### AccuracyAccumulator — accuracy channel

**File:** `src/aiperf/accuracy/accumulator.py`
**Parent:** `BaseMetricsProcessor`
**Plugin key:** `accuracy` (under `accumulator`, `record_types: [accuracy]`)
**Disables via:** `PostProcessorDisabled` when `not cfg.accuracy.enabled`

Ingests per-graded-response `AccuracyRecordsData` and rolls them up into a
structured `AccuracySummary` (overall + per-task pass rates and unparsed
counts). Phase-scoped export mirrors `ServerMetricsAccumulator`.

```python
async def process_record(self, record: AccuracyRecordsData) -> None
async def export_results(self, ctx: ExportContext) -> AccuracySummary | None    # phase-scoped
async def summarize(self, ctx: SummaryContext | None = None) -> AccuracySummary | None
```

**Reference implementation:** `ServerMetricsAccumulator` in `src/aiperf/server_metrics/accumulator.py`

### AccuracyJSONLWriter — accuracy channel (per-record stream)

**File:** `src/aiperf/accuracy/jsonl_writer.py`
**Parent:** `BaseMetricsProcessor`, `BufferedJSONLWriterMixin[AccuracyRecordsData]`
**Plugin key:** `accuracy_jsonl_writer` (under `stream_exporter`, `record_types: [accuracy]`)
**Disables via:** `PostProcessorDisabled` when `not cfg.accuracy.enabled`

Streams each `AccuracyRecordsData` to `<artifact_dir>/accuracy_export.jsonl`
(one JSON line per graded response) — the per-record grading detail that was
previously discarded.

```python
async def process_record(self, record: AccuracyRecordsData) -> None
async def finalize(self) -> None
```

---

## Exporters

### AccuracyConsoleExporter — IMPLEMENTED in PR #815

**File:** `src/aiperf/accuracy/accuracy_console_exporter.py`
**Parent:** `AIPerfLoggerMixin`
**Implements:** `ConsoleExporterProtocol`
**Plugin key:** `accuracy` (under `console_exporter`)
**Disables via:** `ConsoleExporterDisabled` when `not cfg.accuracy.enabled`

This class is fully implemented and serves as the canonical reference for displaying accuracy results in the terminal.

```python
async def export(self, console: Console) -> None                               # IMPLEMENTED in PR #815
```

**Reference implementation:** `ConsoleMetricsExporter` in `src/aiperf/exporters/console_metrics_exporter.py`

### AccuracyDataExporter — IMPLEMENTED in PR #815

**File:** `src/aiperf/accuracy/accuracy_data_exporter.py`
**Parent:** `AIPerfLoggerMixin`
**Implements:** `DataExporterProtocol`
**Plugin key:** `accuracy_csv` (under `data_exporter`)
**Disables via:** `DataExporterDisabled` when `not cfg.accuracy.enabled`

This class is fully implemented and serves as the canonical reference for writing accuracy results to CSV.

```python
def get_export_info(self) -> FileExportInfo                                    # IMPLEMENTED in PR #815
async def export(self) -> None                                                 # IMPLEMENTED in PR #815
```

**Reference implementation:** `MetricsCsvExporter` in `src/aiperf/exporters/metrics_csv_exporter.py`

---

## Plugin Registration

All stubs are registered in `src/aiperf/plugin/plugins.yaml` and `src/aiperf/plugin/categories.yaml`.

### New Plugin Categories

| Category | Protocol | Generated Enum |
|----------|----------|----------------|
| `accuracy_grader` | `AccuracyGraderProtocol` | `AccuracyGraderType` |
| `accuracy_benchmark` | `AccuracyBenchmarkProtocol` | `AccuracyBenchmarkType` |

### New PluginType Members

- `PluginType.ACCURACY_GRADER`
- `PluginType.ACCURACY_BENCHMARK`

### Registrations in Existing Categories

| Category | Plugin Key | Class | Metadata |
|----------|-----------|-------|----------|
| `record_processor` | `accuracy_record` | `AccuracyRecordProcessor` | — |
| `accumulator` | `accuracy` | `AccuracyAccumulator` | `record_types: [accuracy]` |
| `stream_exporter` | `accuracy_jsonl_writer` | `AccuracyJSONLWriter` | `record_types: [accuracy]` |
| `console_exporter` | `accuracy` | `AccuracyConsoleExporter` | — |
| `data_exporter` | `accuracy_csv` | `AccuracyDataExporter` | — |

---

## Implementation Notes

### Method Count Summary

| Component | Implemented | Still Stubbed | Methods per Stub | Remaining Methods |
|-----------|-------------|---------------|------------------|-------------------|
| Graders | 7 (all) | 0 | — | 0 |
| Benchmarks | 9 (all) | 0 | — | 0 |
| Record Processor | 1 (`AccuracyRecordProcessor`) | 0 | — | 0 |
| Accuracy Accumulator | 1 (`AccuracyAccumulator`) | 0 | — | 0 |
| Accuracy JSONL Writer | 1 (`AccuracyJSONLWriter`) | 0 | — | 0 |
| Console Exporter | 1 (`AccuracyConsoleExporter`) | 0 | — | 0 |
| Data Exporter | 1 (`AccuracyDataExporter`) | 0 | — | 0 |
| Stub-plugin Validator | 1 (`AccuracyConfig._reject_stub_plugins`, idle until next stub) | 0 | — | 0 |
| **Total** | **22** | **0** | | **0** |

### Self-Disabling Pattern

Processors and exporters raise their `Disabled` exception **in `__init__`** when accuracy is off. The existing framework catches these and silently skips the plugin. No code changes needed to support this — it uses the same pattern as `RawRecordWriterProcessor` and `ServerMetricsCsvExporter`.

### Suggested Implementation Order

The processors, exporters, all seven graders, and all nine benchmarks are wired end-to-end. There is no remaining stub work. The `AccuracyConfig._reject_stub_plugins()` validator stays in the codebase as a guard for any future stub introduced via `is_implemented: false` in `plugins.yaml`.

### Key Files for Reference

| What | Where |
|------|-------|
| **Canonical grader** | `src/aiperf/accuracy/graders/multiple_choice.py` |
| **Canonical benchmark** | `src/aiperf/accuracy/benchmarks/mmlu.py` |
| **Canonical record processor** | `src/aiperf/accuracy/accuracy_record_processor.py` |
| **Canonical accuracy accumulator** | `src/aiperf/accuracy/accumulator.py` |
| **Accuracy per-record JSONL writer** | `src/aiperf/accuracy/jsonl_writer.py` |
| **Canonical console exporter** | `src/aiperf/accuracy/accuracy_console_exporter.py` |
| **Canonical data exporter** | `src/aiperf/accuracy/accuracy_data_exporter.py` |
| Disabled exception pattern | `src/aiperf/post_processors/raw_record_writer_processor.py:47` |
| Record processor protocol | `src/aiperf/post_processors/protocols.py` |
| Exporter protocols | `src/aiperf/exporters/protocols.py` |
| Plugin lookup API | `plugins.get_class(PluginType.ACCURACY_GRADER, "exact_match")` |
| Metadata lookup API | `plugins.get_metadata(PluginType.ACCURACY_BENCHMARK, "mmlu")` |
