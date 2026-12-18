<!--
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
-->
# Accuracy Benchmarking

Run accuracy evaluation alongside performance profiling using the `--accuracy-benchmark` flag.
For a separate, verifier-scored Harbor-compatible task, see
[Agentic Evaluations](agentic-evals.md) (`aiperf eval run task.yaml` with
`dataset.kind: local`); it does
not use this `aiperf profile` accuracy flag.

## Quick Start

```bash
# MMLU benchmark with 5-shot prompting (chat endpoint, aligned with lighteval)
aiperf profile Qwen/Qwen2.5-1.5B-Instruct \
  --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark mmlu \
  --accuracy-n-shots 5 \
  --num-requests 15000 \
  --concurrency 10 \
  --extra-inputs '{"temperature": 0, "stop": ["\n"]}'
```

```bash
# AIME competition math — defaults match the trt-llm benchmark recipe
# (8-shot, chain-of-thought on, `math` grader on the default `python` grading engine)
aiperf profile Qwen/Qwen2.5-7B-Instruct \
  --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark aime \
  --num-requests 30 \
  --concurrency 10 \
  --extra-inputs '{"temperature": 0}'
```

## trt-llm reference alignment

The `aime` benchmark is aligned with the trt-llm benchmark recipe's
DeepEval-backed AIME path
(`trt-llm-benchmark-recipe/src/accuracy/aime/`):

- **Dataset:** `Maxwell-Jia/AIME_2024`, train split.
- **Defaults:** `n_shots=8`, `enable_cot=True` (the recipe enforces
  `n_shots <= 8` and aiperf rejects a larger value).
- **Prompt format:** byte-equal to `AIMETemplate.generate_output` —
  `**Problem**: ... **Solution**: ... **Answer**: ...` blocks for
  few-shots (Solution only when CoT is on), trailing
  `Let's think step-by-step.` after the final `**Answer**:`.
- **System prompt (auto-injected):**
  `"Please reason step by step, and put your final answer within \\boxed{}."`
  This default is the `aime` benchmark's `default_system_prompt`. Override it with
  `--accuracy-system-prompt 'your prompt here'`. Pass `--accuracy-system-prompt ''`
  to disable injection.
- **Grader:** `math`. On the default `python` grading engine it runs Python
  AIPerf's SymPy-backed `MathGrader` (see [Grading engines](#grading-engines)).
  With `--accuracy-grader-engine native` the native `math` grader extracts
  boxed answers and compares through a stdlib normalization/fraction path
  without SymPy, so its scores can differ from Python AIPerf's.

### Per-benchmark default system prompts

| Benchmark | `default_system_prompt` |
|---|---|
| `aime` | `Please reason step by step, and put your final answer within \boxed{}.` |
| (others) | _none — pass via `--accuracy-system-prompt` if desired_ |

The CLI's `--accuracy-system-prompt` flag always wins; the per-benchmark
default is only consulted when the flag is unset. An empty-string default
in metadata is treated as no default (aiperf doesn't inject a zero-length
system message).

## Available Benchmarks

| Benchmark | Default grader | Default n-shots | Source |
|---|---|---|---|
| `mmlu` | `multiple_choice` | 5 | `lighteval/mmlu` (57 subjects; non-CoT parity, `--accuracy-enable-cot` for reasoning models) |
| `mmlu_pro` | `mmlu_pro` | 5 | `TIGER-Lab/MMLU-Pro` (14 categories, up to 10 options A-J, CoT-native) |
| `aime` | `math` | 8 | `Maxwell-Jia/AIME_2024` (trt-llm reference, 8-shot CoT) |
| `hellaswag` | `exact_match` | 10 | `Rowan/hellaswag` (trt-llm/DeepEval reference; one few-shot per unique activity_label) |
| `bigbench` | `exact_match` | 3 | `lukaemon/bbh` (trt-llm/DeepEval reference; 27 subtasks, canonical CoT/non-CoT prompt files) |
| `aime24` | `lighteval_expr` | 0 | `HuggingFaceH4/aime_2024` (trt-llm/lighteval reference, bare problem text, `expr_gold_metric`) |
| `aime25` | `lighteval_expr` | 0 | `yentinglin/aime_2025` (trt-llm/lighteval reference, bare problem text, `expr_gold_metric`) |
| `math_500` | `lighteval_latex` | 0 | `HuggingFaceH4/MATH-500` (trt-llm/lighteval reference, gold is full solution containing `\boxed{answer}`, `latex_gold_metric`) |
| `gpqa_diamond` | `lighteval_gpqa` | 0 | `Idavidrein/gpqa` subset `gpqa_diamond` (trt-llm/lighteval reference, simple-evals template with SHA-256-seeded deterministic A/B/C/D shuffling, `gpqa_metric`) |
| `lcb_codegeneration` | `code_execution` | 0 | `livecodebench/code_generation_lite` (trt-llm/lighteval reference; the `code_execution` grader runs the generated code against the bundled test cases in a native isolated executor) |
| `gsm8k` | `lighteval_gsm8k` | 0 | `gsm8k` subset `main` (trt-llm/lighteval reference, `gsm8k_leaderboard` config; prompt `"Question: {question}\nAnswer:"`, gold is the raw answer ending in `#### <number>`, `quasi_exact_match_gsm8k`) |

The canonical names are kebab-case (`mmlu-pro`, `math-500`, `gpqa-diamond`,
`lcb-codegeneration`); the snake_case spellings above are accepted aliases, as
are `bbh`/`bigbench-hard` for `bigbench`, `aime-2024`/`aime-2025` for
`aime24`/`aime25`, and `lcb:codegeneration`. Grader names likewise accept both
forms (`exact-match`/`exact_match`, and the `lighteval_*` names alias the
native `expression`, `latex`, `gpqa` and `gsm8k` graders).

Datasets are fetched natively from Hugging Face at pinned revisions. Set
`AIPERF_ACCURACY_DATASET_DIR` to read from an offline dataset cache directory
instead.

### LiveCodeBench (`lcb-codegeneration`) version pinning

The native resolver reads the raw JSONL release files of
`livecodebench/code_generation_lite` at a pinned revision, not a repository
loading script. `AIPERF_ACCURACY_LCB_RELEASE_TAG` selects one accepted release
form; the default is `v4_v5`.

```bash
export AIPERF_ACCURACY_LCB_RELEASE_TAG=v6
```

Accepted values are `release_latest`, `release_v1` through `release_v6`, a
single `v1` through `v6`, or a non-empty interval such as `v4_v5`. Each maps to
ordered `test.jsonl`, `test2.jsonl`, … files at the pinned repository
revision. Unsupported release syntax fails before any rows are read. Loading
needs no Python runtime, `datasets`, or `trust_remote_code`.

## MMLU chain-of-thought and reasoning models

The `mmlu` benchmark has two prompting modes, selected by
`--accuracy-enable-cot`:

- **Non-CoT (default) — lighteval parity.** The prompt ends in a bare
  `Answer:` trailer and the generation budget is `generation_size=5`
  (mapped to the turn's `max_tokens`), with the `["\n"]` stop sequence.
  This is byte-identical to lighteval's reference MMLU path: the server is
  expected to emit a single answer letter immediately. Use this for
  non-reasoning instruct models where you want reference-comparable scores.

- **CoT — `--accuracy-enable-cot`.** The instruction is extended with
  `Think step by step and then output the answer in the format of "The
  answer is (X)" at the end.`, the query gets a `Let's think step by step.`
  primer, and the generation budget is raised to the full
  `generation_size=4000` so the model has room for a reasoning trace before
  the final `The answer is (X)` line. The `multiple_choice` grader parses
  the trailing letter.

  ```bash
  aiperf profile my-model --url http://localhost:8000 \
    --endpoint-type chat \
    --accuracy-benchmark mmlu \
    --accuracy-enable-cot \
    --num-requests 15000 \
    --concurrency 10 \
    --extra-inputs '{"temperature": 0}'
  ```

For reasoning models whose traces are long enough to exhaust the 4000-token
budget before reaching the answer line, raise the budget with
`--extra-inputs '{"max_completion_tokens": 16000}'`. The `--extra-inputs`
value overrides the benchmark's `generation_size` (which is what the
benchmark maps into the turn `max_tokens`), so the model can finish its
reasoning:

```bash
aiperf profile my-model --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark mmlu \
  --accuracy-enable-cot \
  --num-requests 15000 \
  --concurrency 10 \
  --extra-inputs '{"temperature": 0, "max_completion_tokens": 16000}'
```

### Troubleshooting: 0% / all-unparsed against a reasoning model

An MMLU run that scores near 0% with (almost) every response flagged
`unparsed` against a **reasoning** model is expected in **non-CoT** mode.
The non-CoT prompt asks for a single answer letter under a 5-token budget,
but a reasoning model emits chain-of-thought that never reaches (or is
truncated before) a parseable letter, so extraction falls through every
tier. Graders read nonempty visible content first and fall back to the
reasoning text when content is missing or empty. This is not a grader bug. Fix
it by giving the model room to reason:

- add `--accuracy-enable-cot` (MMLU's CoT mode, full 4000-token budget), or
- switch to the CoT-native `mmlu_pro` benchmark (below).

## MMLU-Pro

The `mmlu_pro` benchmark ports TIGER-AI-Lab's MMLU-Pro
(`evaluate_from_api.py`) at parity:

- **Dataset:** `TIGER-Lab/MMLU-Pro`. Test split provides the graded
  questions; the validation split provides the per-category CoT few-shots.
- **Categories (14):** `biology`, `business`, `chemistry`,
  `computer science`, `economics`, `engineering`, `health`, `history`,
  `law`, `math`, `philosophy`, `physics`, `psychology`, `other`. Restrict
  with `--accuracy-tasks` (e.g. `--accuracy-tasks math,physics`); omit for
  all 14.
- **Options:** up to 10 per question, labeled `A`-`J` (`N/A` placeholder
  options are filtered out before lettering).
- **Defaults:** `default_n_shots: 5`, `default_enable_cot: true`,
  `default_grader: mmlu_pro`. MMLU-Pro is **CoT-native** — the per-category
  instruction always requests the `"The answer is (X)"` format and the
  generation budget is `generation_size=4000`.
- **Grader (`mmlu_pro`):** extracts the final `A`-`J` letter via the
  upstream 3-tier cascade — `answer is (X)` -> `Answer: X` -> the last lone
  in-range letter. A response parsed by a fallback tier (or not at all) is
  flagged `unparsed`.

Because MMLU-Pro defaults to CoT, it works with reasoning models out of the
box; as with MMLU CoT, raise the budget via
`--extra-inputs '{"max_completion_tokens": 16000}'` if long reasoning
traces get truncated before the answer line.

A **non-CoT** variant is available via `--accuracy-no-enable-cot`, which
switches the few-shots and the query to a bare `Answer:` trailer. This is an
AIPerf extension for quick low-latency runs and is **not** part of upstream
MMLU-Pro parity — use the default CoT mode for reference-comparable scores.

```bash
aiperf profile --model <model> --url <url>/v1 --endpoint-type chat --streaming \
  --tokenizer <model> --accuracy-benchmark mmlu_pro --num-requests 200 --concurrency 10 \
  --extra-inputs '{"temperature": 0}'
```

## CLI Flags

| Flag | Description | Default |
|------|-------------|---------|
| `--accuracy-benchmark` | Benchmark name (`mmlu`, `aime`, `hellaswag`, ...) | — |
| `--accuracy-tasks` | Specific subtasks (e.g., MMLU subjects). Accepts comma-separated values (`abstract_algebra,anatomy`) or repeated flags. Omit for all. | all |
| `--accuracy-n-shots` | Few-shot example count (0–32). `None` uses the benchmark default (e.g. MMLU=5). | benchmark default |
| `--accuracy-enable-cot` | Enable chain-of-thought prompting | false |
| `--accuracy-grader` | Override default grader (`multiple_choice`, `exact_match`, ...) | auto |
| `--accuracy-grader-engine` | Grading engine: `python` (runs the pinned Python AIPerf grader classes and is comparable with Python AIPerf for the recorded engine identity) or `native` (labelled not comparable with Python AIPerf) | per grader: `native` where the Rust grader is proven equivalent to Python AIPerf's or the `python` engine cannot serve it (`code_execution`, extension graders), otherwise `python` |
| `--accuracy-system-prompt` | Custom system prompt | — |
| `--accuracy-verbose` | Show per-problem grading details | false |

`--accuracy-verbose` logs one event per graded problem with the verdict
(`correct`, `unparsed`), the grader `confidence`, the problem and sequence
identity, the response length in bytes, and a 200-character preview of the model
response. It deliberately omits the grader's own `reason` and `extracted`
answer text: grader output can embed private benchmark answers, so that detail
stays out of diagnostic logs and remains in the per-record artifacts — the
`accuracy_export.jsonl` rows (`explanation` and `actual`, on both grading
engines) and `accuracy_records[].result` (`reasoning` and `extracted`) in the
report JSON.

### Grading engines

`--accuracy-grader-engine` (Config v2 `graderEngine`) accepts `python` or
`native`; there is no `auto` value and no automatic fallback between engines.
When omitted, the engine is chosen per grader:

- `native` for `exact_match` (the native grader matches Python AIPerf's) and
  `code_execution` (always graded by the native isolated executor).
- `python` for `math`, `multiple_choice`, `mmlu_pro`, `lighteval_expr`,
  `lighteval_latex`, `lighteval_gpqa` and `lighteval_gsm8k`.

The `python` engine runs Python AIPerf's grader classes in a pool of Python
grading processes. It needs Python 3.11–3.13 with the `aiperf[accuracy]` extra
at its pinned versions (`sympy` 1.14.0, `latex2sympy2-extended` 1.0.6,
`lighteval` 0.13.0, `antlr4-python3-runtime` 4.13.2). The interpreter is
`AIPERF_ACCURACY_PYTHON` when set, otherwise the Python interpreter installed
next to the `aiperf` executable. A missing or mismatched environment fails
before any request is sent; the error names both remedies (install the extra,
or pass `--accuracy-grader-engine native`).

The `native` engine needs no Python environment. Its graders do not use SymPy
or Lighteval, so scores can differ from Python AIPerf's; every native-graded
output is labelled `graded by native engine; not comparable with Python AIPerf`.

## Endpoint Type: `completions` vs `chat`

Both endpoint types are supported. The choice affects prompt format and alignment with reference frameworks:

| Endpoint | Prompt format | Best for |
|----------|--------------|----------|
| `completions` | Single flat text to `/v1/completions` | Traditional MMLU evaluation |
| `chat` | Multi-turn user/assistant messages to `/v1/chat/completions` | Aligning with lighteval |

When `--endpoint-type chat` is used, MMLU few-shot examples are structured as separate user/assistant message turns (matching lighteval's `PromptManager._prepare_chat_template()`). The `completions` endpoint sends the entire prompt as a single text block.

**Temperature:** Must be explicitly set to `0` via `--extra-inputs '{"temperature": 0}'` for deterministic (greedy) decoding. Most LLM servers default to `temperature=1.0` when not specified, which introduces random sampling and causes run-to-run variance. lighteval defaults to `temperature=0` internally.

**Stop sequence:** Use `--extra-inputs '{"stop": ["\n"]}'` to match lighteval's MMLU behavior (stop at first newline). Can be combined with temperature: `--extra-inputs '{"temperature": 0, "stop": ["\n"]}'`.

**Concurrency:** Higher concurrency is faster. `--concurrency 10` or above is recommended. Minor run-to-run variance (~0.2% macro) is expected due to GPU floating-point non-determinism; this is independent of concurrency level.

**num-requests:** Set to at least the total number of benchmark problems across the selected tasks (MMLU: 14,042 across 57 subjects; MMLU-Pro: 12,032 across 14 categories). Accuracy mode dispatches the loaded problems sequentially, and upstream datasets group rows by category rather than interleaving them, so a smaller `--num-requests` exhausts the first category's block before reaching the next. A smaller run is still valid: tasks that received no requests are reported with zero counts and `N/A` accuracy rather than being dropped, but their scores are not measured until the request count covers their pool.

## Examples

```bash
# Single subject, quick test
aiperf profile my-model --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark mmlu \
  --accuracy-n-shots 5 \
  --accuracy-tasks abstract_algebra \
  --num-requests 100 \
  --concurrency 10 \
  --extra-inputs '{"temperature": 0, "stop": ["\n"]}'

# Full MMLU (57 subjects, 14042 problems)
aiperf profile my-model --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark mmlu \
  --accuracy-n-shots 5 \
  --num-requests 15000 \
  --concurrency 50 \
  --extra-inputs '{"temperature": 0, "stop": ["\n"]}'

# Completions endpoint (traditional flat-text format)
aiperf profile my-model --url http://localhost:8000 \
  --endpoint-type completions \
  --accuracy-benchmark mmlu \
  --accuracy-n-shots 5 \
  --num-requests 15000 \
  --concurrency 50 \
  --extra-inputs '{"temperature": 0, "stop": ["\n"]}'

# AIME with explicit math grader and few-shot priming
aiperf profile my-model --url http://localhost:8000 \
  --endpoint-type chat \
  --accuracy-benchmark aime \
  --accuracy-grader math \
  --accuracy-n-shots 4 \
  --num-requests 30 \
  --concurrency 10 \
  --extra-inputs '{"temperature": 0}'
```

## Graders

| Grader | Selection rule | Coverage |
|---|---|---|
| `multiple_choice` | A/B/C/D match against gold letter (lighteval `ExactMatches`). Under `--accuracy-enable-cot` the model emits a reasoning trace ending in `The answer is (X)`. | MMLU |
| `mmlu_pro` | Extract the final `A`-`J` letter via the upstream 3-tier cascade: `answer is (X)` → `Answer: X` → last lone in-range letter. Fallback-tier or no-match responses are flagged `unparsed`. No optional dependencies. | MMLU-Pro |
| `math` | Extract the last `\boxed{...}`, fall back to an answer phrase / last number, normalize, then compare. The `python` engine (default) uses SymPy-backed `math_equal`; the `native` engine compares exact fractions or normalized strings. | AIME |
| `exact_match` | Strict nonempty `pred.strip() == gold.strip()` with Python whitespace semantics; case-sensitive, no Unicode normalization. An empty response is flagged `unparsed` only when the stripped gold is nonempty. | HellaSwag, BigBench-Hard |
| `code_execution` | Execute generated code against bundled public/private test cases in a native isolated executor, on either engine. Missing execution prerequisites fail before dispatch. | LiveCodeBench (`lcb_codegeneration`) |
| `lighteval_expr` | Expression extraction and equivalence (lighteval `expr_gold_metric`). The `python` engine (default) runs Lighteval; the native `expression` grader does not call Lighteval or SymPy. | AIME24, AIME25 |
| `lighteval_latex` | Same as `lighteval_expr` with `\boxed{...}` LaTeX extraction (lighteval `latex_gold_metric`). The native `latex` grader does not call Lighteval. | MATH-500 |
| `lighteval_gpqa` | Priority-ordered `A`-`D` extraction (lighteval `gpqa_metric`). Under the native `gpqa` grader, invalid gold is an incorrect, unparsed per-record result, not a run-level failure. | GPQA-Diamond |
| `lighteval_gsm8k` | Extract the number after `####` from gold and the last number from the prediction (preferring a `####` marker when present); numeric comparison so `24` and `24.0` match (lighteval `quasi_exact_match_gsm8k`). The native `gsm8k` grader is pure regex. | GSM8K |

With `--accuracy-grader-engine native`, the `math` grader extracts the last
boxed answer, then an answer-phrase tail, then a last-number fallback. It
normalizes LaTeX wrappers, units, and simple fractions before comparing exact
fractions or normalized strings, with no symbolic comparison; spelled-out
numbers are not converted. Native `math`, `expression` and `latex` scores can
therefore differ from Python AIPerf's SymPy/Lighteval scores. Use the default
`python` engine for scores comparable with Python AIPerf.

When extraction fell back past the `\boxed{}` step (i.e. the model didn't follow the boxed-answer instruction), the response is flagged `unparsed=True` in the per-record output. A correct unparsed response is still scored correct, mirroring `multiple_choice`'s convention.

## Output

The native runtime collects each response, grades it on the selected grading
engine, and aggregates the grades per task. Accuracy results are displayed as the final
console section (and in `<artifact_dir>/profile_export_console.txt`) and
exported to CSV. The console table and CSV both carry a per-task `Unparsed`
count (responses where the grader needed a regex fallback because the model
output did not match the expected format):

```text
                        Accuracy Benchmark Results
┏━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃ Task                    ┃ Correct ┃ Total ┃ Unparsed ┃ Accuracy ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│ abstract_algebra        │      35 │   100 │        2 │   35.00% │
│ ...                     │     ... │   ... │      ... │      ... │
│ OVERALL                 │    8368 │ 14042 │       61 │   59.59% │
└─────────────────────────┴─────────┴───────┴──────────┴──────────┘
```

Every task in the loaded dataset always gets a row, even one that received zero
dispatched requests because `--num-requests` was too small (dataset rows are
grouped by category upstream, so a small `--num-requests` can exhaust one task's
pool before reaching the next). That row shows `0` for `Correct`/`Total`/`Unparsed`
and `N/A` for `Accuracy`.

**Summary CSV:** `<artifact_dir>/accuracy_results.csv` — header
`task,correct,total,unparsed,accuracy`, then an `OVERALL` row followed by one
row per task. When the grading engine is known, the file starts with a
`# grader_engine: <python|native>` comment line, plus a
`# graded by native engine; not comparable with Python AIPerf` line for native grading. A
task with no graded responses has zero counts and a blank `accuracy` cell (`N/A`
in the console); no zero rate is fabricated. No CSV is written when there is no
row data.

### Per-request accuracy JSONL — contains gold answers

**This artifact CONTAINS GOLD ANSWERS.** `expected` is the grader-normalized gold;
`explanation` can disclose gold too. Treat these files as answer-bearing benchmark
data, not a redacted report or a secrecy boundary.

The report JSON carries the same content: `accuracy_records[].result`
holds the grader's `extracted` text and, when non-empty, its `reasoning`, for
every graded problem, on both grader engines and whether or not
`--accuracy-verbose` was passed. It is gold-bearing for the same reason.

Accuracy runs write `<artifact_dir>/accuracy_export.jsonl`. An explicit
`--profile-export-prefix foo` (or Config-v2 `artifacts.prefix`) selects
`foo_accuracy.jsonl`; explicit `profile_export` selects
`profile_export_accuracy.jsonl`. Summary CSV stays `accuracy_results.csv`.
JSONL is independent of ordinary summary/records/raw export level and is produced
with sketch metrics too. It contains profiling requests only, not warmup rows.

Each row has 13–18 keys: request/session/conversation/worker/phase identity,
`timestamp_ns`, task/grader, the mandatory `grader_engine` (`native` or
`python`) and the python-engine-only `grader_elapsed_ms`, `passed`, `unparsed`,
`confidence`, `expected`,
`actual`, `explanation`, `model_output` and optional `model_thinking`.
Absent optional values are omitted, not null-filled. `timestamp_ns` is the
request end in Unix-epoch nanoseconds, matching `outputs.json`.

`model_output` uses nonempty visible content, then falls back to reasoning;
`model_thinking` separately preserves reasoning.

Join rows to outputs/raw records by `x_request_id`, never by line number; row
order can vary across sharded runs. `session_num` counts warmup requests too:
after `W` warmup requests, profiling request `k` has `session_num` `W+k`, while
ordinary records and raw rows use the phase-local `k`.

Each run atomically replaces the configured JSONL file rather than appending to
it. When `aiperf profile` reuses an artifact directory that holds a completed
run, the prior run's artifacts (including its accuracy JSONL) are archived under
`.aiperf-history/run-NNNN`; archived files still contain gold answers.

## Architecture

```mermaid
flowchart LR
    NR[Native runtime<br/>scheduling, inference, captures] --> NG[Native evaluator<br/>datasets, prompts]
    NG -->|python engine| PW[Python grading pool<br/>Python AIPerf graders]
    NG -->|native engine| RG[Native graders]
    PW --> ACC[Accuracy accumulator]
    RG --> ACC
    NG -->|per-record results| JSONL[Accuracy JSONL exporter<br/>gold answers included]
    ACC --> ANA[Accuracy results analyzer]
    ANA --> CE[Console exporter]
    ANA --> CSV[CSV exporter<br/>accuracy_results.csv]
```

Dataset loading and prompt construction are always native. Python runs only as
the grading pool for the `python` engine.
