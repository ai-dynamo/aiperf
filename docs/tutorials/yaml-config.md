---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: YAML Configuration Files
---

# YAML Configuration Files

## Overview

AIPerf can be driven entirely from a single YAML file instead of a long string of CLI flags. The YAML format is more readable, easier to version-control, and unlocks features that have no CLI equivalent — sweeps, multi-run aggregation, [adaptive scale runs](adaptive-scale.md), environment variable substitution, and computed values.

This tutorial walks through what a config file looks like, how to grow it from a tiny example to a full sweep, and how it compares to running everything through `aiperf profile` flags.

You don't need to choose between the two: CLI flags still work, and they layer on top of a YAML file when you pass both.

## Why use a YAML config?

A typical concurrency sweep on the command line looks like this:

```bash
aiperf profile \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --url http://localhost:8000/v1/chat/completions \
  --endpoint-type chat --streaming \
  --synthetic-input-tokens-mean 512 --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 128 --output-tokens-stddev 0 \
  --concurrency 8,16,32,64 \
  --request-count 500 \
  --warmup-request-count 50 \
  --artifact-dir ./artifacts/my-test
```

The same run as a YAML file:

```yaml
# benchmark.yaml
schemaVersion: "2.0"

benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    url: http://localhost:8000/v1/chat/completions
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 500
    prompts: {isl: 512, osl: 128}
  phases:
    - {name: warmup, type: concurrency, concurrency: 8, requests: 50}
    - {name: profiling, type: concurrency, requests: 500}
  artifacts:
    dir: ./artifacts/my-test

sweep:
  type: grid
  parameters:
    concurrency: [8, 16, 32, 64]
```

Run it with:

```bash
aiperf profile --config benchmark.yaml
```

Note the two `500`s map to different things. The CLI's `--request-count 500` is the *stop condition* — keep firing until 500 requests complete — and corresponds to `phases.profiling.requests: 500`. The `dataset.entries: 500` is the *dataset size* — how many unique synthetic prompts to generate up front — and can be overridden with `--num-dataset-entries`; it's recycled across requests if the phase runs longer than the dataset. See [dataset size and reuse](custom-dataset.md#dataset-size-and-reuse) for CLI count precedence. They happen to share a value here but tune independently.

A YAML phase normally needs an explicit stop condition: `requests`, `duration`, or `sessions`. To run every conversation in a fixed dataset exactly once (for example a SPEED-Bench category), set `sessions: all`; AIPerf resolves it at run time to the number of root conversations the dataset loaded (DAG fork/spawn children run inside their root's session). A full pass needs sampling without replacement, so it is rejected when the dataset sets `sampling: random`, and it is not supported on `user_centric` phases.

[Finite agentic replay](weka-trace.md#yaml-configuration) is an exception: a
profiling concurrency phase with `agenticReplayLifecycle: finite` must omit
`requests`, `duration`, and `sessions`, including `sessions: all`. It admits
each eligible root once and finishes after all its descendants drain, while
preserving trace timestamp floors and transport dependencies. Use the linked
example for Weka traces; `sessions: all` alone does not select that timing mode.

What you gain over the flag form:

- **It's all in one place** and you can comment it. No more lost shell history.
- **Sweeps are first-class.** Grid, lockstep zip, named scenarios, and quasi-random search all work out of the box.
- **You can substitute values** from environment variables (`${VAR:default}`) and compute values with simple expressions (`{{ var * 2 }}`).
- **Editors validate as you type** if you wire up the bundled JSON Schema.
- **Errors are kinder.** Misspelled keys produce a "did you mean...?" hint instead of being silently ignored.

## Your first config — five lines that actually work

The smallest legal config is short:

```yaml
# minimal.yaml
schemaVersion: "2.0"

benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    url: http://localhost:8000
  dataset:
    type: synthetic
    entries: 100
    prompts: {isl: 512, osl: 128}
  phases:
    type: concurrency
    concurrency: 8
    requests: 100
```

Then:

```bash
aiperf profile --config minimal.yaml
```

That's a complete benchmark — model, endpoint, dataset, and one profiling phase. The endpoint path (`/v1/chat/completions`) is auto-detected from `endpoint.type` (defaulting to `chat`).

You can scaffold this exact file from the bundle without typing it:

```bash
aiperf config init --template minimal --output minimal.yaml
```

`aiperf config init --list` prints every bundled template, grouped by category.

## Anatomy of a config

A YAML config has two layers:

```yaml
# --- envelope (cross-run knobs) ---
schemaVersion: "2.0"
random_seed: 42
variables: {...}
sweep: {...}
multi_run: {...}

# --- benchmark body (the workload itself) ---
benchmark:
  model: ...
  endpoint: {...}
  dataset: {...}
  phases: [...]
```

The **envelope** holds settings that apply across runs — sweep definitions, multi-run aggregation, the random seed, and reusable variables.

The **`benchmark:` body** holds everything that defines a single benchmark workload. When a sweep is active, this body is what gets varied across runs.

### Shorthand vs named forms

Short configs use singular keys. Bigger configs use plural lists with names:

```yaml
# Shorthand — fastest to read for simple cases
benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  dataset: {type: synthetic, prompts: {isl: 512, osl: 128}}
  phases: {type: concurrency, concurrency: 8, requests: 100}
```

```yaml
# Named — clearer for phases or models; datasets are currently limited to one entry
benchmark:
  models: [meta-llama/Llama-3.1-8B-Instruct]
  datasets:
    - {name: main, type: synthetic, prompts: {isl: 512, osl: 128}}
  phases:
    - {name: warmup, type: concurrency, concurrency: 4, requests: 50}
    - {name: profiling, type: poisson, rate: 30.0, duration: 120}
```

#### What the loader normalizes

You can mix shorthand and named forms in the same config. The loader normalizes them before execution:

| Input form | Normalized form |
| --- | --- |
| `model:` | One-element `models:` list. |
| `dataset:` | One-entry `datasets:` list named `default`. |
| Flat `phases:` mapping | One profiling phase named `profiling`. |

The normalized `datasets:` form is future-facing but currently accepts exactly one dataset. Multiple datasets are a roadmap item.

#### Phase names and kinds

A phase `name` is the unique workflow identifier. A phase `kind` is the semantic role AIPerf uses for behavior and reporting: `warmup` or `profiling`.

For canonical names, `kind` is optional. A phase named `warmup` defaults to `kind: warmup`, and a phase named `profiling` defaults to `kind: profiling`. For custom names, set `kind` explicitly so AIPerf knows the semantic role.

Named phases are useful for long soaks with multiple profiling windows. See [Multi-Phase Workflows](multi-phase-workflows.md) for a full example, multiple warmup phases, artifacts, sweeps, and seamless transitions.

```yaml
benchmark:
  phases:
    - name: warmup
      type: concurrency
      duration: 5m
    - name: baseline_traffic
      kind: profiling
      type: concurrency
      duration: 30m
      cancellation: {rate: 5, delay: 0}
    - name: cancellation_stress
      kind: profiling
      type: concurrency
      duration: 5m
      cancellation: {rate: 50, delay: 0}
    - name: recovery_traffic
      kind: profiling
      type: concurrency
      duration: 30m
      cancellation: {rate: 0, delay: 0}
```

Phase names must be strict identifiers (`^[A-Za-z_][A-Za-z0-9_-]*$`) and are unique case-insensitively because they are used in sweep paths and artifact directories.

### Inline datasets

Instead of pointing at a `prompts.jsonl` file with `dataset.path:`, you can embed records directly in the YAML:

```yaml
benchmark:
  dataset:
    type: file
    format: single_turn
    records:
      - {text: "What is machine learning?"}
      - {text: "Explain GANs.", output_length: 200}
```

Useful for shareable repros, k8s ConfigMaps, and small regression fixtures. See [Inline Datasets](inline-datasets.md) for full coverage including multi-turn, random_pool (with multi-pool dict-of-lists), and mooncake_trace examples.

### Both naming styles work

AIPerf accepts either `snake_case` or `camelCase` for any field. These two are equivalent:

```yaml
multi_run: {num_runs: 3, cooldown_seconds: 15.0}
```

```yaml
multiRun: {numRuns: 3, cooldownSeconds: 15.0}
```

Pick one and stick with it within a file.

## Editor autocomplete and validation

A bundled JSON Schema gives you autocomplete, type-checking, and inline docs in any editor that speaks YAML language server (VS Code, JetBrains, Vim/Neovim with `coc-yaml`, Helix, etc.). The schema lives at `src/aiperf/config/schema/aiperf-config.schema.json` in the AIPerf repo. Copy or symlink it next to your config and point your editor at it with a relative path:

```yaml
# yaml-language-server: $schema=./aiperf-config.schema.json
```

Now the editor will:

- Suggest valid keys as you type.
- Underline misspelled fields in red.
- Show field descriptions on hover.
- Catch type errors (e.g. setting `concurrency: "eight"` instead of `8`).

If your editor already has a workspace mapping for `**/aiperf-config.yaml` or `**/benchmark.yaml`, you can skip the header. See `src/aiperf/config/schema/README.md` for VS Code workspace and IntelliJ configuration examples.

## Helpful errors when you typo

Top-level envelope keys reject unknown names with a "did you mean" hint. Writing `sweeps:` instead of `sweep:` produces:

```text
Unknown top-level envelope key(s): 'sweeps' (did you mean 'sweep'?). Known keys: ['benchmark', 'multiRun', 'multi_run', 'noSweepTable', 'no_sweep_table', 'plot', 'randomSeed', 'random_seed', 'schemaVersion', 'schema_version', 'sweep', 'variables']
```

Inside the `benchmark:` body and inside sweep parameter paths, every section is set to reject unknown fields outright. A typo'd sweep parameter like `phases.profiling.concurency` (one `r`) is caught at validate time — `aiperf config validate` runs the same sweep-expansion pipeline `profile` does and surfaces the error before any compute is spent:

```text
ValidationError: 1 validation error for BenchmarkConfig
phases.0.concurrency.profiling
  Extra inputs are not permitted [type=extra_forbidden, input_value={'concurency': 8}, ...]
```

Use `aiperf config validate <file>` for routine linting. Use `aiperf config expand <file>` when you want to preview the actual variations a sweep will produce (see below). Both catch sweep-path typos; `expand` additionally renders the variation list.

## Substituting environment variables

Use `${VAR}` for required values and `${VAR:default}` for optional ones:

```yaml
benchmark:
  model: ${MODEL_NAME:meta-llama/Llama-3.1-8B-Instruct}
  endpoint:
    url: ${INFERENCE_URL:http://localhost:8000/v1/chat/completions}
    api_key: ${OPENAI_API_KEY}             # required, errors if unset
    timeout: ${TIMEOUT:600.0}
```

Run it across deployments without editing the file:

```bash
MODEL_NAME=meta-llama/Llama-3.1-70B-Instruct \
INFERENCE_URL=http://prod.example.com:8000/v1/chat/completions \
OPENAI_API_KEY=sk-... \
aiperf profile --config benchmark.yaml
```

Strings are auto-coerced to the right type — `TIMEOUT=600.0` becomes a float, `STREAMING=true` becomes a bool.

If a required `${VAR}` is unset, you get a clean error naming the variable, not a silent fallback.

## Reusable values and computed expressions

Define values once at the top, reference them anywhere with `{{ }}` Jinja expressions:

```yaml
variables:
  base_concurrency: 16
  isl_target: 512
  test_duration: 120

benchmark:
  dataset:
    type: synthetic
    entries: "{{ base_concurrency * 10 }}"      # 160
    prompts:
      isl:
        mean: "{{ isl_target }}"
        stddev: "{{ isl_target // 10 }}"        # 51 (integer division)
  phases:
    - name: warmup
      type: concurrency
      concurrency: "{{ base_concurrency // 2 }}"  # 8
      requests: "{{ base_concurrency * 5 }}"      # 80
      exclude_from_results: true
    - name: profiling
      type: gamma
      rate: 30
      duration: "{{ test_duration }}"
      concurrency: "{{ base_concurrency * 4 }}"   # 64
      rate_ramp: "{{ test_duration // 4 }}"       # 30
```

A few things worth knowing:

- Variables can reference other variables, in any order. AIPerf resolves the dependency graph for you.
- Typos like `{{ base_concurrancy }}` raise an error immediately — they don't silently render as an empty string.
- Numeric strings like `"42"` and `"3.14"` are coerced to `int`/`float` automatically, so you don't have to remember which fields expect numbers.
- Env vars run *before* Jinja, so you can do `entries: "{{ base * '${MULT:10}' | int }}"`.

## Multiple phases in one file

A typical benchmark is a quick warmup followed by the real measurement. CLI warmup flags are limited to scalar values per phase shape (`--warmup-request-count`, `--warmup-duration`, `--warmup-concurrency`, `--warmup-request-rate`, `--warmup-arrival-pattern`, and a handful of ramp/grace-period siblings). YAML lets you describe warmup as a full phase with all the same fields available to profiling:

```yaml
benchmark:
  phases:
    - name: warmup
      type: concurrency
      concurrency: 8
      requests: 50
      exclude_from_results: true   # don't pollute the report

    - name: profiling
      type: poisson
      rate: 30.0
      duration: 120
      concurrency: 64
      grace_period: 60             # finish in-flight requests after duration
```

Each phase is a complete arrival pattern in its own right, with its own
concurrency, duration, and arrival shape (`concurrency`, `constant`, `poisson`,
`gamma`, `fixed_schedule`, `user_centric`, ...). Phase `kind` owns result
semantics: warmup data remains available under that phase, while profiling
phases contribute to profiling aggregates.

## Request concurrency in phases

A phase can set `request_concurrency`, the total in-flight cap across roots and sub-agent forks until each response returns. It is independent of `concurrency`, which caps sessions. When `prefill_concurrency` is also set (it requires `endpoint.streaming: true`), it must be ≤ `request_concurrency`.

```yaml
benchmark:
  phases:
    - name: profiling
      type: concurrency
      concurrency: 64
      request_concurrency: 16   # at most 16 requests on the wire at once
      prefill_concurrency: 8    # must be <= request_concurrency
      requests: 500
```

See [Request Concurrency](../benchmark-modes/timing-modes-reference.md#request-concurrency) for how it differs from `--concurrency`. It has no ramp or adaptive control: the cap is fixed for the phase.

## Adaptive scale in YAML

Adaptive scale is a YAML-only phase feature for single-run boundary discovery. Instead of launching a sweep or separate search trials, AIPerf runs a profiling phase, evaluates SLA windows, ramps up while every SLA filter passes, and then sustains near the discovered boundary.

Configure adaptive scale in the target phase's `adaptive_scale` block and put SLA filters on the phase-level `sla` block. Supported control variables include `concurrency`, `prefill_concurrency`, `request_rate`, and `users`.

See [Adaptive Scale](adaptive-scale.md) for full examples, required fields, SLA metric support, artifact paths, and controller semantics.

## Sweeps in YAML

Sweeps are the killer feature of YAML configs. The CLI only ever supported list-style flags like `--concurrency 8,16,32`. YAML lets you sweep any field, combine multiple parameters, or pull from a quasi-random distribution.

Here's a 3 × 3 = 9-run grid sweep over input length and request rate:

```yaml
schemaVersion: "2.0"

sweep:
  type: grid
  parameters:
    datasets.default.prompts.isl: [128, 512, 2048]
    rate: [10.0, 30.0, 50.0]

benchmark:
  model: meta-llama/Llama-3.1-8B-Instruct
  endpoint:
    url: http://localhost:8000/v1/chat/completions
  dataset:
    type: synthetic
    entries: 500
    prompts: {isl: 512, osl: 128}      # isl is overridden by the sweep
  phases:
    - name: profiling
      type: poisson
      rate: 20.0                        # overridden by the sweep
      duration: 120
```

The `parameters:` keys are dot-paths into the `benchmark:` body. For phase lists, the second segment resolves in this order: numeric index, exact unique phase `name`, then legacy `phases.profiling.*` shorthand for the unique profiling-kind phase when no phase is named `profiling`:

- `phases.cancellation_stress.cancellation.rate` → the phase named `cancellation_stress`, field `cancellation.rate`
- `phases.1.concurrency` → the second phase, field `concurrency`
- `phases.profiling.rate` → the phase named `profiling`, or the unique profiling-kind phase when unambiguous
- `datasets.default.prompts.isl` → the dataset named `default` (the singular `dataset:` shorthand auto-names it `default`)

Dataset sweep paths work with both `dataset:` and `datasets:`. If the singular
dataset has an explicit `name`, use that name in the path, for example
`datasets.eval.prompts.isl` for `dataset: {name: eval, ...}`.
Sobol and Latin hypercube sweeps can combine singular `dataset.*` paths with
named `datasets.<name>.*` paths in either dimension order. With a `datasets:`
base containing exactly one entry, `dataset.*` paths target that entry,
regardless of its name. With multiple datasets, use `datasets.<name>.*` paths;
singular paths raise an error instead of choosing a dataset implicitly.
Do not sweep both spellings of the same field, such as `dataset.prompts.osl`
and `datasets.eval.prompts.osl` for a sole dataset named `eval`; expansion
rejects these duplicate targets. Mapping-valued overrides are copied for each
variation, so later child-path overrides cannot change earlier variations or
the authored parameter values.
Duplicate-target checks follow dataset renames within each variation, including
names supplied by whole-dataset overrides. A name change cannot make two paths
silently overwrite the same field; mixed paths to distinct fields remain valid.
Scenario overrides using `datasets:` also merge into a singular `dataset:`
base by dataset name, preserving settings that the scenario does not override.

Named phase paths also work with single mapping-shaped `phases:` and top-level
`warmup:`/`profiling:` blocks. For example, `phases.warmup.concurrency` targets
the top-level `warmup:` block. Flat `phases:` mappings support direct nested
paths such as `phases.concurrency_ramp.duration`.

Jinja templates can reference the authored shorthand fields, such as
`{{ dataset.entries }}` for a singular dataset. For synthetic datasets with
top-level `isl` or `osl`, a sweep targeting the corresponding `prompts` field
updates the shorthand when it supplies the value. Explicit `prompts` fields
take precedence, and omitted distribution fields inherit from the shorthand.
A `.mean` sweep replaces a numeric shorthand with a distribution at the same
field. Jinja can read the varied mean as `{{ dataset.isl.mean | default(dataset.isl) }}`,
regardless of the ordering of sibling distribution fields in the sweep.

Use one path per field. For example, when a synthetic dataset defines a
top-level `isl`, sweeping both `dataset.isl` and `datasets.default.prompts.isl`
would overwrite one dimension. AIPerf rejects these aliases, as well as
`phases.0.concurrency` and `concurrency` for a single flat profiling phase.

The 12 most-swept phase fields also have bare-name sugar: `concurrency`, `prefill_concurrency`, `rate`, `requests`, `duration`, `sessions`, `users`, `smoothness`, `grace_period`, `concurrency_ramp`, `prefill_ramp`, `rate_ramp`. Each expands to `phases.profiling.<name>` and must still resolve unambiguously. The two forms are equivalent — see [Bare-Name Aliases](sweeps.md#bare-name-aliases-for-common-phase-fields).

Other sweep modes available in YAML:

- **`zip`** — pair parameters lockstep instead of cross-product (useful for paired ISL/OSL).
- **`scenarios`** — hand-curated named workload profiles, each a deep-merge over the base body.
- **`sobol`** / **`latin_hypercube`** — quasi-random space-filling samples.
- **`adaptive_search`** — Bayesian optimization over multiple objectives.

For a guided picker, see [Parameter Sweeps — Choosing a sweep mode](sweeps.md#choosing-a-sweep-mode).

You can preview what a sweep will run *before* spending any compute:

```bash
aiperf config expand sweep.yaml             # lists the variations
aiperf config expand sweep.yaml --full      # dumps each variation's full body
aiperf config expand sweep.yaml --index 2 --full   # inspect one variation
```

## Repeating a benchmark for confidence intervals

Running the same benchmark several times and taking the mean ± confidence interval is a separate envelope-level setting:

```yaml
multi_run:
  num_runs: 3
  cooldown_seconds: 15.0
  confidence_level: 0.95
  set_consistent_seed: true
  disable_warmup_after_first: true   # warmup once, reuse the warm cache
```

`multi_run` and `sweep` compose: a 9-variation grid × 3 runs = 27 benchmarks, with confidence intervals computed *per variation*. See [Multi-Run Confidence Reporting](multi-run-confidence.md) for what the report looks like.

## CLI helpers for working with configs

Three commands cover the common authoring tasks:

```bash
# Scaffold from a template (27+ bundled, covering most workloads)
aiperf config init --list                          # browse
aiperf config init --search sweep                  # search by keyword
aiperf config init --template goodput_slo \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --url http://localhost:8000/v1/chat/completions \
  --output benchmark.yaml

# Lint a config without running it
aiperf config validate benchmark.yaml

# Preview sweep variations
aiperf config expand sweep.yaml --full
```

`validate` runs the same load pipeline `profile` does, so anything wrong shows up here — typos, missing required fields, sweep paths that don't resolve, env vars that aren't set.

## Mixing YAML with CLI flags

YAML configs and CLI flags are not either/or. Flags overlay whatever's in the file:

```bash
aiperf profile --config benchmark.yaml \
  --concurrency 32 \
  --artifact-dir ./run-2026-05-09
```

This loads `benchmark.yaml` as the base, then overrides the unique profiling phase's `concurrency` with `32` and the artifact directory with the new path. CLI loadgen flags target `kind: profiling` and work only when that target is unambiguous. If a config has multiple profiling phases, set per-phase values in YAML. Useful when most of your config is stable but you want to tweak one knob from a script or CI job.

The precedence order, lowest to highest:

1. Defaults baked into AIPerf
2. Values in the YAML file
3. Explicit CLI flags

For Jinja-backed sweeps, this precedence is applied before every variation is
materialized. An explicit CLI flag that targets a templated field replaces the
template for every variation, while unrelated templates remain live and render
against each variation's `sweep.parameters` values. This keeps `aiperf profile
--config`, `aiperf kube profile --config`, and `aiperf config expand` on the
same raw-envelope semantics.

The overlay covers endpoint/model selection, the sole dataset and its content
modifiers, the unique profiling phase (including rate shape, ramps, and request
cancellation), artifacts, SLOs, telemetry/export integrations, multi-run and
sweep controls, runtime/logging, tokenizer, accuracy, and scenario locks.
Explicit false, zero, and empty values still count as overrides; CLI defaults
that were not passed do not replace YAML values. The one exception is the
bare-boolean control hooks `--reset-kv-cache` and `--server-profiler`: passing
them with no sub-flags means "enable this hook", so a YAML-supplied `path`,
`startPath`, `stopPath`, or `timeoutSeconds` is preserved rather than reset to
defaults. Pass the matching sub-flag (for example `--reset-kv-cache-path`) to
change one of those values from the CLI.

`--request-rate` and `--arrival-pattern` do not convert a YAML `user_centric`
profiling phase into an open-loop one. A `user_centric` phase already carries a
`rate`, so `--request-rate` sets it in place and the phase keeps its `users`
count. `--arrival-pattern` is logged as ignored for that phase because
user-centric load has no arrival distribution, and `--arrival-smoothness` is
rejected outright. Change the phase `type` in YAML to `poisson`, `gamma`, or
`constant` if you want open-loop arrivals.

Warmup flags do not rewrite an existing phase list because inserting or
choosing a warmup phase is ambiguous in an advanced multi-phase workflow. Set
warmup phases in YAML. Likewise, if more than one phase has `kind: profiling`,
put phase-local values in YAML so the target is explicit. Command-operation
flags such as `--config` itself and Kubernetes deployment/manage options are
consumed by their commands rather than merged into `benchmark:`.

## Where to go next

- **[Bundled templates](https://github.com/ai-dynamo/aiperf/tree/main/src/aiperf/config/templates)** — 27+ ready-to-run examples grouped by category (`Getting Started`, `Load Testing`, `Datasets`, `Sweep & Multi-Run`, `Advanced`, `Multimodal`, `Specialized Endpoints`).
- **[Parameter Sweeps — Choosing a sweep mode](sweeps.md#choosing-a-sweep-mode)** — picker for grid vs. zip vs. scenarios vs. Sobol vs. adaptive search.
- **[Parameter Sweeps](sweeps.md)** — deeper dive on sweep mechanics, output structure, and Pareto analysis.
- **[Multi-Run Confidence Reporting](multi-run-confidence.md)** — how `multi_run` propagates through reports.
- **[CLI Options](../cli-options.md)** — every CLI flag, in case you want to overlay one onto a YAML config.
