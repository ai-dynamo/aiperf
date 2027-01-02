<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0 -->

# Auto-Plot: Generate Plots Automatically After `aiperf profile`

`aiperf profile` can invoke `aiperf plot` against the artifact directory the moment a benchmark finishes, so you do not have to remember to run a second command. This tutorial covers how to turn it on, when it is on by default, how to make plotting failures fatal, and how to disable it.

For the full plot catalogue, theming, dashboard mode, and `~/.aiperf/plot_config.yaml` customization, see [Visualization and Plotting with AIPerf](../../tutorials/plot.md). Auto-plot is a thin post-run hook around the same engine — this page only covers the integration.

## What auto-plot does

When `--auto-plot` resolves to true, `aiperf profile` runs a post-run hook. After the benchmark exits with code 0, the hook calls `aiperf plot` with `paths=[<artifact_dir>]` (PNG mode, default theme, default `~/.aiperf/plot_config.yaml`). Output lands under `<artifact_dir>/plots/`. The hook runs in the native profile process and invokes the Python plotting module in a subprocess.

Auto-plot fires once per invocation:

- **Single run:** after the run finishes.
- **Multi-run / sweep / search recipe:** once at the end, against the top-level `<artifact_dir>` (which contains the per-variation subdirectories). The plot command auto-detects multi-run mode from the directory layout — no extra wiring needed.

It fires when the run exits 0, and also when the run exits nonzero but exported run artifacts exist (see [Partial-success sweeps](#partial-success-sweeps)).

## Quick start

```bash
aiperf profile \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --url http://vllm.internal:8000 \
    --concurrency 16 \
    --request-count 200 \
    --auto-plot
```

After the run, the artifact tree looks like:

```text
artifacts/
└── Llama-3.1-8B-Instruct-concurrency16/
    ├── profile_export.jsonl
    ├── profile_export_aiperf.json
    ├── profile_export_aiperf.csv
    └── plots/
        ├── ttft_over_time.png
        ├── ttft_timeline.png
        ├── timeslices_ttft.png
        ├── timeslices_itl.png
        ├── gpu_utilization_and_throughput_over_time.png
        └── aiperf_plot.log
```

The exact set of PNGs depends on the data captured (single-run vs. multi-run, GPU telemetry, timeslice data); see [the plot catalogue](../../tutorials/plot.md#visualization-modes) for the full list.

## When auto-plot is on

Auto-plot resolves in this order:

| Input | Result |
|---|---|
| `--auto-plot` / `--no-auto-plot` | that value wins |
| A curve search recipe: `concurrency-ramp`, `prefill-ttft-curve` or `decode-itl-curve` | **on** |
| An authored `benchmark.artifacts.autoPlot` in the YAML | that value |
| A `plot:` envelope in the YAML, with no authored `autoPlot` | **on** |
| Anything else, including the other search recipes and a plain `aiperf profile` | **off** |

`--no-auto-plot` disables auto-plot even for a curve recipe. The native
configuration materializer resolves that choice before executing the run.

## Partial-success sweeps

Auto-plot also runs when a sweep, multi-run or adaptive search ends with a nonzero
exit because some cells failed, as long as run artifacts exist. The plots and the
plot-config receipt are produced from the cells that completed, and `aiperf profile`
keeps its original nonzero exit: a plot failure, even under `--plot-required`, never
replaces the failure the run already had. A cancelled invocation (ended by a signal)
starts no plot, and a failed run with no exported artifacts has nothing to plot.
When the plot module itself fails, the diagnostic names the log it wrote,
`<artifact_dir>/plots/aiperf_plot.log`.

## `--plot-required`: warn vs. strict

By default, an auto-plot failure is **non-fatal**: the run is considered successful and the artifacts are intact. The Python child's own error output may be followed by a native warning such as:

```text
WARNING auto-plot failed (exit 1) — run artifacts intact;
  re-run `aiperf plot artifacts/my-run` manually if needed
```

The native hook starts an isolated `python -I -m aiperf.plot` child with the profile's working directory, environment, stdout, and stderr; it does not parse the child's output. A 30-second bound applies to each of the two interpreter preflight probes, not to plotting itself. No Python exception crosses back into the native process.

Pass `--plot-required` to flip this: a plotting child's non-zero exit code (1 when the child dies by signal) makes `aiperf profile` fail, so your CI catches it.

```bash
aiperf profile ... --auto-plot --plot-required
```

Recommended:

- Local interactive runs: `--auto-plot` (warn-only is fine — you can re-run plotting by hand).
- CI / automation: `--auto-plot --plot-required` (so plot-tooling regressions fail loudly).

`--plot-required` only matters when auto-plot is on. Setting it without
`--auto-plot`, a curve recipe, or a `plot:` envelope is a no-op.

## What gets plotted

Auto-plot calls the same `aiperf plot` engine as the standalone command, with one fixed configuration:

- **Mode:** PNG.
- **Theme:** light (default).
- **Config:** `~/.aiperf/plot_config.yaml` (auto-created on first run). When the AIPerf YAML contains a `plot:` envelope, that envelope overrides `~/.aiperf/plot_config.yaml` for this run — see [Auto-plot with the `plot:` envelope](#auto-plot-with-the-plot-envelope) below.
- **Output dir:** `<artifact_dir>/plots/`.

If you want a custom theme, the dashboard, a different config file, or a different output location, **do not** rely on auto-plot — re-run `aiperf plot` by hand once the benchmark finishes:

```bash
aiperf plot artifacts/my-run --theme dark --output ./presentation-plots
aiperf plot artifacts/my-run --dashboard
```

See the [Customization Options](../../tutorials/plot.md#customization-options) and [Interactive Dashboard Mode](../../tutorials/plot.md#interactive-dashboard-mode) sections of the plot tutorial for the available knobs.

## Auto-plot with the `plot:` envelope

If the AIPerf YAML you pass to `aiperf profile -f config.yaml` contains a `plot:` section (inline dict or a bare-string path to a plot-config file), two things happen automatically:

1. **Auto-plot flips on.** The native configuration materializer enables it when
   a `plot:` envelope is present and the user did not explicitly disable
   auto-plot.
2. **The envelope overrides `~/.aiperf/plot_config.yaml`.** The native auto-plot path materializes the resolved envelope to `<artifact_dir>/.aiperf-plot-config.yaml`; the plot engine discovers that receipt while scanning the artifact directory for this run. Your user-level `~/.aiperf/plot_config.yaml` is ignored for this benchmark.

The materialized `.aiperf-plot-config.yaml` becomes a run artifact. Re-running `aiperf plot <artifact_dir>` later picks it up via the existing `--config` priority chain, so the run's plots reproduce without you having to keep the original AIPerf YAML or your user-level plot config around.

```yaml
benchmark:
  artifacts:
    dir: ./artifacts/my-run
plot: ./plots/baseline.yaml   # auto_plot flips on; this envelope wins over ~/.aiperf/plot_config.yaml
```

The external Config-v2 schema (`aiperf-config.schema.json`) documents the allowed inline and path forms.

## Disabling auto-plot

To suppress auto-plot, even for a recipe that defaults to on:

```bash
aiperf profile --search-recipe prefill-ttft-curve ... --no-auto-plot
```

`--no-auto-plot` is the negative form of `--auto-plot`; both set `benchmark.artifacts.auto_plot`. Passing either flag marks the value as explicit, so it wins over the recipe default and the `plot:` default.

## YAML config form

The same fields live on the v2 `artifacts` block when you drive the CLI with `aiperf profile -f config.yaml`:

```yaml
benchmark:
  artifacts:
    dir: ./artifacts/my-run
    auto_plot: true
    plot_required: false
```

`benchmark.artifacts.auto_plot` (or `autoPlot`) is a plain bool. An authored value wins over the `plot:` default; a curve recipe, like any CLI flag, overlays it. CLI flags overlay on top of YAML in the usual way: `aiperf profile -f config.yaml --no-auto-plot` wins.

## Troubleshooting

### Auto-plot fired but no PNGs appeared

Check `<artifact_dir>/plots/aiperf_plot.log` first. Common causes:

- **Custom export filenames:** if you set `--profile-export-prefix` or `--profile-export-file`, the plot command may not find the expected `profile_export.jsonl` / `profile_export_aiperf.json`. See the [plot tutorial's quick-start warning](../../tutorials/plot.md#quick-start). Re-run without the custom prefix, or rename the files to match defaults.
- **Multi-run profile discovery:** `aiperf plot` skips `profile_runs/<trial_n>/` only when an `aggregate/` sibling carries the canonical per-cell view; without that aggregate, it recurses into the per-trial directories. Auto-plot points at the top-level artifact dir, so multiple discovered trials produce multi-run comparison plots rather than separate single-run PNGs. Pass a concrete trial directory for single-run plots, or pass `profile_runs/` explicitly to opt into per-trial discovery when an aggregate exists.

### Auto-plot failed under `--plot-required`

The plotting subprocess reports its own diagnostics, and the native profile returns its non-zero exit; no Python exception is re-raised into the profile. The default isolated child does not enable tracebacks. Run `aiperf plot --verbose <artifact_dir>` manually if you need the Python traceback as well. The most common failure modes:

- **Missing plotting dependencies** (the run completed but `aiperf plot` itself fails to import a backend). Reinstall with the plotting extras and try again.
- **No data to plot** (e.g., zero successful requests). `aiperf plot` exits 1 rather than emitting empty PNGs; the run results are still in `<artifact_dir>` for inspection.

In warn mode, those child diagnostics may be followed by a native `WARNING` line while the command exits 0; the warning is not guaranteed to be the only output.

### `--plot-required` set but I never see strict-mode failures

If auto-plot resolves to **off**, `--plot-required` is dormant because there
is nothing to make fatal. Pass `--auto-plot` or provide a `plot:` envelope.

## Related

- [Visualization and Plotting with AIPerf](../../tutorials/plot.md) — the full `aiperf plot` reference.
- [Adaptive Search](../../tutorials/adaptive-search.md) — Bayesian-optimization outer loop; pairs nicely with `--auto-plot` for the curve-emitting recipes.
- `aiperf --help` — native flag reference, including `--auto-plot` and `--plot-required`.
