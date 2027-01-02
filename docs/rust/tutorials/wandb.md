---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: Weights & Biases Export
---

# Weights & Biases Export

## What You Will Learn

This tutorial walks through AIPerf's Weights & Biases (wandb) integration:

- **Post-run results table** — upload the final benchmark results as a
  wandb Table that mirrors the console metrics view, one row per metric
  with `avg`/`min`/`max`/`p99`/`p90`/`p50`/`std` columns, and each finite
  cell as a `metrics/<metric tag>/<stat>` scalar that wandb panels can plot.
- **Artifact upload** — attach the generated output files (`inputs.json`,
  `profile_export.jsonl`, CSV/JSON summaries) to the run so it is fully
  reproducible from the wandb UI.
- **Cross-run comparison** — use the run config (model, concurrency,
  request rate) to filter and group benchmark runs in a wandb workspace.

## Prerequisites

Use an AIPerf build with the `wandb` Cargo feature (the standard native CLI
includes it). Offline export needs no credentials. For an online run, set
`WANDB_API_KEY` in the environment before invoking AIPerf; the native client
does not read the Python SDK's `wandb login`/netrc or OIDC credentials. Never
put the key on the command line, in Config v2, or in an artifact file. The
optional `WANDB_BASE_URL` selects a self-hosted HTTPS API origin; it defaults
to `https://api.wandb.ai/`. Plain HTTP requires a numeric loopback IP
(e.g. `http://127.0.0.1:8080/`); `http://localhost` is rejected for the W&B
API and signed uploads because its DNS mapping is not guaranteed loopback.
Remote HTTPS calls use standard environment proxy settings; numeric loopback
W&B traffic bypasses ambient proxies.

## Run a Profile with wandb Export Enabled

```bash
aiperf profile \
    --url http://localhost:8000 \
    --model my-model \
    --endpoint-type chat \
    --endpoint /v1/chat/completions \
    --streaming \
    --synthetic-input-tokens-mean 128 \
    --output-tokens-mean 128 \
    --concurrency 4 \
    --request-count 64 \
    --wandb-project my-benchmarks \
    --wandb-online \
    --wandb-entity my-team \
    --wandb-run-name baseline-c4 \
    --wandb-tag experiment:baseline
```

### Flag breakdown

| Flag | Effect |
|------|--------|
| `--wandb-project my-benchmarks` | Enables local, SDK-readable offline `.wandb` export and selects the project. |
| `--wandb-online` | Explicitly uploads a cloud run and eligible local output files using `WANDB_API_KEY`; requires `--wandb-project`. Without it, no W&B cloud requests are made. |
| `--wandb-entity my-team` | Team or username owning the project. Defaults to the API key's entity when the server supplies one. |
| `--wandb-run-name baseline-c4` | Run name shown in the wandb UI. Defaults to `aiperf-<benchmark-id>`. |
| `--wandb-tag experiment:baseline` | Additional run tag. Repeat the flag for multiple tags. |
| `--wandb-sync-url URL` | POST an offline `.wandb` datastore to an AIPerf datastore receiver; it is not W&B Cloud and cannot be combined with `--wandb-online`. |

The W&B portion of Config v2 YAML, added directly under an existing `benchmark`:

```yaml
benchmark:
  wandb:
    project: my-benchmarks
    online: true
    entity: my-team
    runName: baseline-c4
    tags:
      - "experiment:baseline"
    # For offline receiver tests only, omit online and set:
    # syncUrl: http://127.0.0.1:8000/api/wandb/runs
```

The exporter runs after profiling completes, once local exporters have
written their files. Without `online: true`, it writes an offline `.wandb`
transaction log beneath the run's artifact directory for later `wandb sync`.
Online mode uses the native Rust HTTP client; it does not launch the Python SDK
or write that offline datastore.

> [!IMPORTANT]
> The offline datastore's artifact manifests reference exporter-staged copies
> under `<artifact-dir>/wandb/artifacts/staging/`. Until
> `wandb sync <artifact-dir>/wandb/offline-run-*` completes successfully, keep
> the artifact directory's whole `wandb/` tree in place — copying only the
> `offline-run-*` directory elsewhere leaves the staged artifact payloads
> behind and the artifact uploads fail. The original report files may move
> once the export has completed; only the `wandb/` tree must survive intact
> until sync.

## What Gets Uploaded

The following online run and artifact views require `--wandb-online` and a
working API key. The offline mode retains the table in the local `.wandb`
datastore instead; no cloud run appears until the operator syncs it separately.
Online upload is advisory: a network or artifact failure does not erase local
benchmark results, but the W&B export is reported as failed. Never assume an
incomplete cloud artifact is a complete bundle.

### Results table

The run's workspace contains a `summary_metrics` table with the same
metrics, ordering, and labels as the console results table:

| Metric | avg | min | max | p99 | p90 | p50 | std |
|---|---|---|---|---|---|---|---|
| TTFT (ms) | 369.03 | 312.13 | 765.81 | 727.41 | 381.85 | 327.52 | 132.54 |
| Req Latency (ms) | 4,381.82 | 3,936.46 | 4,615.45 | 4,614.24 | 4,603.33 | 4,425.42 | 205.00 |
| Output TPS/User | 249.53 | 232.87 | 277.71 | 276.07 | 261.33 | 246.04 | 12.99 |
| ... | | | | | | | |

Stats a metric does not produce (for example percentiles on count-style
metrics) appear as empty cells, matching the console's `N/A`.

> [!TIP]
> Table panels paginate by default. Use the page-size selector in the
> panel footer (10/25/50/100) to fit the whole table on one page.

### Metric scalars

Every finite cell of a complete result's table is also logged as an unrounded
scalar named `metrics/<metric tag>/<stat>`, for example
`metrics/request_latency/p50` or `metrics/time_to_first_token/avg`. The keys
carry no unit: values use the console table's display units, milliseconds for
latencies. Table cells remain rounded to two decimals, but scalars retain the
original values. Missing and non-finite cells are skipped. An incomplete or
cancelled result (the console's `INCOMPLETE RESULTS` banner) logs the table but
no metric scalars, since its metrics must not be compared with complete runs.

These scalars appear in the run summary and runs table. Bar charts, scatter
plots, and parallel coordinates can compare them across runs, including runs
grouped by a config key.

### Artifact bundle

The table also creates W&B's `run_table` artifact. When matching output
files exist, the run logs a separate, server-versioned `aiperf-<run-id>`
artifact of type `aiperf-run`. It includes eligible top-level JSON, CSV,
JSONL and Parquet outputs, plus selected image and HTML files in subfolders,
with artifact-relative paths preserved. This can include `inputs.json` or
record-level output containing benchmark prompts or responses. Inspect what
is in the local artifact directory **before** opting into online upload;
redacting the run config does not redact these files. Symlinks and unsafe
paths are rejected. The native online exporter supports this bundle
on Unix only and streams files from disk rather than buffering them; files of
2 GiB or more upload as 100 MiB signed parts through W&B's multipart lane,
with a 5 TiB per-file ceiling and an 8,192-file bundle guard. On other
platforms, online mode fails before opening a cloud
run; if a guard is exceeded on Unix, the advisory upload fails instead of
silently truncating files. Local benchmark results remain available. HTTP
calls have size-scaled timeouts, but a stalled NFS/FUSE artifact read can
still delay post-report completion indefinitely; upload timeouts are not a
filesystem timeout. Download a successfully committed bundle from the run's
**Artifacts** tab to reproduce or re-analyze the benchmark.

### Run config and tags

The run config records the endpoint type, model names, redacted URLs,
load generator settings (concurrency, request rate, request count,
duration), and the redacted CLI command. Tags include the AIPerf
version and a `benchmark-<id>` tag. In a project workspace you can
group or filter runs by any config key — for example, group a
concurrency sweep by `phases.0.concurrency`.

## Comparing Runs

Run the same benchmark at several settings, giving each run a
distinguishing name:

```bash
for c in 1 2 4 8; do
  aiperf profile ... \
      --concurrency "$c" \
      --wandb-project my-benchmarks \
      --wandb-online \
      --wandb-run-name "sweep-c${c}"
done
```

In the wandb project, open each run to read its full results table, use the
runs table to compare the same metric across runs side by side, or add a bar
chart panel of `metrics/request_latency/p50` to plot it per run.

## Troubleshooting

| Symptom | Cause / Fix |
|---------|-------------|
| No run appears after `--wandb-project` | Offline is the default; add `--wandb-online` and set `WANDB_API_KEY` for cloud upload. |
| `--wandb-online` or another W&B option requires `--wandb-project` | Select a project explicitly; online and `--wandb-sync-url` are mutually exclusive. |
| Online authentication or URL rejected | Set a valid `WANDB_API_KEY`, verify HTTPS `WANDB_BASE_URL` (or omit it for the default), and check local exporter diagnostics. Python `wandb login` state is not used by the native client. |
| Artifact upload fails | Local results remain available. Check the eligible file sizes, symlinks and paths; the exporter does not claim a partially uploaded artifact succeeded. |
