---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
sidebar-title: OTel and MLflow Telemetry
---

# OTel and MLflow Telemetry

## What You Will Learn

This tutorial walks through AIPerf's telemetry integrations:

- **Live OTel streaming** — push GenAI-spec metrics to an OpenTelemetry Collector in real time during a benchmark run.
- **Native MLflow live + final export** — stream benchmark metrics during
  `aiperf profile`, then finalize metrics and artifacts on the same MLflow run.
- **Plot upload compatibility** — use the Python-owned plot utility when an input artifact directory already contains an `mlflow_export.json` handoff.

Benchmark/profile MLflow execution is native Rust and does not require a Python
extra. The Python plot utility remains the separate path for uploading plots.

## Prerequisites

Install the native binary by following the
[native README](https://github.com/ai-dynamo/aiperf/blob/main/rust/README.md).
Live OTLP and native benchmark/profile MLflow live+final export require no
Python telemetry extra.

Install `aiperf[mlflow]` only on a machine that will run
`aiperf plot --mlflow-upload`; that Python utility uses the MLflow client
library for plot upload.

You also need the external services:

| Component | Purpose | Quick start |
|-----------|---------|-------------|
| OTel Collector | Receives OTLP/HTTP metrics | `docker run -p 4318:4318 otel/opentelemetry-collector-contrib` |
| MLflow Tracking Server | Stores runs, metrics, artifacts | `mlflow ui` (uses `file://./mlruns` for a local FileStore) |

Verify both are reachable before continuing:

```bash
# OTel Collector health (returns 200 on the base path when running)
curl -sf http://localhost:4318/ && echo "OTel Collector reachable"

# MLflow tracking server health
curl -sf http://localhost:5000/health && echo "MLflow reachable"
```

## Run a Profile with Telemetry Enabled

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
    --otel-url http://localhost:4318 \
    --mlflow-tracking-uri http://localhost:5000 \
    --mlflow-experiment my-experiment \
    --stream default
```

### Flag breakdown

| Flag | Effect |
|------|--------|
| `--otel-url http://localhost:4318` | Enables OTLP/HTTP export to the collector. Accepts `host`, `host:port`, or a full URL. |
| `--mlflow-tracking-uri http://localhost:5000` | Enables the native live+final MLflow run and points to your tracking server. |
| `--mlflow-experiment my-experiment` | Creates or reuses the named experiment. |
| `--stream default` | Activates the default OTLP streaming strategy (metrics + timing). Use `--stream metrics` for metrics only. |

The equivalent config-v2 YAML uses first-class benchmark-level telemetry groups, not artifact fields:

```yaml
benchmark:
  artifacts:
    dir: ./artifacts
  otel:
    metrics_url: http://localhost:4318
    stream_metrics_enabled: true
    stream_timing_enabled: true
    resource_attributes:
      deployment.environment: local
    gen_ai_provider: vllm
  mlflow:
    tracking_uri: http://localhost:5000
    experiment: my-experiment
    run_name: my-run
    tags:
      team: perf
    parent_run_id: null
    artifact_globs:
      - "*.json"
      - "*.csv"
```

### OTel resource attributes and transport policy

Add attributes with repeated flags or comma-separated pairs:

```bash
# Add these flags to the profile command above.
--otel-resource-attributes 'deployment.environment=local, team = perf' \
--otel-resource-attributes 'team=latency'
```

Keys and values are trimmed; the last value for a duplicate key wins. Supplying
these CLI flags replaces any YAML-authored resource-attribute map. Nonblank
entries require `KEY=VALUE` with both sides nonempty. Blank comma segments are
ignored, and additional `=` characters remain in the value.

Native HTTPS verifies certificates with bundled webpki roots. Custom CA files,
mTLS and insecure TLS modes are unsupported; nonempty general or metrics-specific
`OTEL_EXPORTER_OTLP_*CERTIFICATE`, `*_CLIENT_KEY` and `*_INSECURE` settings fail
preparation rather than being silently ignored.

## Inspect Live OTel Data

While the benchmark runs, metrics flow to your OTel Collector and from there to any configured backend (Prometheus, Grafana, Jaeger, etc.).

AIPerf emits metrics using [OTel GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/):

| OTel metric name | Description | Unit |
|-----------------|-------------|------|
| `gen_ai.client.operation.duration` | End-to-end request latency | s |
| `gen_ai.client.token.usage` | Token counts (input/output) | tokens |
| `gen_ai.client.operation.time_per_output_chunk` | Inter-token latency | s |
| `gen_ai.client.operation.time_to_first_chunk` | Time to first token | s |

Metrics carry standard GenAI attributes (`gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`) plus AIPerf-specific dimensions prefixed with `aiperf.*`.

### Example Grafana query

```promql
histogram_quantile(0.99,
  sum(rate(gen_ai_client_operation_duration_bucket[1m])) by (le, gen_ai_request_model)
)
```

## Inspect Live and Final MLflow Data

Open the MLflow UI at `http://localhost:5000` while the profile is active,
navigate to the configured experiment, and select the run. Native live points
appear under `live.*` before the profile exits. After completion, inspect that
same run for final metrics, metadata, and uploaded artifacts.

### Grouping benchmarks under a parent run

Use `--mlflow-parent-run-id` to organize multiple benchmarks as child runs under a single parent. This is useful for parameter sweeps or A/B comparisons.

```bash
# Create a parent run
mlflow runs create --experiment-name my-sweep
# Note the run_id from the output, e.g. "abc123def456"

# Run benchmarks as children
aiperf profile \
    --url http://localhost:8000 \
    --model my-model \
    --endpoint-type chat \
    --endpoint /v1/chat/completions \
    --streaming \
    --synthetic-input-tokens-mean 128 \
    --output-tokens-mean 128 \
    --mlflow-tracking-uri http://localhost:5000 \
    --mlflow-parent-run-id abc123def456 \
    --concurrency 4 \
    --request-count 64

aiperf profile \
    --url http://localhost:8000 \
    --model my-model \
    --endpoint-type chat \
    --endpoint /v1/chat/completions \
    --streaming \
    --synthetic-input-tokens-mean 128 \
    --output-tokens-mean 128 \
    --mlflow-tracking-uri http://localhost:5000 \
    --mlflow-parent-run-id abc123def456 \
    --concurrency 8 \
    --request-count 64
```

In the MLflow UI the parent run shows both child runs nested beneath it, making it straightforward to compare concurrency=4 vs concurrency=8 side by side.

## Attach Plots

The Python-owned plot utility can upload plots when its input directory already
contains a compatible `mlflow_export.json` handoff:

```bash
aiperf plot --paths ./artifacts/my-model-chat-concurrency4 --mlflow-upload
```

The `--mlflow-upload` flag reads that file and uploads generated PNG files to
the referenced run. Native profile execution writes a compatible
`mlflow_export.json` handoff, so the plot utility can append plots to the
native run.

## Customising provider.name

AIPerf infers the `gen_ai.provider.name` attribute (provider name) from the endpoint URL hostname. For example, requests to `api.openai.com` resolve to `openai`.

When auto-inference doesn't match your setup (e.g. you're running vLLM on `localhost`), override it explicitly:

```bash
aiperf profile \
    --url http://localhost:8000 \
    --model my-model \
    --endpoint-type chat \
    --endpoint /v1/chat/completions \
    --otel-url http://localhost:4318 \
    --stream default \
    --gen-ai-provider vllm \
    --concurrency 4 \
    --request-count 64
```

The value you pass appears as `gen_ai.provider.name` on every emitted OTLP
metric. Native MLflow live and final metrics use the same run; plot upload
remains Python-owned.

## Troubleshooting

### Collector or MLflow server unreachable

If the OTel Collector or MLflow tracking server cannot be reached, check that the
service is running, the port is correct, and (for Docker) the container port is
mapped to the host. For remote servers, check network connectivity and firewall rules.

### HTTP artifact uploads

For an HTTP tracking server, native artifact upload requires the run's
`mlflow-artifacts:` proxy URI. If the server uses another artifact scheme,
metrics and metadata can still be published, but native artifact upload is
skipped with a warning. Native support does not include arbitrary MLflow SDK
plugins or direct object-store artifact schemes.

### Plot upload reports a missing optional dependency

```
ImportError: MLflow integration requires the 'mlflow' package. Install with: pip install "aiperf[mlflow]"
```

The native `aiperf profile` telemetry and export paths do not need this extra.
Install it for the Python-owned plot upload utility:

```bash
pip install "aiperf[mlflow]"
```
