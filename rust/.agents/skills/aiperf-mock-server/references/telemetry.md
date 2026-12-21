<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Mock telemetry fixtures

Routes/registries are in `crates/mock-server/src/app.rs`, prom.rs and dcgm.rs.
The native consumer is `crates/results`. Inspect actual scraper config and outputs: a reachable
metrics endpoint is not proof a benchmark collected or exported it.

| Scrape family | Endpoint |
| --- | --- |
| Mock request/token/timing/error instrumentation | /metrics with aiperf_mock_* |
| Accuracy tally | /accuracy and appended aiperf_mock_accuracy_* when loaded |
| Backend dialects | /vllm/metrics, /sglang/metrics, /trtllm/metrics |
| Dynamo | /dynamo_frontend/metrics, /dynamo_component/prefill/metrics, /dynamo_component/decode/metrics |
| GPUs | /dcgm1/metrics and /dcgm2/metrics |
| Node exporter | /node_exporter/metrics |

Read source for exact metric families/labels rather than copying another backend's
schema. Include cache/offload/preemption and speculative-acceptance fields when
those are the claim. Distinguish leader-rank fixture labels and percentage/ratio
units from independently measured GPU/model state.

Default exposition is classic Prometheus text. --openmetrics changes content type,
EOF marker and counter-family metadata conventions while retaining counter sample
suffixes. Test both decoding and emitted values; renaming a header alone does not
prove OpenMetrics. --no-metrics disables recording while routes remain available
and can report zeros. A zero scrape then is not zero workload or verified scraper
behavior. Do not assert a universal throughput improvement from disabled metrics.

DCGM fixtures use --dcgm-gpu-name, --dcgm-num-gpus, --dcgm-min-throughput,
--dcgm-window-sec, --dcgm-hostname/hostname-label, --dcgm-seed and --dcgm-auto-load.
Current defaults include h200, two GPUs, floor 100, one-second window and synthetic
auto-load. Inspect actual deterministic UUID/hostname/model labels, FB memory,
utilization, clocks, temperatures, power/energy, errors/violations and engine/SM
activity. Source fixtures are not actual device telemetry; ratios scaled by a
consumer need unit-aware assertions.

For native server-metrics and GPU-telemetry runs select fixed cadence/workload,
verify requests hit the selected scrape paths, and inspect summary plus every
promised JSON/CSV/Parquet artifact. Validate timestamps, sample counts, labels,
units and field absence independently. A healthy benchmark without telemetry
artifacts does not satisfy that output surface. Preserve raw scrapes and exported
evidence under disclosure scope; private endpoint labels can be sensitive too.
