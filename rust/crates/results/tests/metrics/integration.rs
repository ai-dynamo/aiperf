// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/cancellation_admission.rs"]
mod cancellation_admission;
#[path = "integration/effective_latency_oracle_evidence.rs"]
mod effective_latency_oracle_evidence;
#[path = "integration/request_reports.rs"]
mod request_reports;
#[path = "integration/serialized_shard_folds.rs"]
mod serialized_shard_folds;
#[path = "integration/sketch_wire_size.rs"]
mod sketch_wire_size;
#[path = "integration/tif_prefill_population.rs"]
mod tif_prefill_population;
#[path = "integration/token_accounting.rs"]
mod token_accounting;
#[path = "integration/usage_metrics_pipeline.rs"]
mod usage_metrics_pipeline;
