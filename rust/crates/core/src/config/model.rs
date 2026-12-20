// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed Config-v2 model modules shared as the benchmark wire type.
//!
//! These leaf modules define the typed benchmark domain object and its
//! protocol-v2 wire projection, shared by the runtime and the CLI.

pub mod agent;
pub mod artifacts;
pub mod config;
pub mod content_server;
pub mod dataset;
pub mod dataset_stream;
pub mod dispatch;
pub mod endpoint;
pub mod export;
pub mod metrics;
pub mod models;
pub mod normalized_enum;
pub mod phase;
pub mod public_catalog;
pub mod random_range;
pub mod rate_series;
pub mod replay_engine;
pub mod run;
pub mod runtime;
pub mod speed_bench;
pub mod telemetry;
pub mod tokenizer;
pub mod transport;
pub mod workload_kind;

pub use config::BenchmarkConfig;
pub use dispatch::{DispatchMode, resolve_dispatch};
pub use run::{AuthoredCorpusBounds, BenchmarkRun, PlannedReplayTrace, VariationSpec};
pub use runtime::MAX_WORKER_GROUPS;
pub use workload_kind::{WorkloadKind, workload_kind};
