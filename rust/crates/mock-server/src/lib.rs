// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic inference server for AIPerf benchmarks and tests.
//!
//! Provides OpenAI-compatible APIs, multi-backend Prometheus metrics simulation,
//! configurable latency, and deterministic responses for benchmarking.

#[cfg(test)]
use aiperf_core::clock::test_util::paused_clock;

#[cfg(test)]
use aiperf_test_support::tracing_capture;

pub mod accuracy;
pub mod agentic;
pub mod app;
pub mod balancer;
pub mod blocking;
pub mod codex_bridge;
pub mod config;
pub mod dcgm;
pub mod fastmock;
pub mod grpc;
pub mod handlers;
pub mod http_core;
pub mod latency;
pub mod listener;
pub mod metrics;
pub mod models;
pub mod node_exporter;
pub mod observability;
pub mod prefix_cache;
pub mod prom;
pub mod request;
pub mod scheduler;
pub mod sharded;
pub mod state;
pub mod terminal;
pub mod throughput;
pub mod tls;
pub mod tokens;
#[cfg(all(feature = "uring", target_os = "linux"))]
pub mod uring;
pub mod websocket;
pub(crate) mod wire_json;

pub use app::{AppState, build_router};
pub use config::{LogLevel, MockServerConfig};
pub use request::capture::RequestCapture;
