// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Every staged engine integration suite shares this one test executable.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[cfg(all(feature = "distributed", feature = "otel"))]
#[path = "runtime/integration/artifact_terminal_order.rs"]
mod artifact_terminal_order;

#[path = "integration/control_hooks.rs"]
mod control_hooks;

#[path = "integration/agent_embedding.rs"]
mod agent_embedding;

#[path = "integration/server_metrics_sim_driver.rs"]
mod server_metrics_sim_driver;

#[path = "readiness/integration.rs"]
mod readiness_integration;

#[cfg(feature = "websocket")]
#[path = "transport/websocket_wire/integration.rs"]
mod websocket_wire_integration;

#[path = "capture/integration.rs"]
mod capture_integration;

#[path = "request/integration.rs"]
mod request_integration;

#[path = "transports/integration.rs"]
mod transports_integration;

#[cfg(feature = "grpc")]
#[path = "grpc_wire/integration.rs"]
mod grpc_wire_integration;
#[path = "kernel/integration.rs"]
mod kernel_integration;
#[path = "phase/integration.rs"]
mod phase_integration;

#[path = "graph/integration.rs"]
mod graph_integration;

#[path = "runtime/integration.rs"]
mod runtime_integration;

#[cfg(feature = "distributed")]
#[path = "distributed/integration.rs"]
mod distributed_integration;
