// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "integration/access_logs.rs"]
mod access_logs;
#[path = "integration/accuracy_integration.rs"]
mod accuracy_integration;
#[path = "integration/ansi_color.rs"]
mod ansi_color;
#[path = "integration/balancer.rs"]
mod balancer;
#[path = "integration/build_git.rs"]
mod build_git;
#[path = "integration/embeddings_rust_default.rs"]
mod embeddings_rust_default;
#[path = "integration/grpc_integration.rs"]
mod grpc_integration;
#[path = "integration/http_framing_limits.rs"]
mod http_framing_limits;
#[path = "integration/http_wire.rs"]
mod http_wire;
#[path = "integration/in_process.rs"]
mod in_process;
#[path = "integration/lifecycle_readiness.rs"]
mod lifecycle_readiness;
#[cfg(unix)]
#[path = "integration/listener_sockets.rs"]
mod listener_sockets;
#[path = "integration/record_requests.rs"]
mod record_requests;
#[path = "integration/recorder_summary_edge_pins.rs"]
mod recorder_summary_edge_pins;
#[path = "integration/recorder_summary_pins.rs"]
mod recorder_summary_pins;
#[path = "integration/throughput_sampler.rs"]
mod throughput_sampler;
#[path = "integration/timed_streams.rs"]
mod timed_streams;
#[path = "integration/tls_integration.rs"]
mod tls_integration;
#[path = "integration/websocket_sockets.rs"]
mod websocket_sockets;
#[path = "integration/websocket_wire.rs"]
mod websocket_wire;

#[path = "support/announced.rs"]
mod announced;
#[path = "support/binary.rs"]
mod binary;

use aiperf_test_support::isolation;
