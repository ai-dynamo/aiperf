// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites for the owning package.

#[cfg(feature = "test-util")]
#[path = "integration/agentx_parent_affinity_native.rs"]
mod agentx_parent_affinity_native;

#[path = "integration/centralized_sticky_reuse_e2e.rs"]
mod centralized_sticky_reuse_e2e;

#[cfg(all(feature = "streaming", feature = "test-util"))]
#[path = "integration/flat_streaming_pipeline_native.rs"]
mod flat_streaming_pipeline_native;

#[cfg(feature = "test-util")]
#[path = "integration/grpc_dropped_completion.rs"]
mod grpc_dropped_completion;

#[cfg(all(feature = "grpc", feature = "test-util"))]
#[path = "integration/grpc_worker_native.rs"]
mod grpc_worker_native;

#[cfg(feature = "test-util")]
#[path = "integration/session_close_native.rs"]
mod session_close_native;

#[cfg(feature = "test-util")]
#[path = "integration/session_close_sockets.rs"]
mod session_close_sockets;

#[cfg(feature = "streaming")]
#[path = "integration/streaming_pipeline.rs"]
mod streaming_pipeline;

#[path = "integration/streaming_pipeline_eviction.rs"]
mod streaming_pipeline_eviction;

#[cfg(feature = "grpc")]
#[cfg(feature = "grpc")]
#[path = "integration/transport_grpc_transport.rs"]
mod transport_grpc_transport;

#[cfg(all(feature = "websocket", feature = "test-util"))]
#[path = "integration/websocket_native.rs"]
mod websocket_native;

#[cfg(all(feature = "grpc", feature = "test-util"))]
#[path = "integration/vllm_control_native.rs"]
mod vllm_control_native;

#[cfg(feature = "test-util")]
#[path = "integration/context_overflow_capture_native.rs"]
mod context_overflow_capture_native;

#[cfg(feature = "test-util")]
#[path = "integration/error_measurement_capture_native.rs"]
mod error_measurement_capture_native;

#[cfg(all(feature = "streaming", feature = "test-util"))]
#[path = "integration/flat_streaming_socket_native.rs"]
mod flat_streaming_socket_native;

#[cfg(feature = "test-util")]
#[path = "integration/turn_execution_worker_threads.rs"]
mod turn_execution_worker_threads;

#[cfg(feature = "test-util")]
#[path = "integration/worker_session_close_native.rs"]
mod worker_session_close_native;

#[cfg(feature = "test-util")]
use aiperf_engine::capture::fixture_turns as capture_fixtures;

#[cfg(feature = "test-util")]
#[path = "support/session_capture.rs"]
mod session_capture;

#[cfg(feature = "test-util")]
#[path = "support/session_worker_fixtures.rs"]
mod session_worker_fixtures;

#[cfg(all(feature = "streaming", feature = "test-util"))]
#[path = "support/flat_streaming_session_fixtures.rs"]
mod flat_streaming_session_fixtures;
