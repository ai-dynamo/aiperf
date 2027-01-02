// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native request execution and transport placement.
#[cfg(feature = "grpc")]
pub mod grpc_execution;
#[cfg(feature = "grpc")]
pub mod grpc_turn_execution;
pub mod http_execution;
pub mod native_transport;
#[cfg(feature = "streaming")]
pub mod streaming_action_binding;
#[cfg(feature = "streaming")]
pub mod streaming_pipeline;
#[cfg(feature = "streaming")]
pub mod streaming_session_lifecycle;
pub mod transport;
pub mod turn_execution;
#[cfg(feature = "grpc")]
pub mod vllm_control;
#[cfg(feature = "websocket")]
pub mod ws_execution;

#[cfg(test)]
mod transport_reduce_allocation_tests;

#[cfg(test)]
mod capture_session_close_tests;
#[cfg(test)]
mod capture_settlement_tests;

#[cfg(any(test, feature = "test-util"))]
pub mod capture_probes;
