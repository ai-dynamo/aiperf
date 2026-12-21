// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

#[path = "env/read_raw.rs"]
mod env_read_raw;

#[path = "fsio/integration.rs"]
mod fsio_integration;

#[path = "clock/integration.rs"]
mod clock_integration;

#[path = "model/exchange/integration.rs"]
mod model_exchange_integration;

#[path = "model/report/integration.rs"]
mod report_model_integration;

#[path = "segment_store/integration.rs"]
mod segment_store_integration;

#[path = "model/graph/integration.rs"]
mod graph_model_integration;

#[path = "kubernetes_contracts/crd_wire.rs"]
mod kubernetes_contracts_crd_wire;

#[path = "protocol/benchmark_run_schema.rs"]
mod protocol_benchmark_run_schema;

#[path = "protocol/sweep_run_event_wire.rs"]
mod protocol_sweep_run_event_wire;

#[path = "registry/register.rs"]
mod registry_register;

#[path = "replay/trace_contract.rs"]
mod replay_trace_contract;

#[path = "replay/trace_wire.rs"]
mod replay_trace_wire;

#[path = "registry/ui.rs"]
mod registry_ui;

#[path = "grpc_protocols/contracts.rs"]
mod grpc_protocols_contracts;

#[cfg(feature = "grpc-kserve")]
#[path = "grpc_protocols/kserve_protocol.rs"]
mod grpc_protocols_kserve_protocol;

#[cfg(feature = "grpc-riva")]
#[path = "grpc_protocols/riva_protocol.rs"]
mod grpc_protocols_riva_protocol;

#[cfg(feature = "grpc-sglang")]
#[path = "grpc_protocols/sglang_protocol.rs"]
mod grpc_protocols_sglang_protocol;

#[cfg(feature = "grpc-vllm")]
#[path = "grpc_protocols/vllm_protocol.rs"]
mod grpc_protocols_vllm_protocol;

#[path = "transport_http_wire/integration.rs"]
mod transport_http_wire_integration;

#[cfg(feature = "sigv4")]
#[path = "transport_http_wire/sigv4_aws.rs"]
mod transport_http_wire_sigv4_aws;

#[path = "endpoints/integration.rs"]
mod endpoints_integration;

#[path = "tokenizers/integration.rs"]
mod tokenizers_integration;

#[path = "request_execution/integration.rs"]
mod request_execution_integration;
