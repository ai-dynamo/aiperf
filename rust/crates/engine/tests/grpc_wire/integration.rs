// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native gRPC transport socket integration proofs.

#[path = "integration/feature_closure.rs"]
mod feature_closure;
#[cfg(feature = "test-util")]
#[path = "integration/native_connect.rs"]
mod native_connect;

#[path = "integration/pooled_recovery.rs"]
mod pooled_recovery;
#[path = "integration/request_record.rs"]
mod request_record;

#[path = "integration/transport_grpc_riva_transport.rs"]
mod transport_grpc_riva_transport;

#[path = "integration/transport_grpc_sglang.rs"]
mod transport_grpc_sglang;
