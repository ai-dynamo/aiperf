// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM endpoint families: the HTTP generate endpoint and the gRPC generate endpoint.

pub(super) mod generate;
#[cfg(feature = "grpc-vllm")]
pub(super) mod grpc_generate;
