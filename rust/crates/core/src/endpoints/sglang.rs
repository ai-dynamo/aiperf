// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang endpoint families: the HTTP generate endpoint and the gRPC runtime v1 endpoints.

pub(super) mod generate;
#[cfg(feature = "grpc-sglang")]
pub(super) mod runtime_v1;
#[cfg(feature = "grpc-sglang")]
pub(super) mod runtime_v1_grpc;
#[cfg(feature = "grpc-sglang")]
pub(super) mod runtime_v1_text_generate;
