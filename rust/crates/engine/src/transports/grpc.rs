// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-injected gRPC transport.
//!
//! The wire client and the KServe/Riva dialect codecs live in the
//! `crate::grpc_wire` module; only [`sink`] stays here, because it
//! binds those codecs to a runtime `PreparedEndpoint`.

pub mod sink;

#[cfg(test)]
mod feature_closure_tests;

pub use sink::*;
