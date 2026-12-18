// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf HTTP transport sink and timing recording.
//!
//! All timing uses [`aiperf_core::clock::Clock`] for both live and
//! virtual-time runs. HTTP wire translation for transport-agnostic endpoint
//! dialects lives in `crate::transports::endpoint_binding`; the connection,
//! client, model, and SSE machinery is imported from
//! `aiperf_core::transport_http_wire`, `aiperf_core::transport_sdk`, and
//! `aiperf_core::endpoints` directly.

pub(crate) mod request_id;
pub mod sink;

pub use sink::*;
