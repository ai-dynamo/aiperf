// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The HTTP wire client.
//!
//! Connection establishment, pooling, proxy tunnelling, TLS, DNS resolution,
//! URL and header construction, body preparation, inline media, SSE reading,
//! and the submit/poll lifecycle. None of it names `aiperf-engine`: all timing
//! routes through `crate::clock::Clock` and every response value it
//! produces is an `crate::model::exchange::measure` type.
//!
//! What is still engine-side is endpoint-dialect binding — request formatting
//! and response parsing through a `PreparedEndpoint` — because that trait
//! returns a body plan closing over the run's segment arena. Runtime callers
//! import this tree directly from `aiperf_core`; there is no re-export.

pub mod client;
pub mod config;
pub mod models;
pub mod ndjson;
pub mod responses;
pub mod sigv4;
#[cfg(feature = "sigv4")]
pub mod sigv4_aws;
pub mod sse;
pub mod transport;
