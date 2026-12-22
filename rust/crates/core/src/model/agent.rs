// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent-layer values for the native agent workload.
//!
//! This module owns the pure value vocabulary every agent-side consumer
//! imports: the agent specification and limits ([`spec`], [`limits`]), the
//! authored accelerator requirements ([`accelerator`]), stop
//! and failure classification ([`stop`]), the cancellation source
//! ([`cancel`]), tool-call values ([`tool`]), the request-plane blob
//! serializers ([`request_wire`]), and the `aiperf.trajectory/1` record types
//! ([`trajectory`]). The latch, dispatch and environment behavior stays in
//! `aiperf_workloads::agent::api`.
//!
//! The module is deliberately value-only: its only intra-workspace dependency
//! is [`crate::model::exchange`], and its external dependencies are only what
//! the types need (`bytes`, `serde`, `serde_json`, `uuid`). It has no async
//! runtime dependency.

#![deny(missing_docs)]

pub mod accelerator;
pub mod cancel;
pub mod limits;
pub mod request_wire;
mod serde_util;
pub mod spec;
pub mod stop;
pub mod tool;
pub mod trajectory;
