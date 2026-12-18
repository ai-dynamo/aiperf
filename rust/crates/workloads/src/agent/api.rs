// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent-layer behavior for the native agent workload.
//!
//! This module owns the worker-local behavior built on the
//! `aiperf_core::model::agent` value vocabulary: the cancellation latch
//! ([`cancel`]), the worker-local tool-dispatch contract ([`tool`]), and the
//! environment lifecycle contract ([`environment`]). The value vocabulary
//! itself (spec, limits, stop reasons, cancel sources, tool-call values and
//! the `aiperf.trajectory/1` record types) lives in `aiperf_core::model::agent`.
//!
//! The module is deliberately worker-local and minimal: its only intra-workspace
//! dependency is `aiperf-core` (the `agent_model`, `clock` and `host_probe`
//! modules), and its external dependencies are only what the
//! behavior needs (`async-trait`, `smallvec`, `tokio`, `tokio-util`, `tracing`,
//! `zeroize`). It depends on no engine, graph or eval module.

#![deny(missing_docs)]

pub mod cancel;
pub mod environment;
pub mod tool;
