// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral load-generation dispatch, observation, and collection.
//!
//! - [`collector`] — `TraceCollector` and the report/record/status types.
//! - [`observer`] — `CollectorObserver`, a pure recorder into `TraceCollector`.
//! - [`turn`] — `TurnToSend`, `SampledSession`, `RuntimeSessionBackend`: the
//!   dispatch-ready turn vocabulary shared by every transport and by
//!   `aiperf_workloads::multiturn`'s dataset-backed conversation sourcing.

pub mod collector;
pub mod identity;
pub mod observer;
pub mod turn;
