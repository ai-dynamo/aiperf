// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The report I/O writer package.
//!
//! These modules are the file-I/O half of the report vocabulary: the atomic commit of a
//! finalized report, the capability-limited artifact surface every SDK
//! consumes, content-addressed distribution identity, and the narrow
//! host-service traits a direct transport is given. Keeping them here is what
//! leaves `aiperf_core::model::report` pure.
//!
//! - [`artifact`] — the capability-limited artifact access every SDK consumes.
//! - [`distribution_identity`] — the content-addressed identity of a
//!   distribution.
//! - [`redact_stream`] — spill-backed held-file member projection; it performs
//!   file I/O, so it lives in this I/O-owning crate rather than in the pure
//!   report vocabulary.
//! - [`report`] — the atomic commit of a finalized report projection.
//! - [`server_metrics_parquet_wire`] — ownership-aware private wire cleanup.
//! - [`services`] — the narrow clock, graph, metrics, artifact, and
//!   cancellation host traits a direct transport is given in place of
//!   `RunContext`.

pub mod artifact;
pub mod distribution_identity;
pub mod redact_stream;
pub mod report;
pub mod server_metrics_parquet_wire;
pub mod services;
