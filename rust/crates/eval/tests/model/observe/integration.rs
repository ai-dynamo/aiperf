// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consolidated integration suites for the observation module.
//!
//! Projection-fixture suites register here as
//! `#[path = "integration/<suite>.rs"] mod <suite>;` as they land.

#[path = "support/harness.rs"]
mod harness;

#[path = "integration/authority_estimates.rs"]
mod authority_estimates;
#[path = "integration/decode_bounds.rs"]
mod decode_bounds;
#[path = "integration/denominator_integrity.rs"]
mod denominator_integrity;
#[path = "integration/fixture_drift.rs"]
mod fixture_drift;
#[path = "integration/gap_delivery.rs"]
mod gap_delivery;
#[path = "integration/lifecycle_axes.rs"]
mod lifecycle_axes;
#[path = "integration/lifecycle_repair.rs"]
mod lifecycle_repair;
#[path = "integration/pagination_boundary.rs"]
mod pagination_boundary;
#[path = "integration/projection_streams.rs"]
mod projection_streams;
#[path = "integration/reconnect_windows.rs"]
mod reconnect_windows;
#[path = "integration/sink_ordering.rs"]
mod sink_ordering;
#[path = "integration/snapshot_bounds.rs"]
mod snapshot_bounds;
