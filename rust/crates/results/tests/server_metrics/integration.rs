// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration suites share one explicitly registered test executable.

#[path = "integration/histogram_bounds.rs"]
mod histogram_bounds;
#[cfg(feature = "live-telemetry")]
#[path = "integration/scrape_target.rs"]
mod scrape_target;
#[path = "integration/warn_once.rs"]
mod warn_once;
#[path = "integration/warn_sources.rs"]
mod warn_sources;
