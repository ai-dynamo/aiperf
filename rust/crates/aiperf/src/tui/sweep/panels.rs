// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep page panels, each behind [`super::SweepPanel`].

pub mod best;
pub mod chart;
pub mod history;
pub mod progress;
pub mod results;

use crate::tui::format::grouped;
use crate::tui::sweep::model::Headline;

/// A headline value for display: throughput with 1 decimal, latencies with 2.
#[must_use]
pub fn headline_value(headline: &Headline, value: f64) -> String {
    grouped(value, if headline.is_higher_better { 1 } else { 2 })
}
