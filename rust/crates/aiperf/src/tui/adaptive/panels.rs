// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive page panels, each behind [`super::AdaptivePanel`].

pub mod chart;
pub mod status;
pub mod values;
pub mod windows;

use crate::tui::adaptive::model::Verdict;
use crate::tui::style::{Ansi, Rgb};

/// Pass green, fail red, inconclusive yellow.
#[must_use]
pub const fn verdict_color(verdict: Verdict) -> Rgb {
    match verdict {
        Verdict::Pass => Ansi::Green.rgb(),
        Verdict::Fail => Ansi::Red.rgb(),
        Verdict::Inconclusive => Ansi::Yellow.rgb(),
    }
}

/// `pass`, `fail`, `inconclusive`.
#[must_use]
pub const fn verdict_text(verdict: Verdict) -> &'static str {
    match verdict {
        Verdict::Pass => "pass",
        Verdict::Fail => "fail",
        Verdict::Inconclusive => "inconclusive",
    }
}

/// A control value without a needless `.0` (`19`, `2.5`).
#[must_use]
pub fn control_text(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{value:.0}")
    } else {
        crate::tui::format::grouped(value, 2)
    }
}
