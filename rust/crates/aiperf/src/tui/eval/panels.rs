// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation panels and the glyphs, colors, and number formats they share.

pub mod active;
pub mod history;
pub mod logs;
pub mod outcomes;
pub mod status;
pub mod timeline;
pub mod trials;

use crate::tui::eval::model::{Outcome, Stage};
use crate::tui::eval::state::board::RepetitionStatus;
use crate::tui::format::grouped;
use crate::tui::panels::progress::SPINNER;
use crate::tui::style::{Ansi, ERROR, Rgb, TEXT_MUTED, TextStyle, WARNING};
use crate::tui::text::Span;

/// The spinner frame at monotonic `mono`.
#[must_use]
pub fn spinner(mono: f64) -> char {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (mono.max(0.0) / 0.08) as usize;
    SPINNER[n % SPINNER.len()]
}

/// An outcome's color.
#[must_use]
pub const fn outcome_color(outcome: &Outcome) -> Rgb {
    match outcome {
        Outcome::Passed => Ansi::Green.rgb(),
        Outcome::Failed => Ansi::Red.rgb(),
        Outcome::Excluded(_) => TEXT_MUTED,
        Outcome::Unscored(_) => Ansi::Yellow.rgb(),
        Outcome::Infrastructure(_) => WARNING,
        Outcome::HarnessFault(_) => ERROR,
    }
}

/// An outcome's one-cell glyph.
#[must_use]
pub const fn outcome_glyph(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Passed => "●",
        Outcome::Failed => "✖",
        Outcome::Excluded(_) => "◌",
        Outcome::Unscored(_) => "◐",
        Outcome::Infrastructure(_) => "⊘",
        Outcome::HarnessFault(_) => "‼",
    }
}

/// An outcome as a colored `glyph label` span.
#[must_use]
pub fn outcome_span(outcome: &Outcome) -> Span {
    Span::new(
        format!("{} {}", outcome_glyph(outcome), outcome.label()),
        TextStyle::fg(outcome_color(outcome)),
    )
}

/// A trial's one-cell glyph at monotonic `mono`.
#[must_use]
pub fn trial_glyph(status: &RepetitionStatus, mono: f64) -> Span {
    match status {
        RepetitionStatus::Pending => Span::new("○", TextStyle::fg(TEXT_MUTED).dimmed()),
        RepetitionStatus::Active => {
            Span::new(spinner(mono).to_string(), TextStyle::fg(Ansi::Cyan.rgb()))
        }
        RepetitionStatus::Retrying => Span::new("↻", TextStyle::fg(Ansi::Yellow.rgb())),
        RepetitionStatus::Done(outcome) => Span::new(
            outcome_glyph(outcome),
            TextStyle::fg(outcome_color(outcome)),
        ),
        RepetitionStatus::NotRun => Span::new("·", TextStyle::fg(TEXT_MUTED)),
    }
}

/// A stage's color.
#[must_use]
pub const fn stage_color(stage: Stage) -> Rgb {
    match stage {
        Stage::Provision => Ansi::Blue.rgb(),
        Stage::Agent => Ansi::Cyan.rgb(),
        Stage::Oracle => Ansi::Magenta.rgb(),
        Stage::Freeze => Ansi::Yellow.rgb(),
        Stage::Verify => Ansi::Green.rgb(),
        Stage::Teardown => TEXT_MUTED,
    }
}

/// A token or call count, compact past ten thousand (`12.3k`, `4.56M`).
#[must_use]
pub fn compact(value: u64) -> String {
    #[allow(clippy::cast_precision_loss)]
    let v = value as f64;
    if value < 10_000 {
        grouped(v, 0)
    } else if value < 1_000_000 {
        format!("{:.1}k", v / 1e3)
    } else if value < 1_000_000_000 {
        format!("{:.2}M", v / 1e6)
    } else {
        format!("{:.2}B", v / 1e9)
    }
}

/// A rate as a percentage with one decimal (`66.7%`).
#[must_use]
pub fn percent(fraction: f64) -> String {
    format!("{:.1}%", fraction * 100.0)
}

/// Seconds as `850ms`, `2.4s`, or `1m 05s`.
#[must_use]
pub fn latency(seconds: f64) -> String {
    if seconds < 1.0 {
        format!("{:.0}ms", seconds * 1e3)
    } else if seconds < 60.0 {
        format!("{seconds:.1}s")
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let whole = seconds.round() as u64;
        format!("{}m {:02}s", whole / 60, whole % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_format_compactly() {
        assert_eq!(compact(9_999), "9,999");
        assert_eq!(compact(12_345), "12.3k");
        assert_eq!(compact(4_560_000), "4.56M");
        assert_eq!(percent(2.0 / 3.0), "66.7%");
        assert_eq!(latency(0.85), "850ms");
        assert_eq!(latency(2.44), "2.4s");
        assert_eq!(latency(65.2), "1m 05s");
    }
}
