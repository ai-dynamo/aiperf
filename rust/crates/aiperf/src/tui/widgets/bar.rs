// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Progress bar renderables: Rich `ProgressBar` and Textual `Bar`.

use crate::tui::style::{BAR_BACK, BAR_COMPLETE, BAR_FINISHED, TextStyle};
use crate::tui::text::Span;

/// Rich `ProgressBar` for `completed` out of 100.
#[must_use]
pub fn rich_bar(cells: usize, completed: f64) -> Vec<Span> {
    let completed = completed.clamp(0.0, 100.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let halves = (cells as f64 * 2.0 * completed / 100.0) as usize;
    let (bars, half) = (halves / 2, halves % 2);
    let finished = completed >= 100.0;
    let complete_style = TextStyle::fg(if finished { BAR_FINISHED } else { BAR_COMPLETE });
    let back = TextStyle::fg(BAR_BACK);
    let mut out = Vec::new();
    if bars > 0 {
        out.push(Span::new("━".repeat(bars), complete_style));
    }
    if half > 0 {
        out.push(Span::new("╸", complete_style));
    }
    let mut remaining = cells - bars - half;
    if remaining > 0 {
        if half == 0 && bars > 0 {
            out.push(Span::new("╺", back));
            remaining -= 1;
        }
        if remaining > 0 {
            out.push(Span::new("━".repeat(remaining), back));
        }
    }
    out
}

/// Eighth-block partials, empty to full.
const EIGHTHS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];

/// A left-aligned horizontal block bar of `cells` filled to `fraction`, with
/// eighth-cell resolution (`█████▍    `), padded with spaces.
#[must_use]
pub fn block_bar(cells: usize, fraction: f64) -> String {
    let fraction = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let eighths = (fraction * cells as f64 * 8.0).round() as usize;
    let (full, partial) = (eighths / 8, eighths % 8);
    let mut bar = "█".repeat(full.min(cells));
    if full < cells {
        bar.push(EIGHTHS[partial]);
        bar.push_str(&" ".repeat(cells - full - 1));
    }
    bar
}

/// Textual `Bar` renderable with highlight range `(0, cells * fraction)`.
#[must_use]
pub fn textual_bar(
    cells: usize,
    fraction: f64,
    highlight: TextStyle,
    background: TextStyle,
) -> Vec<Span> {
    #[allow(clippy::cast_precision_loss)]
    let end_raw = (cells as f64 * fraction).min(cells as f64);
    if end_raw <= 0.0 {
        return vec![Span::new("━".repeat(cells), background)];
    }
    let end = (end_raw * 2.0).round_ties_even() / 2.0;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let end_int = end as usize;
    let half_end = end - end.trunc() > 0.0;
    let mut out = vec![Span::new("━".repeat(end_int), highlight)];
    if half_end {
        out.push(Span::new("╸", highlight));
    }
    #[allow(clippy::cast_precision_loss)]
    let at_end = (end - cells as f64).abs() < f64::EPSILON;
    if !half_end && !at_end {
        out.push(Span::new("╺", background));
    }
    let tail = cells.saturating_sub(end_int + 1);
    if tail > 0 {
        out.push(Span::new("━".repeat(tail), background));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_bars_resolve_eighths_and_pad_to_width() {
        assert_eq!(block_bar(4, 0.0), "    ");
        assert_eq!(block_bar(4, 1.0), "████");
        assert_eq!(block_bar(4, 0.5), "██  ");
        assert_eq!(block_bar(4, 0.3125), "█▎  ");
        assert_eq!(block_bar(4, f64::NAN), "    ");
    }
}
