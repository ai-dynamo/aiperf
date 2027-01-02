// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The experimental-release notice for the Rust version of AIPerf.
//!
//! Every `aiperf profile` run logs [`NOTICE`] once ([`log_notice`]), as does
//! every `aiperf kube profile`, `kube generate` and `kube sweep` invocation,
//! and the dashboard header tags the phase name with [`HEADER_TAG`]
//! ([`header_phase_spans`]). There is no opt-out: the notice is logged on
//! [`crate::logging::MANDATORY_TARGET`], which no `--log-level`, YAML level or
//! `AIPERF_LOG` directive suppresses, and it stays until the Rust version's
//! initial release.
//!
//! Removal is local to this module: delete this file, its `mod` line in
//! `lib.rs`, the [`log_notice`] calls in `profile.rs` and `kube.rs`, and the
//! [`header_phase_spans`] call in `tui/chrome/header.rs` (restoring the plain
//! phase-name span), then delete `tests/e2e/test_experimental_notice.rs` and
//! the `kube_benchmark_leaves_log_the_experimental_notice` integration test,
//! turn the kube tests' `assert_only_experimental_notice` checks back into
//! empty-stderr checks, and re-bless the dashboard snapshots
//! (`AIPERF_TUI_BLESS=1`). The logging
//! module's mandatory target is general and stays.

use crate::tui::style::{TEXT_MUTED, TextStyle, WARNING};
use crate::tui::text::{Justify, Span, fit, width};

/// The one-line notice logged at the start of every run.
pub(crate) const NOTICE: &str = "AIPerf (Rust) is experimental: for the highest-sensitivity \
     benchmarks, confirm results with the Python CLI until the initial release.";

/// The dashboard header's tag after the phase name.
pub(crate) const HEADER_TAG: &str = "EXPERIMENTAL";

/// Separator between the phase name and [`HEADER_TAG`].
const SEPARATOR: &str = " · ";

/// Log [`NOTICE`] as a warning on the mandatory target, so level filters
/// cannot hide it. `aiperf profile` calls it once per run, after the run's log
/// file is bound and its dashboard (if any) is up, so the line reaches the
/// console, the dashboard's log pane and `logs/aiperf.log`; the Kubernetes
/// benchmark-authoring leaves call it once per invocation, on stderr.
pub(crate) fn log_notice() {
    tracing::warn!(target: crate::logging::MANDATORY_TARGET, "{NOTICE}");
}

/// The header's left-column spans: the phase name (if any), then
/// [`HEADER_TAG`]. Within `cells`, the tag is kept whole and the phase name is
/// truncated first; only a column narrower than the tag itself cuts the tag.
#[must_use]
pub(crate) fn header_phase_spans(name: &str, name_style: TextStyle, cells: usize) -> Vec<Span> {
    let tag = Span::new(HEADER_TAG, TextStyle::fg(WARNING).bold());
    if name.is_empty() {
        return vec![tag];
    }
    let reserved = width(SEPARATOR) + width(HEADER_TAG);
    let room = cells.saturating_sub(reserved);
    if room == 0 {
        return vec![tag];
    }
    let mut spans = fit(
        &[Span::new(name, name_style)],
        room.min(width(name)),
        Justify::Left,
        name_style,
    );
    spans.push(Span::new(SEPARATOR, TextStyle::fg(TEXT_MUTED)));
    spans.push(tag);
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::style::PRIMARY;
    use crate::tui::text::spans_width;

    fn text(spans: &[Span]) -> String {
        spans.iter().map(|s| s.text.as_str()).collect()
    }

    #[test]
    fn the_tag_follows_the_phase_name_when_it_fits() {
        let style = TextStyle::fg(PRIMARY).bold();
        for name in [
            "Warmup",
            "Warmup Grace",
            "Profiling",
            "Grace Period",
            "Records",
        ] {
            let spans = header_phase_spans(name, style, 40);
            assert_eq!(text(&spans), format!("{name} · EXPERIMENTAL"));
            let tag = spans.last().expect("tag span");
            assert_eq!(tag.style, TextStyle::fg(WARNING).bold());
        }
    }

    #[test]
    fn without_a_phase_the_tag_stands_alone() {
        let spans = header_phase_spans("", TextStyle::NONE, 40);
        assert_eq!(text(&spans), "EXPERIMENTAL");
    }

    /// At 80 columns the header's left third leaves 25 cells: the longest
    /// phase names must lose their tail, never the tag.
    #[test]
    fn a_narrow_column_truncates_the_phase_name_not_the_tag() {
        let spans = header_phase_spans("Warmup Grace", TextStyle::NONE, 25);
        assert_eq!(spans_width(&spans), 25);
        assert!(
            text(&spans).ends_with(" · EXPERIMENTAL"),
            "{}",
            text(&spans)
        );
        assert!(text(&spans).starts_with("Warmup Gra"), "{}", text(&spans));
    }

    #[test]
    fn a_column_too_narrow_for_the_name_keeps_only_the_tag() {
        let spans = header_phase_spans("Profiling", TextStyle::NONE, 14);
        assert_eq!(text(&spans), "EXPERIMENTAL");
    }
}
