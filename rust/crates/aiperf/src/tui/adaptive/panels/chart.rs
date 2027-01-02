// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement Intervals: one point per window on a shared elapsed-time axis —
//! the control value above, the selected SLA's observed value against its
//! threshold below — each colored by the window's verdict.

use std::collections::VecDeque;

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::verdict_color;
use crate::tui::adaptive::model::{MeasurementWindow, Verdict};
use crate::tui::adaptive::{AdaptiveContext, AdaptivePanel};
use crate::tui::style::{Ansi, BACKGROUND, TEXT_MUTED, TextStyle, WARNING};
use crate::tui::text::{Painter, Span, spans_width};
use crate::tui::widgets::plot::{Axis, Mark, Series, plot};

/// Measurement Intervals panel state: the plot inputs, rebuilt only when a
/// window arrives or the selected SLA changes (frames repeat at 10 FPS over
/// up to 8192 windows).
#[derive(Debug, Default)]
pub struct ChartPanel {
    cache: Option<(PlotKey, Plots)>,
}

/// What the plot inputs depend on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlotKey {
    phase: u64,
    windows: usize,
    dropped: usize,
    last_iteration: u64,
    sla: usize,
}

/// Axes and series for both plots.
#[derive(Debug)]
struct Plots {
    x_axis: Axis,
    control_axis: Axis,
    control: Vec<Series>,
    sla: Option<(Axis, Vec<Series>)>,
}

/// Build both plots' axes and series from `cx`'s windows.
fn plots(cx: &AdaptiveContext<'_>) -> Plots {
    let windows = &cx.phase.windows;
    let (x_min, x_max) = range(windows.iter().map(|w| w.elapsed_s));
    // Start the time axis at zero so early windows keep their place.
    let x_axis = Axis {
        title: "Elapsed (s)".to_owned(),
        min: x_min.min(0.0),
        max: x_max,
    };
    let variable = windows
        .back()
        .map_or("control", |w| w.control_variable.as_str());
    let (c_min, c_max) = range(windows.iter().map(|w| w.control_value));
    // Each window holds its control value for its whole span: draw a
    // staircase, then the verdict blocks at each window's end.
    let mut control = window_series(windows, |w| Some(w.control_value));
    control[0].points = windows
        .iter()
        .flat_map(|w| {
            let start = (w.elapsed_s - w.duration_s).max(0.0);
            [(start, w.control_value), (w.elapsed_s, w.control_value)]
        })
        .collect();
    let control_axis = Axis {
        title: variable.to_owned(),
        min: c_min.min(0.0),
        max: c_max,
    };
    let sla = cx.selected_sla().map(|sla| {
        let index = cx.sla_index();
        let observed = |w: &MeasurementWindow| w.slas.get(index).and_then(|s| s.observed);
        let (o_min, o_max) = range(windows.iter().filter_map(observed).chain([sla.threshold]));
        let mut series = window_series(windows, observed);
        series.push(Series {
            points: vec![(x_axis.min, sla.threshold), (x_axis.max, sla.threshold)],
            color: WARNING,
            mark: Mark::Line,
            priority: 0,
        });
        let axis = Axis {
            title: sla.label(),
            min: o_min.min(0.0),
            max: o_max,
        };
        (axis, series)
    });
    Plots {
        x_axis,
        control_axis,
        control,
        sla,
    }
}

/// The line through every window plus one verdict-colored block per window.
fn window_series(
    windows: &VecDeque<MeasurementWindow>,
    y: impl Fn(&MeasurementWindow) -> Option<f64>,
) -> Vec<Series> {
    let points = |verdict: Option<Verdict>| {
        windows
            .iter()
            .filter(|w| verdict.is_none_or(|v| w.verdict == v))
            .filter_map(|w| Some((w.elapsed_s, y(w)?)))
            .collect::<Vec<_>>()
    };
    let mut series = vec![Series {
        points: points(None),
        color: TEXT_MUTED,
        mark: Mark::Line,
        priority: 1,
    }];
    for (priority, verdict) in [
        (2, Verdict::Inconclusive),
        (3, Verdict::Pass),
        (4, Verdict::Fail),
    ] {
        series.push(Series {
            points: points(Some(verdict)),
            color: verdict_color(verdict),
            mark: Mark::Block,
            priority,
        });
    }
    series
}

fn range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    })
}

impl AdaptivePanel for ChartPanel {
    fn title(&self, _cx: &AdaptiveContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Measurement Intervals")
    }

    fn render(&mut self, cx: &AdaptiveContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let windows = &cx.phase.windows;
        if windows.is_empty() || inner.height < 14 {
            return;
        }
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        let key = PlotKey {
            phase: cx.phase.id,
            windows: windows.len(),
            dropped: cx.phase.dropped,
            last_iteration: windows.back().map_or(0, |w| w.iteration),
            sla: cx.sla_index(),
        };
        if self.cache.as_ref().is_none_or(|(cached, _)| *cached != key) {
            self.cache = Some((key, plots(cx)));
        }
        let Some((_, plots)) = &self.cache else {
            return;
        };
        let top_h = area.height / 2;
        let top = Rect::new(area.x, area.y, area.width, top_h);
        let bottom = Rect::new(area.x, area.y + top_h, area.width, area.height - top_h);
        plot(
            p,
            top,
            &plots.x_axis,
            &plots.control_axis,
            &plots.control,
            &[],
        );
        let Some((sla_axis, sla_series)) = &plots.sla else {
            return;
        };
        plot(p, bottom, &plots.x_axis, sla_axis, sla_series, &[]);
        let legend = [
            Span::new("■", TextStyle::fg(Ansi::Green.rgb())),
            Span::new(" pass  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("■", TextStyle::fg(Ansi::Red.rgb())),
            Span::new(" fail  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("■", TextStyle::fg(Ansi::Yellow.rgb())),
            Span::new(" inconclusive  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("━", TextStyle::fg(WARNING)),
            Span::new(" threshold", TextStyle::fg(TEXT_MUTED)),
        ];
        let w = u16::try_from(spans_width(&legend)).unwrap_or(u16::MAX);
        if w + 24 <= area.width {
            p.spans(
                area.right() - w,
                area.y,
                &legend,
                None,
                BACKGROUND,
                BACKGROUND,
            );
        }
    }
}
