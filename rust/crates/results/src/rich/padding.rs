// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Space around a renderable (rich).

use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::renderable::Renderable;
use crate::rich::segment::Segment;
use crate::rich::style::StyleRef;

/// CSS-style padding `(top, right, bottom, left)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Edges {
    /// Lines above.
    pub top: i64,
    /// Cells to the right.
    pub right: i64,
    /// Lines below.
    pub bottom: i64,
    /// Cells to the left.
    pub left: i64,
}

impl Edges {
    /// All four edges.
    #[must_use]
    pub const fn new(top: i64, right: i64, bottom: i64, left: i64) -> Self {
        Self {
            top,
            right,
            bottom,
            left,
        }
    }

    /// `(vertical, horizontal)` shorthand.
    #[must_use]
    pub const fn symmetric(vertical: i64, horizontal: i64) -> Self {
        Self::new(vertical, horizontal, vertical, horizontal)
    }

    /// The same padding on every side.
    #[must_use]
    pub const fn all(pad: i64) -> Self {
        Self::new(pad, pad, pad, pad)
    }

    /// True when any edge is non-zero (Python `any(padding)`).
    #[must_use]
    pub fn any(&self) -> bool {
        self.top != 0 || self.right != 0 || self.bottom != 0 || self.left != 0
    }
}

/// Pad a renderable (`rich.padding.Padding`).
#[derive(Debug, Clone)]
pub struct Padding<R> {
    /// The padded renderable.
    pub renderable: R,
    /// The padding.
    pub pad: Edges,
    /// Style of the padding (default `"none"`).
    pub style: StyleRef,
    /// Expand to the available width (default true).
    pub expand: bool,
}

impl<R: Renderable> Padding<R> {
    /// Pad `renderable` with an unstyled, expanding padding.
    #[must_use]
    pub fn new(renderable: R, pad: Edges) -> Self {
        Self {
            renderable,
            pad,
            style: StyleRef::Name("none".to_string()),
            expand: true,
        }
    }

    /// An indent of `level` cells that does not expand (`Padding.indent`).
    #[must_use]
    pub fn indent(renderable: R, level: i64) -> Self {
        Self {
            expand: false,
            ..Self::new(renderable, Edges::new(0, 0, 0, level))
        }
    }
}

impl<R: Renderable> Renderable for Padding<R> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let style = console.get_style(&self.style)?;
        let Edges {
            top,
            right,
            bottom,
            left,
        } = self.pad;
        let width = if self.expand {
            options.max_width
        } else {
            (Measurement::get(console, options, &self.renderable)?.maximum + left + right)
                .min(options.max_width)
        };
        let mut render_options = options.update_width(width - left - right);
        if let Some(height) = render_options.height {
            render_options = render_options.update_height(height - top - bottom);
        }
        let lines =
            console.render_lines(&self.renderable, &render_options, Some(&style), true, false)?;
        let style = Some(style);
        let left_segment =
            (left != 0).then(|| Segment::styled(" ".repeat(left.max(0) as usize), style.clone()));
        let right_segments: Vec<Segment> = if right != 0 {
            vec![
                Segment::styled(" ".repeat(right.max(0) as usize), style.clone()),
                Segment::line(),
            ]
        } else {
            vec![Segment::line()]
        };
        let blank_line = Segment::styled(
            format!("{}\n", " ".repeat(width.max(0) as usize)),
            style.clone(),
        );
        let mut out: Vec<Segment> = Vec::new();
        for _ in 0..top.max(0) {
            out.push(blank_line.clone());
        }
        for line in lines {
            if let Some(left_segment) = &left_segment {
                out.push(left_segment.clone());
            }
            out.extend(line);
            out.extend(right_segments.iter().cloned());
        }
        for _ in 0..bottom.max(0) {
            out.push(blank_line.clone());
        }
        Ok(out)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        let max_width = options.max_width;
        let extra_width = self.pad.left + self.pad.right;
        if max_width - extra_width < 1 {
            return Ok(Some(Measurement::new(max_width, max_width)));
        }
        let measurement = Measurement::get(console, options, &self.renderable)?;
        Ok(Some(
            Measurement::new(
                measurement.minimum + extra_width,
                measurement.maximum + extra_width,
            )
            .with_maximum(max_width),
        ))
    }
}
