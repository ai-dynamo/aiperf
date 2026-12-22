// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Horizontal alignment and width constraint. `Console.print(justify=left|center|right)`
//! wraps each renderable in [`Align`].

use serde::{Deserialize, Serialize};

use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::renderable::Renderable;
use crate::rich::segment::{Segment, set_shape, shape, split_lines};

/// Horizontal alignment (`AlignMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlignMethod {
    /// Left.
    Left,
    /// Center.
    Center,
    /// Right.
    Right,
}

/// Vertical alignment (`VerticalAlignMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerticalAlign {
    /// Top.
    Top,
    /// Middle.
    Middle,
    /// Bottom.
    Bottom,
}

/// Align a renderable within the available width (`rich.align.Align`,
/// without vertical alignment).
#[derive(Debug, Clone)]
pub struct Align<R> {
    renderable: R,
    align: AlignMethod,
}

impl<R: Renderable> Align<R> {
    /// Align `renderable` with padding on.
    #[must_use]
    pub fn new(renderable: R, align: AlignMethod) -> Self {
        Self { renderable, align }
    }
}

impl<R: Renderable> Renderable for Align<R> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        // Clamp the child to its *measured* width before rendering. Without this
        // the child expands to the full `options.max_width` and justification
        // positions nothing — the padding branch below would then always see
        // `excess_space <= 0`. The measured clamp is the live default and must
        // stay.
        let measured = console.measure(&self.renderable, options)?.maximum;
        let constrained = Constrain {
            renderable: &self.renderable,
            width: Some(measured),
        };
        let rendered = console.render(&constrained, &options.reset_height())?;
        let lines = split_lines(rendered);
        let (width, height) = shape(&lines);
        let lines = set_shape(&lines, width as i64, Some(height), None);
        let excess_space = options.max_width - width as i64;
        let mut out: Vec<Segment> = Vec::new();
        if excess_space <= 0 {
            for line in lines {
                out.extend(line);
                out.push(Segment::line());
            }
        } else {
            match self.align {
                AlignMethod::Left => {
                    for line in lines {
                        out.extend(line);
                        out.push(Segment::styled(" ".repeat(excess_space as usize), None));
                        out.push(Segment::line());
                    }
                }
                AlignMethod::Center => {
                    let left = excess_space / 2;
                    for line in lines {
                        if left != 0 {
                            out.push(Segment::styled(" ".repeat(left as usize), None));
                        }
                        out.extend(line);
                        if excess_space - left != 0 {
                            out.push(Segment::styled(
                                " ".repeat((excess_space - left) as usize),
                                None,
                            ));
                        }
                        out.push(Segment::line());
                    }
                }
                AlignMethod::Right => {
                    for line in lines {
                        out.push(Segment::styled(" ".repeat(excess_space as usize), None));
                        out.extend(line);
                        out.push(Segment::line());
                    }
                }
            }
        }
        Ok(out)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        Ok(Some(Measurement::get(console, options, &self.renderable)?))
    }
}

/// Constrain a renderable to at most `width` cells (`rich.constrain.Constrain`).
///
/// Its only caller is [`Align::render`], which is reachable through
/// `Console::print(justify = ...)` — a public, deserializable field of the
/// `aiperf.console-document/1` DTO. It is not dead code.
pub(crate) struct Constrain<R> {
    renderable: R,
    width: Option<i64>,
}

impl<R: Renderable> Renderable for Constrain<R> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        match self.width {
            None => console.render(&self.renderable, &options.reset_height()),
            Some(width) => {
                let child_options = options.update_width(width.min(options.max_width));
                console.render(&self.renderable, &child_options)
            }
        }
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        let options = match self.width {
            Some(width) => options.update_width(width),
            None => options.clone(),
        };
        Ok(Some(Measurement::get(console, &options, &self.renderable)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rich::console::{ConsoleConfig, Encoder};
    use crate::rich::panel::Panel;
    use crate::rich::text::Text;

    /// Render `align` on a fresh width-`width` console and return the plain
    /// export, matching the reference style used elsewhere in this crate
    /// (`Console(width=...)` + `export_text(styles=False)`).
    fn plain<R: Renderable>(align: &Align<R>, width: usize) -> String {
        let console = Console::new(ConsoleConfig::new(width));
        let options = console.options();
        let segments = align.render(&console, &options).expect("render");
        crate::rich::console::PlainTextEncoder.encode(&segments)
    }

    /// The child is clamped to its **measured** width before rendering, so the
    /// alignment has slack to position it.
    ///
    /// Regression cover for the `justify` path. `Console::print(justify = ...)`
    /// is public and deserializable through the `aiperf.console-document/1`
    /// DTO, but no committed golden authors a non-null print-level `justify`,
    /// so the byte-exact goldens do not reach this code. Without the clamp the
    /// child expands to the full console width, `excess_space` collapses to
    /// `<= 0`, and the padding branch below never runs — content ends up
    /// flush-left and full-bleed instead of centered.
    #[test]
    fn justify_clamps_the_child_to_its_measured_width() {
        let align = Align::new(Panel::new(Box::new(Text::new("hi"))), AlignMethod::Center);
        let out = plain(&align, 11);
        let first = out.lines().next().expect("a first line");

        assert!(
            first.starts_with(' '),
            "a centered child must be positioned by alignment, not flush-left: {first:?}"
        );
        assert!(
            !first.starts_with('╭'),
            "the panel must not expand to the full console width: {first:?}"
        );
    }

    /// The clamp is the measured width, so a right-aligned child ends at the
    /// console edge rather than filling it.
    #[test]
    fn right_justify_keeps_the_child_at_its_measured_width() {
        let align = Align::new(Panel::new(Box::new(Text::new("hi"))), AlignMethod::Right);
        let out = plain(&align, 11);
        let first = out.lines().next().expect("a first line");

        assert!(
            !first.starts_with('╭'),
            "a right-aligned child is padded on the left, not expanded: {first:?}"
        );
    }
}
