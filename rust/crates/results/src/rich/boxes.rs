// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Box-drawing character sets (rich).

use serde::{Deserialize, Serialize};

use crate::rich::console::ConsoleOptions;

/// A named `rich.box` constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BoxStyle {
    /// `box.ASCII`.
    Ascii,
    /// `box.ASCII2`.
    Ascii2,
    /// `box.ASCII_DOUBLE_HEAD`.
    AsciiDoubleHead,
    /// `box.SQUARE`.
    Square,
    /// `box.SQUARE_DOUBLE_HEAD`.
    SquareDoubleHead,
    /// `box.MINIMAL`.
    Minimal,
    /// `box.MINIMAL_HEAVY_HEAD`.
    MinimalHeavyHead,
    /// `box.MINIMAL_DOUBLE_HEAD`.
    MinimalDoubleHead,
    /// `box.SIMPLE`.
    Simple,
    /// `box.SIMPLE_HEAD`.
    SimpleHead,
    /// `box.SIMPLE_HEAVY`.
    SimpleHeavy,
    /// `box.HORIZONTALS`.
    Horizontals,
    /// `box.ROUNDED`.
    Rounded,
    /// `box.HEAVY`.
    Heavy,
    /// `box.HEAVY_EDGE`.
    HeavyEdge,
    /// `box.HEAVY_HEAD`.
    HeavyHead,
    /// `box.DOUBLE`.
    Double,
    /// `box.DOUBLE_EDGE`.
    DoubleEdge,
    /// `box.MARKDOWN`.
    Markdown,
}

impl BoxStyle {
    /// The eight 4-character rows: top, head, head_row, mid, row, foot_row,
    /// foot, bottom.
    fn rows(self) -> [&'static str; 8] {
        match self {
            Self::Ascii => [
                "+--+", "| ||", "|-+|", "| ||", "|-+|", "|-+|", "| ||", "+--+",
            ],
            Self::Ascii2 => [
                "+-++", "| ||", "+-++", "| ||", "+-++", "+-++", "| ||", "+-++",
            ],
            Self::AsciiDoubleHead => [
                "+-++", "| ||", "+=++", "| ||", "+-++", "+-++", "| ||", "+-++",
            ],
            Self::Square => [
                "┌─┬┐",
                "│ ││",
                "├─┼┤",
                "│ ││",
                "├─┼┤",
                "├─┼┤",
                "│ ││",
                "└─┴┘",
            ],
            Self::SquareDoubleHead => [
                "┌─┬┐",
                "│ ││",
                "╞═╪╡",
                "│ ││",
                "├─┼┤",
                "├─┼┤",
                "│ ││",
                "└─┴┘",
            ],
            Self::Minimal => [
                "  ╷ ",
                "  │ ",
                "╶─┼╴",
                "  │ ",
                "╶─┼╴",
                "╶─┼╴",
                "  │ ",
                "  ╵ ",
            ],
            Self::MinimalHeavyHead => [
                "  ╷ ",
                "  │ ",
                "╺━┿╸",
                "  │ ",
                "╶─┼╴",
                "╶─┼╴",
                "  │ ",
                "  ╵ ",
            ],
            Self::MinimalDoubleHead => [
                "  ╷ ", "  │ ", " ═╪ ", "  │ ", " ─┼ ", " ─┼ ", "  │ ", "  ╵ ",
            ],
            Self::Simple => [
                "    ", "    ", " ── ", "    ", "    ", " ── ", "    ", "    ",
            ],
            Self::SimpleHead => [
                "    ", "    ", " ── ", "    ", "    ", "    ", "    ", "    ",
            ],
            Self::SimpleHeavy => [
                "    ", "    ", " ━━ ", "    ", "    ", " ━━ ", "    ", "    ",
            ],
            Self::Horizontals => [
                " ── ", "    ", " ── ", "    ", " ── ", " ── ", "    ", " ── ",
            ],
            Self::Rounded => [
                "╭─┬╮",
                "│ ││",
                "├─┼┤",
                "│ ││",
                "├─┼┤",
                "├─┼┤",
                "│ ││",
                "╰─┴╯",
            ],
            Self::Heavy => [
                "┏━┳┓",
                "┃ ┃┃",
                "┣━╋┫",
                "┃ ┃┃",
                "┣━╋┫",
                "┣━╋┫",
                "┃ ┃┃",
                "┗━┻┛",
            ],
            Self::HeavyEdge => [
                "┏━┯┓",
                "┃ │┃",
                "┠─┼┨",
                "┃ │┃",
                "┠─┼┨",
                "┠─┼┨",
                "┃ │┃",
                "┗━┷┛",
            ],
            Self::HeavyHead => [
                "┏━┳┓",
                "┃ ┃┃",
                "┡━╇┩",
                "│ ││",
                "├─┼┤",
                "├─┼┤",
                "│ ││",
                "└─┴┘",
            ],
            Self::Double => [
                "╔═╦╗",
                "║ ║║",
                "╠═╬╣",
                "║ ║║",
                "╠═╬╣",
                "╠═╬╣",
                "║ ║║",
                "╚═╩╝",
            ],
            Self::DoubleEdge => [
                "╔═╤╗",
                "║ │║",
                "╟─┼╢",
                "║ │║",
                "╟─┼╢",
                "╟─┼╢",
                "║ │║",
                "╚═╧╝",
            ],
            Self::Markdown => [
                "    ", "| ||", "|-||", "| ||", "|-||", "|-||", "| ||", "    ",
            ],
        }
    }

    fn is_ascii(self) -> bool {
        matches!(
            self,
            Self::Ascii | Self::Ascii2 | Self::AsciiDoubleHead | Self::Markdown
        )
    }

    /// The character set for this box.
    #[must_use]
    pub fn chars(self) -> BoxChars {
        BoxChars::from_style(self)
    }
}

/// The resolved characters of a box (`rich.box.Box`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoxChars {
    style: BoxStyle,
    rows: [[char; 4]; 8],
}

/// Which separator row to draw (`Box.get_row` level).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowLevel {
    /// Below the header.
    Head,
    /// Between body rows.
    Row,
    /// Above the footer.
    Foot,
    /// A blank `leading` row.
    Mid,
}

impl BoxChars {
    fn from_style(style: BoxStyle) -> Self {
        let mut rows = [[' '; 4]; 8];
        for (row, source) in rows.iter_mut().zip(style.rows()) {
            for (slot, character) in row.iter_mut().zip(source.chars()) {
                *slot = character;
            }
        }
        Self { style, rows }
    }

    /// The named constant these characters came from.
    #[must_use]
    pub fn style(&self) -> BoxStyle {
        self.style
    }

    /// Substitute a box that cannot be displayed (`Box.substitute`): ASCII
    /// for non-UTF consoles. (The legacy-Windows raster-font substitution
    /// never applies: consoles here are never legacy Windows.)
    #[must_use]
    pub fn substitute(self, options: &ConsoleOptions) -> Self {
        if options.ascii_only && !self.style.is_ascii() {
            return BoxStyle::Ascii.chars();
        }
        self
    }

    /// The equivalent box without header-specific characters
    /// (`Box.get_plain_headed_box`).
    #[must_use]
    pub fn plain_headed(self) -> Self {
        match self.style {
            BoxStyle::HeavyHead | BoxStyle::SquareDoubleHead => BoxStyle::Square.chars(),
            BoxStyle::MinimalDoubleHead | BoxStyle::MinimalHeavyHead => BoxStyle::Minimal.chars(),
            BoxStyle::AsciiDoubleHead => BoxStyle::Ascii2.chars(),
            _ => self,
        }
    }

    pub(crate) fn top_left(&self) -> char {
        self.rows[0][0]
    }
    pub(crate) fn top(&self) -> char {
        self.rows[0][1]
    }
    pub(crate) fn top_right(&self) -> char {
        self.rows[0][3]
    }
    pub(crate) fn head_left(&self) -> char {
        self.rows[1][0]
    }
    pub(crate) fn head_vertical(&self) -> char {
        self.rows[1][2]
    }
    pub(crate) fn head_right(&self) -> char {
        self.rows[1][3]
    }
    pub(crate) fn mid_left(&self) -> char {
        self.rows[3][0]
    }
    pub(crate) fn mid_vertical(&self) -> char {
        self.rows[3][2]
    }
    pub(crate) fn mid_right(&self) -> char {
        self.rows[3][3]
    }
    pub(crate) fn foot_left(&self) -> char {
        self.rows[6][0]
    }
    pub(crate) fn foot_vertical(&self) -> char {
        self.rows[6][2]
    }
    pub(crate) fn foot_right(&self) -> char {
        self.rows[6][3]
    }
    pub(crate) fn bottom_left(&self) -> char {
        self.rows[7][0]
    }
    pub(crate) fn bottom(&self) -> char {
        self.rows[7][1]
    }
    pub(crate) fn bottom_right(&self) -> char {
        self.rows[7][3]
    }

    fn edge_line(left: char, fill: char, divider: char, right: char, widths: &[i64]) -> String {
        let mut out = String::new();
        out.push(left);
        for (index, width) in widths.iter().enumerate() {
            out.extend(std::iter::repeat_n(fill, (*width).max(0) as usize));
            if index + 1 != widths.len() {
                out.push(divider);
            }
        }
        out.push(right);
        out
    }

    /// The top edge (`Box.get_top`).
    #[must_use]
    pub fn top_line(&self, widths: &[i64]) -> String {
        let [left, fill, divider, right] = self.rows[0];
        Self::edge_line(left, fill, divider, right, widths)
    }

    /// The bottom edge (`Box.get_bottom`).
    #[must_use]
    pub fn bottom_line(&self, widths: &[i64]) -> String {
        let [left, fill, divider, right] = self.rows[7];
        Self::edge_line(left, fill, divider, right, widths)
    }

    /// A separator row (`Box.get_row`).
    #[must_use]
    pub fn row_line(&self, widths: &[i64], level: RowLevel, edge: bool) -> String {
        let [left, horizontal, cross, right] = match level {
            RowLevel::Head => self.rows[2],
            RowLevel::Row => self.rows[4],
            RowLevel::Foot => self.rows[5],
            RowLevel::Mid => [self.rows[3][0], ' ', self.rows[3][2], self.rows[3][3]],
        };
        let mut out = String::new();
        if edge {
            out.push(left);
        }
        for (index, width) in widths.iter().enumerate() {
            out.extend(std::iter::repeat_n(horizontal, (*width).max(0) as usize));
            if index + 1 != widths.len() {
                out.push(cross);
            }
        }
        if edge {
            out.push(right);
        }
        out
    }
}
