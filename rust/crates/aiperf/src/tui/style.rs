// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Colors and text styles resolved exactly as the oracle's Textual app paints them.
//!
//! Textual resolves Rich named colors through its MONOKAI ANSI theme and folds the
//! `dim` attribute into the foreground by blending it toward the widget background
//! (textual's `dim_color`, factor 0.66, truncating). Every color here is
//! therefore an explicit RGB triple; nothing relies on the terminal palette.

use ratatui::style::{Color, Modifier, Style};

/// An RGB color.
pub type Rgb = (u8, u8, u8);

/// Screen and panel background (`$background` / `$surface`).
pub const BACKGROUND: Rgb = (0x1a, 0x1a, 0x1a);
/// Header, footer, table header, and scrollbar track (`$panel`).
pub const PANEL: Rgb = (0x25, 0x25, 0x25);
/// Default widget text (`$foreground`).
pub const FOREGROUND: Rgb = (0xe8, 0xe8, 0xe8);
/// Log viewer text (`$text`).
pub const LOG_TEXT: Rgb = (0xe1, 0xe1, 0xe1);
/// Borders, panel titles, and header text (`$primary` after Textual's color math).
pub const PRIMARY: Rgb = (0x75, 0xb9, 0x00);
/// Footer key labels (`footer-key-foreground` theme variable, used verbatim).
pub const FOOTER_KEY: Rgb = (0x76, 0xb9, 0x00);
/// `$warning` as painted on the dark surface.
pub const WARNING: Rgb = (0xfe, 0xa5, 0x00);
/// `$error` as painted on the dark surface.
pub const ERROR: Rgb = (0xfe, 0x44, 0x44);
/// `$text-muted` (idle worker count).
pub const TEXT_MUTED: Rgb = (0xa3, 0xa3, 0xa3);
/// `$surface-darken-1` (stale worker count).
pub const SURFACE_DARKEN: Rgb = (0x06, 0x06, 0x06);
/// DataTable even (zebra) row background.
pub const ZEBRA_EVEN: Rgb = (0x12, 0x12, 0x12);
/// DataTable area right of the last column on even rows.
pub const ZEBRA_EVEN_FILL: Rgb = (0x14, 0x14, 0x14);
/// DataTable area right of the last column on the header row.
pub const HEADER_FILL: Rgb = (0x22, 0x22, 0x22);
/// GPU block title background (`$boost`).
pub const BOOST: Rgb = (0x22, 0x22, 0x22);
/// Toast background (`$panel-lighten-1`).
pub const TOAST_BG: Rgb = (0x35, 0x35, 0x35);
/// Information toast title (`$text-success`).
pub const TOAST_INFO_TITLE: Rgb = (0xa4, 0xd0, 0x56);
/// Warning toast title (`$text-warning`).
pub const TOAST_WARNING_TITLE: Rgb = (0xff, 0xc3, 0x56);
/// Healthy worker status (`bold #6fbc76`).
pub const WORKER_HEALTHY: Rgb = (0x6f, 0xbc, 0x76);
/// Rich `bar.complete` (`rgb(249,38,114)`).
pub const BAR_COMPLETE: Rgb = (0xf9, 0x26, 0x72);
/// Rich `bar.finished` (`rgb(114,156,31)`).
pub const BAR_FINISHED: Rgb = (0x72, 0x9c, 0x1f);
/// Rich `bar.back` (`grey23`).
pub const BAR_BACK: Rgb = (0x3a, 0x3a, 0x3a);

/// Textual's `DIM_FACTOR`.
const DIM_FACTOR: f64 = 0.66;

/// A Rich ANSI color name resolved through Textual's MONOKAI theme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ansi {
    /// `black`.
    Black,
    /// `red`.
    Red,
    /// `green`.
    Green,
    /// `yellow`.
    Yellow,
    /// `blue`.
    Blue,
    /// `magenta`.
    Magenta,
    /// `cyan`.
    Cyan,
    /// `white`.
    White,
    /// `bright_green`.
    BrightGreen,
    /// `bright_red`.
    BrightRed,
    /// `bright_yellow`.
    BrightYellow,
    /// `bright_blue`.
    BrightBlue,
    /// `bright_magenta`.
    BrightMagenta,
}

impl Ansi {
    /// The MONOKAI RGB value (textual's ANSI theme).
    #[must_use]
    pub const fn rgb(self) -> Rgb {
        match self {
            Self::Black => (26, 26, 26),
            Self::Red | Self::Magenta | Self::BrightRed | Self::BrightMagenta => (244, 0, 95),
            Self::Green | Self::BrightGreen => (152, 224, 36),
            Self::Yellow => (253, 151, 31),
            Self::Blue | Self::BrightBlue => (157, 101, 255),
            Self::Cyan => (88, 209, 235),
            Self::White => (196, 197, 181),
            Self::BrightYellow => (224, 213, 97),
        }
    }
}

/// Blend `color` toward `background` the way Textual renders `dim`.
#[must_use]
pub fn dim(color: Rgb, background: Rgb) -> Rgb {
    // Rich `Color.from_rgb` truncates the float channels.
    let blend = |bg: u8, fg: u8| -> u8 {
        (f64::from(bg) + (f64::from(fg) - f64::from(bg)) * DIM_FACTOR) as u8
    };
    (
        blend(background.0, color.0),
        blend(background.1, color.1),
        blend(background.2, color.2),
    )
}

/// A partially specified text style; unset fields inherit when combined.
///
/// Mirrors Rich `Style` addition: a later style's explicitly set fields win,
/// including explicit `false` (e.g. `repr.str` sets `italic=False`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextStyle {
    /// Foreground; `None` inherits.
    pub fg: Option<Rgb>,
    /// Background; `None` inherits.
    pub bg: Option<Rgb>,
    /// Bold.
    pub bold: Option<bool>,
    /// Italic.
    pub italic: Option<bool>,
    /// Underline.
    pub underline: Option<bool>,
    /// Reverse video.
    pub reverse: Option<bool>,
    /// Dim: resolved against the widget background when painted.
    pub dim: Option<bool>,
}

impl TextStyle {
    /// An empty style.
    pub const NONE: Self = Self {
        fg: None,
        bg: None,
        bold: None,
        italic: None,
        underline: None,
        reverse: None,
        dim: None,
    };

    /// Foreground only.
    #[must_use]
    pub const fn fg(color: Rgb) -> Self {
        Self {
            fg: Some(color),
            ..Self::NONE
        }
    }

    /// Set bold.
    #[must_use]
    pub const fn bold(mut self) -> Self {
        self.bold = Some(true);
        self
    }

    /// Set italic.
    #[must_use]
    pub const fn italic(mut self) -> Self {
        self.italic = Some(true);
        self
    }

    /// Set dim.
    #[must_use]
    pub const fn dimmed(mut self) -> Self {
        self.dim = Some(true);
        self
    }

    /// Set background.
    #[must_use]
    pub const fn on(mut self, bg: Rgb) -> Self {
        self.bg = Some(bg);
        self
    }

    /// Rich style addition: `other`'s set fields override `self`.
    #[must_use]
    pub fn patch(self, other: Self) -> Self {
        Self {
            fg: other.fg.or(self.fg),
            bg: other.bg.or(self.bg),
            bold: other.bold.or(self.bold),
            italic: other.italic.or(self.italic),
            underline: other.underline.or(self.underline),
            reverse: other.reverse.or(self.reverse),
            dim: other.dim.or(self.dim),
        }
    }

    /// Paint into a terminal cell style, resolving `dim` against `dim_base`.
    ///
    /// `default_fg` is used when no foreground is set; `None` leaves the terminal default.
    #[must_use]
    pub fn paint(self, default_fg: Option<Rgb>, bg: Rgb, dim_base: Rgb) -> Style {
        let mut fg = self.fg.or(default_fg);
        if self.dim == Some(true) {
            fg = fg.map(|c| dim(c, dim_base));
        }
        let mut style = Style::default()
            .fg(fg.map_or(Color::Reset, rgb))
            .bg(rgb(self.bg.unwrap_or(bg)));
        let mut add = Modifier::empty();
        if self.bold == Some(true) {
            add |= Modifier::BOLD;
        }
        if self.italic == Some(true) {
            add |= Modifier::ITALIC;
        }
        if self.underline == Some(true) {
            add |= Modifier::UNDERLINED;
        }
        if self.reverse == Some(true) {
            add |= Modifier::REVERSED;
        }
        style = style.add_modifier(add);
        style
    }
}

/// Convert an RGB triple to a ratatui color.
#[must_use]
pub const fn rgb(c: Rgb) -> Color {
    Color::Rgb(c.0, c.1, c.2)
}

/// Parse the small Rich style vocabulary the oracle dashboard uses
/// (`"bold cyan"`, `"dim italic"`, `"bold #6fbc76"`, `"log.time"`, ...).
#[must_use]
pub fn rich(spec: &str) -> TextStyle {
    let mut style = match spec {
        "log.time" => return TextStyle::fg(Ansi::Cyan.rgb()).dimmed(),
        _ => TextStyle::NONE,
    };
    for word in spec.split_whitespace() {
        match word {
            "bold" => style.bold = Some(true),
            "italic" => style.italic = Some(true),
            "dim" => style.dim = Some(true),
            "underline" => style.underline = Some(true),
            "reverse" => style.reverse = Some(true),
            other => {
                if let Some(color) = named_color(other) {
                    style.fg = Some(color);
                }
            }
        }
    }
    style
}

fn named_color(name: &str) -> Option<Rgb> {
    let ansi = match name {
        "black" => Ansi::Black,
        "red" => Ansi::Red,
        "green" => Ansi::Green,
        "yellow" => Ansi::Yellow,
        "blue" => Ansi::Blue,
        "magenta" => Ansi::Magenta,
        "cyan" => Ansi::Cyan,
        "white" => Ansi::White,
        "bright_green" => Ansi::BrightGreen,
        "bright_red" => Ansi::BrightRed,
        "bright_yellow" => Ansi::BrightYellow,
        "bright_blue" => Ansi::BrightBlue,
        "bright_magenta" => Ansi::BrightMagenta,
        hex if hex.len() == 7 && hex.starts_with('#') => {
            let v = u32::from_str_radix(&hex[1..], 16).ok()?;
            return Some(((v >> 16) as u8, (v >> 8) as u8, v as u8));
        }
        _ => return None,
    };
    Some(ansi.rgb())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dim_matches_oracle_rendered_colors() {
        // Captured oracle cells: log.time, dim white (stale), dim default (N/A).
        assert_eq!(dim(Ansi::Cyan.rgb(), BACKGROUND), (0x42, 0x92, 0xa3));
        assert_eq!(dim(Ansi::White.rgb(), BACKGROUND), (0x8a, 0x8a, 0x80));
        assert_eq!(dim(FOREGROUND, BACKGROUND), (0xa1, 0xa1, 0xa1));
        assert_eq!(dim(LOG_TEXT, BACKGROUND), (0x9d, 0x9d, 0x9d));
    }

    #[test]
    fn later_style_fields_override_including_explicit_false() {
        let italic = TextStyle::fg(Ansi::Magenta.rgb()).italic();
        let mut not_italic = TextStyle::fg(Ansi::Green.rgb());
        not_italic.italic = Some(false);
        let combined = italic.patch(not_italic);
        assert_eq!(combined.fg, Some(Ansi::Green.rgb()));
        assert_eq!(combined.italic, Some(false));
    }
}
