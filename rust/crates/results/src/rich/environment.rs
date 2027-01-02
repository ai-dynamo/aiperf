// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How a default `rich.console.Console()` sees its environment
//! (`rich` `Console.__init__`, `is_terminal`, `is_dumb_terminal`, `size`,
//! `_detect_color_system`, `no_color`).
//!
//! Detection is a pure function of injected [`ConsoleEnvironment`] facts; the
//! caller probes file descriptors and the process environment.

use crate::rich::color::ColorSystem;

/// Terminal width when nothing reports one (`rich.console.Console.size`).
const FALLBACK_WIDTH: usize = 80;

/// Facts a default `Console()` reads at construction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsoleEnvironment {
    /// `isatty()` of the console's output file.
    pub output_is_tty: bool,
    /// Width of the first of stdin/stdout/stderr that reports a terminal
    /// size (`os.get_terminal_size`); `None` when none does.
    pub terminal_width: Option<usize>,
    /// `COLUMNS`.
    pub columns: Option<String>,
    /// `LINES`.
    pub lines: Option<String>,
    /// `TERM`.
    pub term: Option<String>,
    /// `COLORTERM`.
    pub colorterm: Option<String>,
    /// `NO_COLOR`.
    pub no_color: Option<String>,
    /// `FORCE_COLOR`.
    pub force_color: Option<String>,
    /// `TTY_COMPATIBLE`.
    pub tty_compatible: Option<String>,
}

impl ConsoleEnvironment {
    /// Read the variables from the process environment; the caller supplies
    /// the descriptor facts.
    #[must_use]
    pub fn from_process(output_is_tty: bool, terminal_width: Option<usize>) -> Self {
        let var = |name: &str| std::env::var(name).ok();
        Self {
            output_is_tty,
            terminal_width,
            columns: var("COLUMNS"),
            lines: var("LINES"),
            term: var("TERM"),
            colorterm: var("COLORTERM"),
            no_color: var("NO_COLOR"),
            force_color: var("FORCE_COLOR"),
            tty_compatible: var("TTY_COMPATIBLE"),
        }
    }

    /// `Console.is_terminal`.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        match self.tty_compatible.as_deref() {
            Some("0") => return false,
            Some("1") => return true,
            _ => {}
        }
        if let Some(force) = &self.force_color {
            return !force.is_empty();
        }
        self.output_is_tty
    }

    /// `Console.is_dumb_terminal`.
    #[must_use]
    pub fn is_dumb_terminal(&self) -> bool {
        let term = self.term.as_deref().unwrap_or("").to_lowercase();
        self.is_terminal() && matches!(term.as_str(), "dumb" | "unknown")
    }

    /// `Console.width`: all-digit `COLUMNS` and `LINES` pin the size at
    /// construction; otherwise a dumb terminal is 80 columns, then `COLUMNS`,
    /// then the probed terminal width, then 80.
    #[must_use]
    pub fn width(&self) -> usize {
        let columns = pinned_dimension(self.columns.as_deref());
        if let Some(columns) = columns
            && pinned_dimension(self.lines.as_deref()).is_some()
        {
            return columns;
        }
        if self.is_dumb_terminal() {
            return FALLBACK_WIDTH;
        }
        if let Some(columns) = columns {
            return columns;
        }
        self.terminal_width
            .filter(|width| *width > 0)
            .unwrap_or(FALLBACK_WIDTH)
    }

    /// `Console._detect_color_system` (non-Windows, non-Jupyter).
    #[must_use]
    pub fn color_system(&self) -> Option<ColorSystem> {
        if !self.is_terminal() || self.is_dumb_terminal() {
            return None;
        }
        let colorterm = self
            .colorterm
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_lowercase();
        if matches!(colorterm.as_str(), "truecolor" | "24bit") {
            return Some(ColorSystem::TrueColor);
        }
        let term = self.term.as_deref().unwrap_or("").trim().to_lowercase();
        let colors = term
            .rsplit_once('-')
            .map_or(term.as_str(), |(_, tail)| tail);
        Some(match colors {
            "kitty" | "256color" => ColorSystem::EightBit,
            _ => ColorSystem::Standard,
        })
    }

    /// `Console.no_color`: a non-empty `NO_COLOR` strips colors (not
    /// attributes) from rendered segments.
    #[must_use]
    pub fn no_color(&self) -> bool {
        self.no_color
            .as_deref()
            .is_some_and(|value| !value.is_empty())
    }
}

/// An environment dimension rich accepts (`value.isdigit()`, then `int()`).
fn pinned_dimension(value: Option<&str>) -> Option<usize> {
    value
        .filter(|value| is_py_digit_string(value))
        .and_then(|value| value.parse::<usize>().ok())
}

/// A non-empty run of ASCII digits. Python's `str.isdigit` and `int()` also
/// accept wider Unicode digits, but a terminal only ever sets ASCII ones.
fn is_py_digit_string(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tty() -> ConsoleEnvironment {
        ConsoleEnvironment {
            output_is_tty: true,
            terminal_width: Some(132),
            term: Some("xterm-256color".to_owned()),
            ..ConsoleEnvironment::default()
        }
    }

    #[test]
    fn terminal_detection_follows_rich_precedence() {
        let mut env = tty();
        assert!(env.is_terminal());
        env.force_color = Some(String::new());
        assert!(
            !env.is_terminal(),
            "empty FORCE_COLOR disables the terminal"
        );
        env.tty_compatible = Some("1".to_owned());
        assert!(env.is_terminal(), "TTY_COMPATIBLE wins over FORCE_COLOR");
        env.tty_compatible = Some("0".to_owned());
        assert!(!env.is_terminal());

        let piped = ConsoleEnvironment {
            force_color: Some("1".to_owned()),
            ..ConsoleEnvironment::default()
        };
        assert!(piped.is_terminal(), "FORCE_COLOR forces a piped console");
    }

    #[test]
    fn width_prefers_columns_then_dumb_then_probe() {
        let mut env = tty();
        assert_eq!(env.width(), 132);
        env.columns = Some("200".to_owned());
        assert_eq!(env.width(), 200);
        env.columns = Some("2O0".to_owned());
        assert_eq!(env.width(), 132, "non-digit COLUMNS is ignored");
        env.columns = Some("200".to_owned());
        env.term = Some("dumb".to_owned());
        assert_eq!(env.width(), 80, "a dumb terminal ignores COLUMNS alone");
        env.lines = Some("50".to_owned());
        assert_eq!(env.width(), 200, "COLUMNS and LINES pin the size first");
        env.lines = None;
        env.columns = None;
        env.terminal_width = None;
        env.term = None;
        assert_eq!(env.width(), 80);
    }

    #[test]
    fn color_system_detection() {
        let mut env = tty();
        assert_eq!(env.color_system(), Some(ColorSystem::EightBit));
        env.term = Some("xterm".to_owned());
        assert_eq!(env.color_system(), Some(ColorSystem::Standard));
        env.term = Some("xterm-kitty".to_owned());
        assert_eq!(env.color_system(), Some(ColorSystem::EightBit));
        env.colorterm = Some(" TrueColor ".to_owned());
        assert_eq!(env.color_system(), Some(ColorSystem::TrueColor));
        env.term = Some("unknown".to_owned());
        assert_eq!(env.color_system(), None, "dumb terminals have no colors");
        env.term = Some("xterm".to_owned());
        env.output_is_tty = false;
        assert_eq!(env.color_system(), None);
    }

    #[test]
    fn no_color_requires_a_value() {
        let mut env = tty();
        assert!(!env.no_color());
        env.no_color = Some(String::new());
        assert!(!env.no_color());
        env.no_color = Some("1".to_owned());
        assert!(env.no_color());
    }
}
