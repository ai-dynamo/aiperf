// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The oracle's TTY log line: `CustomRichHandler.render` and `emit`,
//! rendered with [`aiperf_results::rich`].
//!
//! A styled `log.time` timestamp, the level padded to eight columns in its
//! `_LOG_LEVEL_STYLES` style, the message (cut to `MAX_MESSAGE_LENGTH`
//! characters) through the `ReprHighlighter`, and a dim italic
//! `(file:line)` suffix, wrapped by hand at character granularity to
//! `max(console_width - 2, 40)` with continuation lines indented under the
//! message only on consoles at least 90 columns wide. The assembled text is
//! `no_wrap` and printed with `soft_wrap=False` on the process's default
//! `Console()`, whose width, color system, and `NO_COLOR` come from
//! [`ConsoleEnvironment`].

use aiperf_results::rich::console::{AnsiEncoder, Console, ConsoleConfig, PrintOptions};
use aiperf_results::rich::environment::ConsoleEnvironment;
use aiperf_results::rich::highlighter::{Highlighter as _, ReprHighlighter};
use aiperf_results::rich::renderable::Renderable;
use aiperf_results::rich::text::{Text, TextPart};

use super::format::ConsoleLine;

/// `CustomRichHandler.MAX_MESSAGE_LENGTH`, in characters.
const MAX_MESSAGE_LENGTH: usize = 2000;
/// The narrowest wrap target (`max(console_width - 2, 40)`).
const MIN_TARGET_WIDTH: usize = 40;
/// Columns kept free at the right edge.
const RIGHT_MARGIN: usize = 2;
/// Continuation lines are indented under the message from this width on.
const INDENT_MIN_CONSOLE_WIDTH: usize = 90;
/// The timestamp's theme style.
const TIME_STYLE: &str = "log.time";
/// The `(file:line)` suffix style.
const SUFFIX_STYLE: &str = "dim italic";
/// The style of a level `_LOG_LEVEL_STYLES` does not name.
const DEFAULT_LEVEL_STYLE: &str = "white";

/// `_LOG_LEVEL_STYLES`.
fn level_style(level: &str) -> &'static str {
    match level {
        "TRACE" | "DEBUG" => "dim",
        "INFO" => "cyan",
        "NOTICE" => "blue",
        "WARNING" => "yellow",
        "SUCCESS" => "green",
        "ERROR" => "red",
        "CRITICAL" => "bold red",
        _ => DEFAULT_LEVEL_STYLE,
    }
}

/// How a default `Console()` renders: its width and encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RichLogLine {
    width: usize,
    encoder: AnsiEncoder,
}

impl RichLogLine {
    /// The console of `environment`.
    pub(crate) fn new(environment: &ConsoleEnvironment) -> Self {
        Self {
            width: environment.width(),
            encoder: AnsiEncoder {
                color_system: environment.color_system(),
                no_color: environment.no_color(),
                is_terminal: environment.is_terminal(),
            },
        }
    }

    /// The process's stdout console, probed now: rich reads the terminal size
    /// on every print.
    pub(crate) fn from_environment() -> Self {
        Self::new(&crate::summary::detect_environment())
    }

    /// The bytes `CustomRichHandler.emit` prints for `line`.
    pub(crate) fn render(&self, line: &ConsoleLine<'_>) -> String {
        let text = self.assemble(line);
        let mut console = Console::new(ConsoleConfig {
            is_terminal: self.encoder.is_terminal,
            ..ConsoleConfig::new(self.width)
        });
        let options = PrintOptions {
            soft_wrap: Some(false),
            ..PrintOptions::default()
        };
        // Rendering a no-wrap text with known styles cannot fail; should a
        // theme lookup ever fail, fall back to the plain line rather than
        // dropping the record.
        match console.print(&[&text as &dyn Renderable], &options) {
            Ok(()) => console.export(&self.encoder),
            Err(_) => format!("{}\n", text.plain()),
        }
    }

    /// `CustomRichHandler.render`'s assembled text.
    fn assemble(&self, line: &ConsoleLine<'_>) -> Text {
        let message: String = line.message.chars().take(MAX_MESSAGE_LENGTH).collect();
        let suffix = match (line.file, line.line) {
            (Some(file), Some(number)) => format!("({file}:{number})"),
            _ => String::new(),
        };
        let target_width = self
            .width
            .saturating_sub(RIGHT_MARGIN)
            .max(MIN_TARGET_WIDTH);
        let time = format!("{} ", line.time);
        let level = format!("{:<8} ", line.level);
        let prefix_len = time.chars().count() + level.chars().count();
        // Python slices may go negative-width; a non-positive width never
        // takes a character, so the loop below would not terminate. The
        // oracle's own prefix (22 characters) keeps it positive.
        let content_width = target_width.saturating_sub(prefix_len).max(1);
        let full: Vec<char> = format!("{message} {suffix}").chars().collect();
        let suffix_start = message.chars().count() + 1;
        let indent = self.width >= INDENT_MIN_CONSOLE_WIDTH;
        let continuation_width = if indent { content_width } else { target_width };

        let mut pieces: Vec<&[char]> = Vec::new();
        let mut remaining = &full[..];
        let mut width = content_width;
        while !remaining.is_empty() {
            let take = remaining.len().min(width);
            pieces.push(&remaining[..take]);
            remaining = &remaining[take..];
            width = continuation_width;
        }

        let highlighter = ReprHighlighter;
        let mut parts: Vec<Text> = Vec::new();
        let mut position = 0;
        for (index, piece) in pieces.iter().enumerate() {
            if index > 0 {
                parts.push(Text::new("\n"));
                if indent {
                    parts.push(Text::new(&" ".repeat(prefix_len)));
                }
            } else {
                parts.push(Text::with_style(&time, TIME_STYLE));
                parts.push(Text::with_style(&level, level_style(line.level)));
            }
            let end = position + piece.len();
            let piece: String = piece.iter().collect();
            if position >= suffix_start {
                parts.push(Text::with_style(&piece, SUFFIX_STYLE));
            } else if end <= suffix_start {
                parts.push(highlighter.highlight_str(&piece));
            } else {
                let split = piece
                    .char_indices()
                    .nth(suffix_start - position)
                    .map_or(piece.len(), |(byte, _)| byte);
                parts.push(highlighter.highlight_str(&piece[..split]));
                parts.push(Text::with_style(&piece[split..], SUFFIX_STYLE));
            }
            position = end;
        }
        let mut text = Text::assemble(parts.iter().map(TextPart::Text));
        text.no_wrap = Some(true);
        text
    }
}
