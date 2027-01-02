// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The console (Rich's console): render options, `print` with Rich's
//! renderable collection and line cropping, `render_str`, `render_lines`,
//! style lookup, and output encoders.
//!
//! The console never inspects the process environment or terminal: callers
//! choose the width, color system, and terminal-ness (see
//! [`crate::rich::environment`] for Rich's detection rules as a pure function).
//! Printing buffers segments; an [`Encoder`] turns them into bytes.

use crate::rich::align::{Align, AlignMethod};
use crate::rich::color::ColorSystem;
use crate::rich::emoji::{EmojiVariant, emoji_replace};
use crate::rich::error::RichError;
use crate::rich::highlighter::{Highlighter, ReprHighlighter};
use crate::rich::markup;
use crate::rich::measure::Measurement;
use crate::rich::renderable::{NewLine, PrintKind, Renderable};
use crate::rich::segment::{Line, Segment, apply_style, split_and_crop_lines};
use crate::rich::style::{Style, StyleRef};
use crate::rich::text::{Justify, Overflow, Text};
use crate::rich::theme::Theme;

/// Options passed down the render tree (`rich.console.ConsoleOptions`).
#[derive(Debug, Clone, PartialEq)]
pub struct ConsoleOptions {
    /// Console width (`size.width`).
    pub size_width: i64,
    /// Console height (`size.height`).
    pub size_height: i64,
    /// Minimum width of the renderable.
    pub min_width: i64,
    /// Maximum width of the renderable.
    pub max_width: i64,
    /// True when the output is a terminal.
    pub is_terminal: bool,
    /// True for a non-UTF encoding (boxes fall back to ASCII).
    pub ascii_only: bool,
    /// Height of the container.
    pub max_height: i64,
    /// Justify override.
    pub justify: Option<Justify>,
    /// Overflow override.
    pub overflow: Option<Overflow>,
    /// No-wrap override.
    pub no_wrap: Option<bool>,
    /// Highlight override for `render_str`.
    pub highlight: Option<bool>,
    /// Markup override for `render_str`.
    pub markup: Option<bool>,
    /// Fixed height, if any.
    pub height: Option<i64>,
}

impl ConsoleOptions {
    /// Set min and max width to `max(0, width)` (`update_width`, and
    /// `update(width=...)`).
    #[must_use]
    pub fn update_width(&self, width: i64) -> Self {
        let mut options = self.clone();
        options.min_width = width.max(0);
        options.max_width = width.max(0);
        options
    }

    /// Set the fixed height (`update(height=...)`): `max_height` follows a
    /// concrete height and `None` clears it.
    #[must_use]
    pub fn with_height(&self, height: Option<i64>) -> Self {
        let mut options = self.clone();
        if let Some(height) = height {
            options.max_height = height;
        }
        options.height = height.map(|h| h.max(0));
        options
    }

    /// Set height and max height (`update_height`).
    #[must_use]
    pub fn update_height(&self, height: i64) -> Self {
        let mut options = self.clone();
        options.max_height = height;
        options.height = Some(height);
        options
    }

    /// Clear the fixed height (`reset_height`).
    #[must_use]
    pub fn reset_height(&self) -> Self {
        let mut options = self.clone();
        options.height = None;
        options
    }

    /// Replace the justify override.
    #[must_use]
    pub fn with_justify(&self, justify: Option<Justify>) -> Self {
        let mut options = self.clone();
        options.justify = justify;
        options
    }

    /// Replace the overflow override.
    #[must_use]
    pub fn with_overflow(&self, overflow: Option<Overflow>) -> Self {
        let mut options = self.clone();
        options.overflow = overflow;
        options
    }

    /// Replace the no-wrap override.
    #[must_use]
    pub fn with_no_wrap(&self, no_wrap: Option<bool>) -> Self {
        let mut options = self.clone();
        options.no_wrap = no_wrap;
        options
    }

    /// Replace the highlight override.
    #[must_use]
    pub fn with_highlight(&self, highlight: Option<bool>) -> Self {
        let mut options = self.clone();
        options.highlight = highlight;
        options
    }

    /// Replace the markup override.
    #[must_use]
    pub fn with_markup(&self, markup: Option<bool>) -> Self {
        let mut options = self.clone();
        options.markup = markup;
        options
    }
}

/// Construction parameters of a [`Console`] (the subset of
/// `Console.__init__` that affects rendering).
#[derive(Debug, Clone)]
pub struct ConsoleConfig {
    /// Width in cells.
    pub width: usize,
    /// Height in lines (only flows into `max_height`).
    pub height: usize,
    /// Default tab size.
    pub tab_size: usize,
    /// Enable markup in printed strings.
    pub markup: bool,
    /// Enable `:emoji:` codes in printed strings.
    pub emoji: bool,
    /// Default emoji variant.
    pub emoji_variant: Option<EmojiVariant>,
    /// Enable automatic highlighting of printed strings.
    pub highlight: bool,
    /// Soft-wrap mode (no wrapping or cropping).
    pub soft_wrap: bool,
    /// Whether the output is a terminal (reported to renderables).
    pub is_terminal: bool,
    /// True for a non-UTF output encoding.
    pub ascii_only: bool,
    /// Theme used to resolve style names.
    pub theme: Theme,
}

impl ConsoleConfig {
    /// Rich's defaults at the given width.
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            width,
            height: 25,
            tab_size: 8,
            markup: true,
            emoji: true,
            emoji_variant: None,
            highlight: true,
            soft_wrap: false,
            is_terminal: true,
            ascii_only: false,
            theme: Theme::default(),
        }
    }
}

/// Keyword arguments of `Console.print`.
#[derive(Debug, Clone, PartialEq)]
pub struct PrintOptions {
    /// Separator between joined strings/texts.
    pub sep: String,
    /// String appended after the joined strings/texts.
    pub end: String,
    /// Style applied over the whole output.
    pub style: Option<StyleRef>,
    /// Justify method.
    pub justify: Option<Justify>,
    /// Overflow method.
    pub overflow: Option<Overflow>,
    /// Disable wrapping.
    pub no_wrap: Option<bool>,
    /// Emoji override.
    pub emoji: Option<bool>,
    /// Markup override.
    pub markup: Option<bool>,
    /// Highlight override.
    pub highlight: Option<bool>,
    /// Width override (capped at the console width).
    pub width: Option<usize>,
    /// Height override.
    pub height: Option<usize>,
    /// Crop lines to the console width.
    pub crop: bool,
    /// Soft-wrap override.
    pub soft_wrap: Option<bool>,
    /// Insert a newline first when the output spans several lines.
    pub new_line_start: bool,
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self {
            sep: " ".to_string(),
            end: "\n".to_string(),
            style: None,
            justify: None,
            overflow: None,
            no_wrap: None,
            emoji: None,
            markup: None,
            highlight: None,
            width: None,
            height: None,
            crop: true,
            soft_wrap: None,
            new_line_start: false,
        }
    }
}

/// Keyword arguments of `Console.render_str`.
#[derive(Default)]
pub struct RenderStrOptions<'a> {
    /// Base style of the resulting text.
    pub style: StyleRef,
    /// Justify method for the resulting text.
    pub justify: Option<Justify>,
    /// Overflow method for the resulting text.
    pub overflow: Option<Overflow>,
    /// Emoji override.
    pub emoji: Option<bool>,
    /// Markup override.
    pub markup: Option<bool>,
    /// Highlight override.
    pub highlight: Option<bool>,
    /// Highlighter override.
    pub highlighter: Option<&'a dyn Highlighter>,
}

/// A virtual console that renders to buffered segments.
pub struct Console {
    config: ConsoleConfig,
    highlighter: Box<dyn Highlighter>,
    buffer: Vec<Segment>,
}

impl std::fmt::Debug for Console {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Console")
            .field("config", &self.config)
            .field("buffered_segments", &self.buffer.len())
            .finish_non_exhaustive()
    }
}

/// A print object collected by `_collect_renderables`.
enum Collected<'a> {
    Text(Text),
    Borrowed(&'a dyn Renderable),
}

impl Renderable for Collected<'_> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        match self {
            Self::Text(text) => text.render(console, options),
            Self::Borrowed(renderable) => renderable.render(console, options),
        }
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        match self {
            Self::Text(text) => text.measure(console, options),
            Self::Borrowed(renderable) => renderable.measure(console, options),
        }
    }
}

impl Console {
    /// A console with Rich's `ReprHighlighter`.
    #[must_use]
    pub fn new(config: ConsoleConfig) -> Self {
        Self {
            config,
            highlighter: Box::new(ReprHighlighter),
            buffer: Vec::new(),
        }
    }

    /// The construction parameters.
    #[must_use]
    pub fn config(&self) -> &ConsoleConfig {
        &self.config
    }

    /// Width in cells.
    #[must_use]
    pub fn width(&self) -> usize {
        self.config.width
    }

    /// Default tab size.
    #[must_use]
    pub fn tab_size(&self) -> usize {
        self.config.tab_size
    }

    /// Default render options (`Console.options`).
    #[must_use]
    pub fn options(&self) -> ConsoleOptions {
        let width = self.config.width as i64;
        let height = self.config.height as i64;
        ConsoleOptions {
            size_width: width,
            size_height: height,
            min_width: 1,
            max_width: width,
            is_terminal: self.config.is_terminal,
            ascii_only: self.config.ascii_only,
            max_height: height,
            justify: None,
            overflow: None,
            no_wrap: Some(false),
            highlight: None,
            markup: None,
            height: None,
        }
    }

    /// Resolve a style reference through the theme, then the definition
    /// grammar (`Console.get_style`).
    pub fn get_style(&self, style: &StyleRef) -> Result<Style, RichError> {
        match style {
            StyleRef::Style(style) => Ok(style.clone()),
            StyleRef::Name(name) => {
                if let Some(style) = self.config.theme.get(name) {
                    return Ok(style.clone());
                }
                Style::parse(name).map_err(|error| {
                    RichError::MissingStyle(format!("Failed to get style {name:?}; {error}"))
                })
            }
        }
    }

    /// [`Console::get_style`] falling back to `default` on failure
    /// (`get_style(name, default=...)`).
    pub fn get_style_or(&self, style: &StyleRef, default: &StyleRef) -> Result<Style, RichError> {
        match self.get_style(style) {
            Ok(style) => Ok(style),
            Err(error) => {
                if matches!(style, StyleRef::Name(_)) {
                    self.get_style(default)
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Measure a renderable (`Console.measure`).
    pub fn measure(
        &self,
        renderable: &dyn Renderable,
        options: &ConsoleOptions,
    ) -> Result<Measurement, RichError> {
        Measurement::get(self, options, renderable)
    }

    /// Render to segments (`Console.render`): nothing when there is no width.
    pub fn render(
        &self,
        renderable: &dyn Renderable,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        if options.max_width < 1 {
            return Ok(Vec::new());
        }
        renderable.render(self, options)
    }

    /// Render to lines of exactly `max_width` cells (`Console.render_lines`).
    pub fn render_lines(
        &self,
        renderable: &dyn Renderable,
        options: &ConsoleOptions,
        style: Option<&Style>,
        pad: bool,
        new_lines: bool,
    ) -> Result<Vec<Line>, RichError> {
        let mut rendered = self.render(renderable, options)?;
        let style = style.filter(|style| !style.is_null());
        if let Some(style) = style {
            rendered = apply_style(rendered, style);
        }
        let mut lines = split_and_crop_lines(rendered, options.max_width, style, pad, new_lines);
        if let Some(height) = options.height {
            let height = height.max(0) as usize;
            lines.truncate(height);
            let extra = height.saturating_sub(lines.len());
            if extra > 0 {
                let blank = Segment::styled(
                    " ".repeat(options.max_width.max(0) as usize),
                    style.cloned(),
                );
                let pad_line = if new_lines {
                    vec![blank, Segment::line()]
                } else {
                    vec![blank]
                };
                lines.extend(std::iter::repeat_n(pad_line, extra));
            }
        }
        Ok(lines)
    }

    /// Convert a string to [`Text`] with markup, emoji, and highlighting
    /// (`Console.render_str`).
    pub fn render_str(
        &self,
        text: &str,
        options: &RenderStrOptions<'_>,
    ) -> Result<Text, RichError> {
        let emoji_enabled = options.emoji.unwrap_or(self.config.emoji);
        let markup_enabled = options.markup.unwrap_or(self.config.markup);
        let highlight_enabled = options.highlight.unwrap_or(self.config.highlight);
        let rich_text = if markup_enabled {
            let mut rendered = markup::render(
                text,
                options.style.clone(),
                emoji_enabled,
                self.config.emoji_variant,
            )?;
            rendered.justify = options.justify;
            rendered.overflow = options.overflow;
            rendered
        } else {
            let plain = if emoji_enabled {
                emoji_replace(text, self.config.emoji_variant)
            } else {
                text.to_string()
            };
            let mut plain_text = Text::with_style(&plain, options.style.clone());
            plain_text.justify = options.justify;
            plain_text.overflow = options.overflow;
            plain_text
        };
        if highlight_enabled {
            let highlighter = options.highlighter.unwrap_or(self.highlighter.as_ref());
            let mut highlighted = highlighter.highlight_str(rich_text.plain());
            highlighted.copy_styles(&rich_text);
            return Ok(highlighted);
        }
        Ok(rich_text)
    }

    /// Print objects (`Console.print`): strings and texts are joined with
    /// `sep`, other renderables print on their own, and the output is
    /// cropped to the console width and appended to the buffer.
    pub fn print(
        &mut self,
        objects: &[&dyn Renderable],
        options: &PrintOptions,
    ) -> Result<(), RichError> {
        let segments = self.render_print(objects, options)?;
        self.buffer.extend(segments);
        Ok(())
    }

    /// The segments `print` would buffer, without buffering them.
    pub fn render_print(
        &self,
        objects: &[&dyn Renderable],
        options: &PrintOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let new_line = NewLine(1);
        let default_objects: [&dyn Renderable; 1] = [&new_line];
        let objects = if objects.is_empty() {
            &default_objects[..]
        } else {
            objects
        };
        let mut no_wrap = options.no_wrap;
        let mut overflow = options.overflow;
        let mut crop = options.crop;
        if options.soft_wrap.unwrap_or(self.config.soft_wrap) {
            no_wrap = no_wrap.or(Some(true));
            overflow = overflow.or(Some(Overflow::Ignore));
            crop = false;
        }
        let renderables = self.collect_renderables(objects, options)?;
        let mut render_options = self
            .options()
            .with_justify(options.justify)
            .with_overflow(overflow);
        if let Some(width) = options.width {
            render_options = render_options.update_width(width.min(self.config.width) as i64);
        }
        render_options = render_options
            .with_height(options.height.map(|h| h as i64))
            .with_no_wrap(no_wrap)
            .with_markup(options.markup)
            .with_highlight(options.highlight);

        let align = match options.justify {
            Some(Justify::Left) => Some(AlignMethod::Left),
            Some(Justify::Center) => Some(AlignMethod::Center),
            Some(Justify::Right) => Some(AlignMethod::Right),
            _ => None,
        };
        let print_style = match &options.style {
            Some(style) => Some(self.get_style(style)?),
            None => None,
        };
        let mut new_segments: Vec<Segment> = Vec::new();
        for renderable in &renderables {
            let rendered = match align {
                Some(method) => self.render(&Align::new(renderable, method), &render_options)?,
                None => self.render(renderable, &render_options)?,
            };
            match &print_style {
                Some(style) => new_segments.extend(apply_style(rendered, style)),
                None => new_segments.extend(rendered),
            }
        }
        if options.new_line_start {
            let joined: String = new_segments.iter().map(|s| s.text.as_str()).collect();
            if crate::rich::pystr::splitlines(&joined).len() > 1 {
                new_segments.insert(0, Segment::line());
            }
        }
        if crop {
            Ok(
                split_and_crop_lines(new_segments, self.config.width as i64, None, false, true)
                    .into_iter()
                    .flatten()
                    .collect(),
            )
        } else {
            Ok(new_segments)
        }
    }

    /// `Console._collect_renderables`.
    fn collect_renderables<'a>(
        &self,
        objects: &[&'a dyn Renderable],
        options: &PrintOptions,
    ) -> Result<Vec<Collected<'a>>, RichError> {
        let mut renderables: Vec<Collected<'a>> = Vec::new();
        let mut texts: Vec<Text> = Vec::new();
        let null = crate::rich::highlighter::NullHighlighter;
        let highlighter: &dyn Highlighter = if options.highlight.unwrap_or(self.config.highlight) {
            self.highlighter.as_ref()
        } else {
            &null
        };
        let flush = |texts: &mut Vec<Text>, renderables: &mut Vec<Collected<'a>>| {
            if !texts.is_empty() {
                let mut sep_text = Text::new(&options.sep);
                sep_text.justify = options.justify;
                sep_text.end = options.end.clone();
                renderables.push(Collected::Text(sep_text.join(texts)));
                texts.clear();
            }
        };
        for object in objects {
            match object.print_kind() {
                PrintKind::Str(markup) => texts.push(self.render_str(
                    markup,
                    &RenderStrOptions {
                        emoji: options.emoji,
                        markup: options.markup,
                        highlight: options.highlight,
                        highlighter: Some(highlighter),
                        ..RenderStrOptions::default()
                    },
                )?),
                PrintKind::Text(text) => texts.push(text.clone()),
                PrintKind::Renderable => {
                    flush(&mut texts, &mut renderables);
                    renderables.push(Collected::Borrowed(*object));
                }
            }
        }
        flush(&mut texts, &mut renderables);
        Ok(renderables)
    }

    /// Encode the buffered segments.
    #[must_use]
    pub fn export(&self, encoder: &dyn Encoder) -> String {
        encoder.encode(&self.buffer)
    }
}

/// Turns rendered segments into output text.
pub trait Encoder {
    /// Encode segments.
    fn encode(&self, segments: &[Segment]) -> String;
}

/// Terminal output (`Console._render_buffer`): SGR sequences for the color
/// system, nothing at all without one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnsiEncoder {
    /// Color system, or `None` for unstyled output.
    pub color_system: Option<ColorSystem>,
    /// Strip colors but keep attributes (`NO_COLOR`, `Segment.remove_color`).
    pub no_color: bool,
    /// Whether the output is a terminal; control segments are dropped
    /// otherwise.
    pub is_terminal: bool,
}

/// Append printable text without allowing embedded controls or Unicode
/// formatting/separator characters to drive the terminal. Newlines and tabs
/// are renderer structure; explicit control segments and the encoder's own SGR
/// sequences never pass through here. The Cf/Zl/Zp table stays owned by core.
fn push_escaped_text(out: &mut String, text: &str) {
    for character in text.chars() {
        match character {
            '\n' | '\t' => out.push(character),
            character
                if character.is_control()
                    || aiperf_core::fsio::text::is_terminal_format_character(character) =>
            {
                out.extend(character.escape_default());
            }
            character => out.push(character),
        }
    }
}

fn push_segment_text(out: &mut String, segment: &Segment) {
    if segment.is_control {
        out.push_str(&segment.text);
    } else {
        push_escaped_text(out, &segment.text);
    }
}

impl AnsiEncoder {
    /// Encode with `codes(style, system)` supplying each style's SGR
    /// parameter string.
    fn encode_with(
        &self,
        segments: &[Segment],
        codes: impl Fn(&Style, ColorSystem) -> String,
    ) -> String {
        let mut out = String::new();
        let remove_color = self.no_color && self.color_system.is_some();
        for segment in segments {
            match (&segment.style, self.color_system) {
                (Some(style), Some(system)) if !style.is_null() => {
                    if segment.text.is_empty() {
                        continue;
                    }
                    // `Segment.remove_color` yields a fresh colorless style
                    // that still counts as styled and renders its attributes.
                    let attrs = if remove_color {
                        style
                            .clone()
                            .with_color(None)
                            .with_bgcolor(None)
                            .ansi_codes(system)
                    } else {
                        codes(style, system)
                    };
                    if attrs.is_empty() {
                        push_segment_text(&mut out, segment);
                    } else {
                        out.push_str("\x1b[");
                        out.push_str(&attrs);
                        out.push('m');
                        push_segment_text(&mut out, segment);
                        out.push_str("\x1b[0m");
                    }
                }
                (Some(style), None) if !style.is_null() => {
                    push_segment_text(&mut out, segment);
                }
                _ => {
                    if self.is_terminal || !segment.is_control {
                        push_segment_text(&mut out, segment);
                    }
                }
            }
        }
        out
    }
}

impl Encoder for AnsiEncoder {
    fn encode(&self, segments: &[Segment]) -> String {
        self.encode_with(segments, |style, system| style.ansi_codes(system))
    }
}

/// Rich's per-style SGR memo (`Style._ansi`), test support only: a style's parameter string is
/// computed for the color system of its first render and then reused for
/// every later render in the process, whatever that console's color system.
///
/// Rich keeps this on shared `Style` objects (theme entries and the
/// `Style.parse` / `Style._add` LRU caches), so a process that renders the
/// same styles at Standard before TrueColor emits Standard codes for them
/// on the TrueColor console too. A caller that must reproduce such a
/// process byte-for-byte shares one `SgrCache` across the encoders in that
/// order; equal styles stand in for Rich's identical cached objects. The
/// cache is explicit and caller-owned, never global.
#[cfg(feature = "test-util")]
#[derive(Debug, Default)]
pub struct SgrCache {
    codes: std::cell::RefCell<std::collections::HashMap<Style, String>>,
}

#[cfg(feature = "test-util")]
impl SgrCache {
    /// An empty memo.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// An [`AnsiEncoder`] whose SGR strings go through a shared [`SgrCache`].
#[cfg(feature = "test-util")]
#[derive(Debug, Clone, Copy)]
pub struct MemoizedAnsiEncoder<'a> {
    /// The encoding parameters.
    pub encoder: AnsiEncoder,
    /// The shared memo.
    pub cache: &'a SgrCache,
}

#[cfg(feature = "test-util")]
impl Encoder for MemoizedAnsiEncoder<'_> {
    fn encode(&self, segments: &[Segment]) -> String {
        self.encoder.encode_with(segments, |style, system| {
            let mut codes = self.cache.codes.borrow_mut();
            match codes.get(style) {
                // Rich recomputes when the memo is the empty string.
                Some(cached) if !cached.is_empty() => cached.clone(),
                _ => {
                    let fresh = style.ansi_codes(system);
                    codes.insert(style.clone(), fresh.clone());
                    fresh
                }
            }
        })
    }
}

/// Plain text (`Console.export_text(styles=False)`): text of every
/// non-control segment.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlainTextEncoder;

impl Encoder for PlainTextEncoder {
    fn encode(&self, segments: &[Segment]) -> String {
        let mut out = String::new();
        for segment in segments.iter().filter(|segment| !segment.is_control) {
            push_escaped_text(&mut out, &segment.text);
        }
        out
    }
}

#[cfg(test)]
mod encoder_tests {
    use super::*;

    #[test]
    fn ansi_encoder_escapes_embedded_controls_but_keeps_generated_sgr() {
        let segments = vec![Segment::styled(
            "clear:\x1b[2J title:\x1b]0;hostile\x07\nnext\tcolumn",
            Some(Style::parse("red").unwrap()),
        )];
        let encoded = AnsiEncoder {
            color_system: Some(ColorSystem::Standard),
            no_color: false,
            is_terminal: true,
        }
        .encode(&segments);

        assert!(encoded.starts_with("\x1b[31m"));
        assert!(encoded.ends_with("\x1b[0m"));
        assert!(encoded.contains("clear:\\u{1b}[2J"));
        assert!(encoded.contains("title:\\u{1b}]0;hostile\\u{7}"));
        assert!(encoded.contains("\nnext\tcolumn"));
        assert_eq!(encoded.matches('\x1b').count(), 2);
    }

    #[test]
    fn plain_encoder_escapes_controls_and_preserves_structure() {
        let segments = vec![
            Segment::plain(
                "escape:\x1b[31m c1:\u{85} rlo:\u{202e} line:\u{2028} para:\u{2029}\nnext\tcolumn",
            ),
            Segment {
                text: "\x1b[2J".to_owned(),
                style: None,
                is_control: true,
            },
        ];
        assert_eq!(
            PlainTextEncoder.encode(&segments),
            "escape:\\u{1b}[31m c1:\\u{85} rlo:\\u{202e} line:\\u{2028} para:\\u{2029}\nnext\tcolumn"
        );
    }

    #[test]
    fn ansi_encoder_preserves_explicit_control_segments_only_on_terminals() {
        let segments = vec![Segment {
            text: "\x1b[2J".to_owned(),
            style: None,
            is_control: true,
        }];
        for (is_terminal, expected) in [(true, "\x1b[2J"), (false, "")] {
            let encoded = AnsiEncoder {
                color_system: None,
                no_color: false,
                is_terminal,
            }
            .encode(&segments);
            assert_eq!(encoded, expected);
        }
    }
}
