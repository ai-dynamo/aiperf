// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rich text with style spans (rich's `Text` and `Lines` types): splitting,
//! dividing, wrapping, justification, overflow, tab expansion, and rendering
//! to segments.
//!
//! Offsets are code-point indices, exactly like Python string indices.

use serde::{Deserialize, Serialize};

use crate::rich::cells::{cell_len, set_cell_size_signed};
use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::pystr::{
    char_len, char_offsets, char_slice, floor_div, rstrip, split_whitespace, splitlines,
    strip_control_codes,
};
use crate::rich::renderable::{PrintKind, Renderable};
use crate::rich::segment::Segment;
use crate::rich::style::{Style, StyleRef};
use crate::rich::wrap::divide_line;
use aiperf_core::cpython_compat::repr::is_python_whitespace;

/// Horizontal justification (`JustifyMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Justify {
    /// Rich's `"default"`: no padding (left-aligned, ragged).
    Default,
    /// Pad on the right to the full width.
    Left,
    /// Center within the width.
    Center,
    /// Pad on the left.
    Right,
    /// Stretch inter-word spaces (all but the last line).
    Full,
}

/// What to do with text wider than the available width (`OverflowMethod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Overflow {
    /// Wrap long words onto the next line.
    Fold,
    /// Crop at the width.
    Crop,
    /// Crop and end with `…`.
    Ellipsis,
    /// Leave the text as is.
    Ignore,
}

/// A styled region `[start, end)` of a [`Text`] (`rich.text.Span`).
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    /// Start code-point offset.
    pub start: usize,
    /// End code-point offset (exclusive).
    pub end: usize,
    /// The style applied to the region.
    pub style: StyleRef,
}

impl Span {
    /// Build a span.
    #[must_use]
    pub fn new(start: usize, end: usize, style: impl Into<StyleRef>) -> Self {
        Self {
            start,
            end,
            style: style.into(),
        }
    }

    fn moved(&self, offset: usize) -> Self {
        Self {
            start: self.start + offset,
            end: self.end + offset,
            style: self.style.clone(),
        }
    }
}

/// Text with a base style and style spans (`rich.text.Text`).
#[derive(Debug, Clone, PartialEq)]
pub struct Text {
    plain: String,
    length: usize,
    /// Base style for the whole text.
    pub style: StyleRef,
    /// Justification override.
    pub justify: Option<Justify>,
    /// Overflow override.
    pub overflow: Option<Overflow>,
    /// Disable wrapping (`None` defers to the console options).
    pub no_wrap: Option<bool>,
    /// String appended after rendering (default `"\n"`).
    pub end: String,
    /// Tab width (`None` uses the console's).
    pub tab_size: Option<usize>,
    spans: Vec<Span>,
}

impl Default for Text {
    fn default() -> Self {
        Self::new("")
    }
}

impl Text {
    /// Unstyled text; control codes are stripped like Rich.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let plain = strip_control_codes(text);
        Self {
            length: char_len(&plain),
            plain,
            style: StyleRef::none(),
            justify: None,
            overflow: None,
            no_wrap: None,
            end: "\n".to_string(),
            tab_size: None,
            spans: Vec::new(),
        }
    }

    /// Text with a base style (`Text(text, style=...)`).
    #[must_use]
    pub fn with_style(text: &str, style: impl Into<StyleRef>) -> Self {
        let mut out = Self::new(text);
        out.style = style.into();
        out
    }

    /// Text with a style span over the whole string (`Text.styled`): unlike
    /// the base style it does not pad justified lines.
    #[must_use]
    pub fn styled(text: &str, style: impl Into<StyleRef>) -> Self {
        let mut out = Self::new(text);
        out.stylize(style, 0, None);
        out
    }

    /// Concatenate parts (`Text.assemble` with default options).
    #[must_use]
    pub fn assemble<'a>(parts: impl IntoIterator<Item = TextPart<'a>>) -> Self {
        let mut text = Self::new("");
        text.tab_size = Some(8);
        for part in parts {
            match part {
                TextPart::Str(value, style) => text.append_str(value, style),
                TextPart::Text(value) => text.append_text(value),
            }
        }
        text
    }

    /// The plain string.
    #[must_use]
    pub fn plain(&self) -> &str {
        &self.plain
    }

    /// Replace the plain string (`Text.plain = ...`), trimming spans that
    /// now extend past the end.
    pub fn set_plain(&mut self, new_text: &str) {
        if new_text != self.plain {
            let sanitized = strip_control_codes(new_text);
            let old_length = self.length;
            self.length = char_len(&sanitized);
            self.plain = sanitized;
            if old_length > self.length {
                self.trim_spans();
            }
        }
    }

    /// Length in code points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.length
    }

    /// True when the text is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Cells needed to display the text.
    #[must_use]
    pub fn cell_len(&self) -> usize {
        cell_len(&self.plain)
    }

    /// The style spans.
    #[must_use]
    pub fn spans(&self) -> &[Span] {
        &self.spans
    }

    /// Replace the style spans.
    pub fn set_spans(&mut self, spans: Vec<Span>) {
        self.spans = spans;
    }

    /// A copy with the same options but different text and no spans
    /// (`Text.blank_copy`).
    #[must_use]
    pub fn blank_copy(&self, plain: &str) -> Self {
        let mut copy = Self::new(plain);
        copy.style = self.style.clone();
        copy.justify = self.justify;
        copy.overflow = self.overflow;
        copy.no_wrap = self.no_wrap;
        copy.end = self.end.clone();
        copy.tab_size = self.tab_size;
        copy
    }

    /// Apply a style to `[start, end)` (`Text.stylize`; `end = None` means
    /// the end of the text). Empty or out-of-range regions are ignored.
    pub fn stylize(&mut self, style: impl Into<StyleRef>, start: usize, end: Option<usize>) {
        let style = style.into();
        if !style.is_set() {
            return;
        }
        let length = self.length;
        let end = end.unwrap_or(length);
        if start >= length || end <= start {
            return;
        }
        self.spans.push(Span::new(start, end.min(length), style));
    }

    /// Like [`Text::stylize`] but applied beneath existing spans
    /// (`Text.stylize_before`).
    pub fn stylize_before(&mut self, style: impl Into<StyleRef>, start: usize, end: Option<usize>) {
        let style = style.into();
        if !style.is_set() {
            return;
        }
        let length = self.length;
        let end = end.unwrap_or(length);
        if start >= length || end <= start {
            return;
        }
        self.spans
            .insert(0, Span::new(start, end.min(length), style));
    }

    /// Append a string with an optional span style (`Text.append(str)`).
    pub fn append_str(&mut self, text: &str, style: Option<StyleRef>) {
        if text.is_empty() {
            return;
        }
        let sanitized = strip_control_codes(text);
        let offset = self.length;
        let text_length = char_len(&sanitized);
        if let Some(style) = style.filter(StyleRef::is_set) {
            self.spans
                .push(Span::new(offset, offset + text_length, style));
        }
        self.plain.push_str(&sanitized);
        self.length += text_length;
    }

    /// Append another text, keeping its base style as a span
    /// (`Text.append_text`).
    pub fn append_text(&mut self, text: &Text) {
        let offset = self.length;
        if text.style.is_set() {
            self.spans
                .push(Span::new(offset, offset + text.length, text.style.clone()));
        }
        self.plain.push_str(&text.plain);
        self.spans
            .extend(text.spans.iter().map(|span| span.moved(offset)));
        self.length += text.length;
    }

    /// Append the spans of another (same-length) text (`Text.copy_styles`).
    pub fn copy_styles(&mut self, text: &Text) {
        self.spans.extend(text.spans.iter().cloned());
    }

    /// Join `lines` with this text as the separator (`Text.join`).
    #[must_use]
    pub fn join(&self, lines: &[Text]) -> Text {
        let mut new_text = self.blank_copy("");
        let mut offset = 0usize;
        let mut push = |text: &Text, new_text: &mut Text| {
            new_text.plain.push_str(&text.plain);
            if text.style.is_set() {
                new_text
                    .spans
                    .push(Span::new(offset, offset + text.length, text.style.clone()));
            }
            new_text
                .spans
                .extend(text.spans.iter().map(|span| span.moved(offset)));
            offset += text.length;
        };
        if self.plain.is_empty() {
            for line in lines {
                push(line, &mut new_text);
            }
        } else {
            for (index, line) in lines.iter().enumerate() {
                push(line, &mut new_text);
                if index + 1 != lines.len() {
                    push(self, &mut new_text);
                }
            }
        }
        new_text.length = offset;
        new_text
    }

    /// Remove spans past the end of the text (`Text._trim_spans`).
    fn trim_spans(&mut self) {
        let max_offset = self.length;
        self.spans.retain(|span| span.start < max_offset);
        for span in &mut self.spans {
            if span.end >= max_offset {
                span.end = span.end.min(max_offset);
            }
        }
    }

    /// Pad both sides with `count` copies of `character` (`Text.pad`).
    pub fn pad(&mut self, count: usize, character: char) {
        if count == 0 {
            return;
        }
        let pad: String = std::iter::repeat_n(character, count).collect();
        let plain = format!("{pad}{}{pad}", self.plain);
        self.set_plain(&plain);
        for span in &mut self.spans {
            span.start += count;
            span.end += count;
        }
    }

    /// Pad the left (`Text.pad_left`).
    pub fn pad_left(&mut self, count: usize, character: char) {
        if count == 0 {
            return;
        }
        let pad: String = std::iter::repeat_n(character, count).collect();
        let plain = format!("{pad}{}", self.plain);
        self.set_plain(&plain);
        for span in &mut self.spans {
            span.start += count;
            span.end += count;
        }
    }

    /// Pad the right (`Text.pad_right`).
    pub fn pad_right(&mut self, count: usize, character: char) {
        if count == 0 {
            return;
        }
        let pad: String = std::iter::repeat_n(character, count).collect();
        let plain = format!("{}{pad}", self.plain);
        self.set_plain(&plain);
    }

    /// Strip trailing whitespace (`Text.rstrip`).
    pub fn rstrip(&mut self) {
        let stripped = rstrip(&self.plain).to_string();
        self.set_plain(&stripped);
    }

    /// Remove trailing whitespace beyond `size` code points
    /// (`Text.rstrip_end`).
    pub fn rstrip_end(&mut self, size: i64) {
        let text_length = self.length as i64;
        if text_length > size {
            let excess = text_length - size;
            let whitespace = self
                .plain
                .chars()
                .rev()
                .take_while(|c| is_python_whitespace(*c))
                .count() as i64;
            if whitespace > 0 {
                self.right_crop(whitespace.min(excess) as usize);
            }
        }
    }

    /// Remove `amount` code points from the end (`Text.right_crop`).
    pub fn right_crop(&mut self, amount: usize) {
        if amount == 0 {
            // Rich's `plain[:-0]` would empty the text; no caller reaches it
            // with zero, so treat it as the no-op it is meant to be.
            return;
        }
        let max_offset = self.length.saturating_sub(amount);
        self.spans.retain(|span| span.start < max_offset);
        for span in &mut self.spans {
            if span.end >= max_offset {
                span.end = span.end.min(max_offset);
            }
        }
        self.plain = char_slice(&self.plain, 0, max_offset).to_string();
        self.length = max_offset;
    }

    /// Pad or crop to exactly `new_length` code points (`Text.set_length`).
    pub fn set_length(&mut self, new_length: usize) {
        let length = self.length;
        if length < new_length {
            self.pad_right(new_length - length, ' ');
        } else if length > new_length {
            self.right_crop(length - new_length);
        }
    }

    /// Truncate to `max_width` cells (`Text.truncate`), optionally padding.
    pub fn truncate(&mut self, max_width: i64, overflow: Option<Overflow>, pad: bool) {
        let overflow = overflow.or(self.overflow).unwrap_or(Overflow::Fold);
        if overflow == Overflow::Ignore {
            return;
        }
        let length = cell_len(&self.plain) as i64;
        if length > max_width {
            let plain = if overflow == Overflow::Ellipsis {
                set_cell_size_signed(&self.plain, max_width - 1) + "…"
            } else {
                set_cell_size_signed(&self.plain, max_width)
            };
            self.set_plain(&plain);
        }
        if pad && length < max_width {
            let spaces = (max_width - length) as usize;
            self.plain.extend(std::iter::repeat_n(' ', spaces));
            self.length = char_len(&self.plain);
        }
    }

    /// Extend with spaces carrying the style of the final character
    /// (`Text.extend_style`).
    pub fn extend_style(&mut self, spaces: usize) {
        if spaces == 0 {
            return;
        }
        if self.spans.is_empty() {
            let plain = format!("{}{}", self.plain, " ".repeat(spaces));
            self.set_plain(&plain);
            return;
        }
        let end_offset = self.length;
        for span in &mut self.spans {
            if span.end >= end_offset {
                span.end += spaces;
            }
        }
        self.plain.push_str(&" ".repeat(spaces));
        self.length += spaces;
    }

    /// Divide at code-point offsets (`Text.divide`).
    #[must_use]
    pub fn divide(&self, offsets: &[usize]) -> Vec<Text> {
        if offsets.is_empty() {
            return vec![self.clone()];
        }
        let text_length = self.length;
        let mut divide_offsets = Vec::with_capacity(offsets.len() + 2);
        divide_offsets.push(0);
        divide_offsets.extend_from_slice(offsets);
        divide_offsets.push(text_length);
        let line_ranges: Vec<(usize, usize)> = divide_offsets
            .windows(2)
            .map(|pair| (pair[0], pair[1]))
            .collect();
        let byte_offsets = char_offsets(&self.plain);
        let byte_at = |index: usize| byte_offsets[index.min(text_length)];
        let mut new_lines: Vec<Text> = line_ranges
            .iter()
            .map(|(start, end)| {
                let slice = if start < end {
                    &self.plain[byte_at(*start)..byte_at(*end)]
                } else {
                    ""
                };
                let mut line = Text::new(slice);
                line.style = self.style.clone();
                line.justify = self.justify;
                line.overflow = self.overflow;
                line
            })
            .collect();
        if self.spans.is_empty() {
            return new_lines;
        }
        let line_count = line_ranges.len() as i64;
        let range_at = |index: i64| line_ranges[index.clamp(0, line_count - 1) as usize];
        for span in &self.spans {
            let span_start = span.start;
            let span_end = span.end;
            let mut lower_bound: i64 = 0;
            let mut upper_bound: i64 = line_count;
            let mut start_line_no = (lower_bound + upper_bound) / 2;
            let (mut line_start, mut line_end);
            loop {
                (line_start, line_end) = range_at(start_line_no);
                if span_start < line_start {
                    upper_bound = start_line_no - 1;
                } else if span_start > line_end {
                    lower_bound = start_line_no + 1;
                } else {
                    break;
                }
                start_line_no = floor_div(lower_bound + upper_bound, 2);
            }
            let end_line_no = if span_end < line_end {
                start_line_no
            } else {
                let mut end_line_no = start_line_no;
                lower_bound = start_line_no;
                upper_bound = line_count;
                loop {
                    let (line_start, line_end) = range_at(end_line_no);
                    if span_end < line_start {
                        upper_bound = end_line_no - 1;
                    } else if span_end > line_end {
                        lower_bound = end_line_no + 1;
                    } else {
                        break;
                    }
                    end_line_no = floor_div(lower_bound + upper_bound, 2);
                }
                end_line_no
            };
            for line_no in start_line_no..=end_line_no {
                let (line_start, line_end) = range_at(line_no);
                let new_start = span_start.saturating_sub(line_start);
                let new_end =
                    (span_end as i64 - line_start as i64).min(line_end as i64 - line_start as i64);
                if new_end > new_start as i64 {
                    new_lines[line_no as usize].spans.push(Span::new(
                        new_start,
                        new_end as usize,
                        span.style.clone(),
                    ));
                }
            }
        }
        new_lines
    }

    /// Split on `separator` (`Text.split`).
    #[must_use]
    pub fn split(&self, separator: &str, include_separator: bool, allow_blank: bool) -> Vec<Text> {
        let text = &self.plain;
        if separator.is_empty() || !text.contains(separator) {
            return vec![self.clone()];
        }
        let sep_len = char_len(separator);
        let mut match_starts: Vec<usize> = Vec::new();
        let mut char_index = 0usize;
        let mut byte_cursor = 0usize;
        // Non-overlapping left-to-right matches, in code-point offsets.
        while let Some(found) = text[byte_cursor..].find(separator) {
            char_index += char_len(&text[byte_cursor..byte_cursor + found]);
            match_starts.push(char_index);
            char_index += sep_len;
            byte_cursor += found + separator.len();
        }
        let mut lines = if include_separator {
            let offsets: Vec<usize> = match_starts.iter().map(|start| start + sep_len).collect();
            self.divide(&offsets)
        } else {
            let offsets: Vec<usize> = match_starts
                .iter()
                .flat_map(|start| [*start, start + sep_len])
                .collect();
            self.divide(&offsets)
                .into_iter()
                .filter(|line| line.plain != separator)
                .collect()
        };
        if !allow_blank && text.ends_with(separator) {
            lines.pop();
        }
        lines
    }

    /// Replace tabs with spaces up to the next tab stop (`Text.expand_tabs`).
    pub fn expand_tabs(&mut self, tab_size: Option<usize>) {
        if !self.plain.contains('\t') {
            return;
        }
        let tab_size = tab_size.or(self.tab_size).unwrap_or(8).max(1);
        let mut new_text: Vec<Text> = Vec::new();
        for line in self.split("\n", true, false) {
            if !line.plain.contains('\t') {
                new_text.push(line);
                continue;
            }
            let mut cell_position = 0usize;
            for mut part in line.split("\t", true, false) {
                if part.plain.ends_with('\t') {
                    part.plain.pop();
                    part.plain.push(' ');
                    cell_position += part.cell_len();
                    let tab_remainder = cell_position % tab_size;
                    if tab_remainder != 0 {
                        let spaces = tab_size - tab_remainder;
                        part.extend_style(spaces);
                        cell_position += spaces;
                    }
                } else {
                    cell_position += part.cell_len();
                }
                new_text.push(part);
            }
        }
        let result = Text::new("").join(&new_text);
        self.plain = result.plain;
        self.length = char_len(&self.plain);
        self.spans = result.spans;
    }

    /// Combined style of the character at `offset` (`Text.get_style_at_offset`).
    pub fn style_at_offset(&self, console: &Console, offset: i64) -> Result<Style, RichError> {
        let offset = if offset < 0 {
            self.length as i64 + offset
        } else {
            offset
        };
        let mut style = console.get_style(&self.style)?;
        for span in &self.spans {
            if (span.end as i64) > offset && offset >= span.start as i64 {
                style = style.combine(&console.get_style_or(&span.style, &StyleRef::none())?);
            }
        }
        Ok(style)
    }

    /// Word-wrap into lines (`Text.wrap`).
    pub fn wrap(
        &self,
        console: &Console,
        width: i64,
        justify: Option<Justify>,
        overflow: Option<Overflow>,
        tab_size: usize,
        no_wrap: Option<bool>,
    ) -> Result<Vec<Text>, RichError> {
        let wrap_justify = justify.or(self.justify).unwrap_or(Justify::Default);
        let wrap_overflow = overflow.or(self.overflow).unwrap_or(Overflow::Fold);
        let no_wrap =
            no_wrap.or(self.no_wrap).unwrap_or(false) || overflow == Some(Overflow::Ignore);
        let mut lines: Vec<Text> = Vec::new();
        for mut line in self.split("\n", false, true) {
            if line.plain.contains('\t') {
                line.expand_tabs(Some(tab_size));
            }
            let mut new_lines = if no_wrap {
                vec![line]
            } else {
                let offsets = divide_line(&line.plain, width, wrap_overflow == Overflow::Fold);
                line.divide(&offsets)
            };
            for line in &mut new_lines {
                line.rstrip_end(width);
            }
            justify_lines(console, &mut new_lines, width, wrap_justify, wrap_overflow)?;
            for line in &mut new_lines {
                line.truncate(width, Some(wrap_overflow), false);
            }
            lines.extend(new_lines);
        }
        Ok(lines)
    }

    /// Render to segments with `end` appended (`Text.render`).
    pub fn render_segments(&self, console: &Console, end: &str) -> Result<Vec<Segment>, RichError> {
        let text = &self.plain;
        if self.spans.is_empty() {
            let mut out = vec![Segment::plain(text.clone())];
            if !end.is_empty() {
                out.push(Segment::plain(end));
            }
            return Ok(out);
        }
        let null = StyleRef::none();
        let mut style_map: Vec<Style> = Vec::with_capacity(self.spans.len() + 1);
        style_map.push(console.get_style_or(&self.style, &null)?);
        for span in &self.spans {
            style_map.push(console.get_style_or(&span.style, &null)?);
        }
        let mut events: Vec<(usize, bool, usize)> = Vec::with_capacity(self.spans.len() * 2 + 2);
        events.push((0, false, 0));
        for (index, span) in self.spans.iter().enumerate() {
            events.push((span.start, false, index + 1));
        }
        for (index, span) in self.spans.iter().enumerate() {
            events.push((span.end, true, index + 1));
        }
        events.push((self.length, true, 0));
        events.sort_by_key(|(offset, leaving, _)| (*offset, *leaving));
        let byte_offsets = char_offsets(text);
        let byte_at = |index: usize| byte_offsets[index.min(self.length)];
        let mut stack: Vec<usize> = Vec::new();
        let mut out: Vec<Segment> = Vec::new();
        for pair in events.windows(2) {
            let (offset, leaving, style_id) = pair[0];
            let next_offset = pair[1].0;
            if leaving {
                if let Some(position) = stack.iter().position(|id| *id == style_id) {
                    stack.remove(position);
                }
            } else {
                stack.push(style_id);
            }
            if next_offset > offset {
                let mut ids = stack.clone();
                ids.sort_unstable();
                let style = Style::combine_all(ids.iter().map(|id| &style_map[*id]));
                out.push(Segment::styled(
                    &text[byte_at(offset)..byte_at(next_offset)],
                    Some(style),
                ));
            }
        }
        if !end.is_empty() {
            out.push(Segment::plain(end));
        }
        Ok(out)
    }

    /// Apply `regex` matches, styling named groups as
    /// `<style_prefix><group>` (`Text.highlight_regex`).
    pub fn highlight_regex(&mut self, regex: &fancy_regex::Regex, style_prefix: &str) -> usize {
        let plain = self.plain.clone();
        let byte_offsets = char_offsets(&plain);
        let char_at = |byte: usize| byte_offsets.partition_point(|offset| *offset < byte);
        let names: Vec<(usize, &str)> = regex
            .capture_names()
            .enumerate()
            .filter_map(|(index, name)| name.map(|name| (index, name)))
            .collect();
        let mut count = 0usize;
        for captures in regex.captures_iter(&plain) {
            let Ok(captures) = captures else {
                // Backtrack-limit exhaustion: Rich would have finished the
                // scan; stop rather than emit partial nonsense.
                break;
            };
            count += 1;
            for (index, name) in &names {
                if let Some(group) = captures.get(*index) {
                    let (start, end) = (char_at(group.start()), char_at(group.end()));
                    if end > start {
                        self.spans
                            .push(Span::new(start, end, format!("{style_prefix}{name}")));
                    }
                }
            }
        }
        count
    }

    /// Minimum (longest word) and maximum (longest line) cell widths
    /// (`Text.__rich_measure__`).
    #[must_use]
    pub fn measurement(&self) -> Measurement {
        let lines = splitlines(&self.plain);
        let max_text_width = lines.iter().map(|line| cell_len(line)).max().unwrap_or(0) as i64;
        let min_text_width = split_whitespace(&self.plain)
            .map(cell_len)
            .max()
            .map_or(max_text_width, |width| width as i64);
        Measurement::new(min_text_width, max_text_width)
    }
}

/// A part for [`Text::assemble`].
#[derive(Debug, Clone)]
pub enum TextPart<'a> {
    /// A string with an optional span style.
    Str(&'a str, Option<StyleRef>),
    /// A text whose base style becomes a span.
    Text(&'a Text),
}

/// Justify and overflow lines to `width` (`Lines.justify`).
pub fn justify_lines(
    console: &Console,
    lines: &mut [Text],
    width: i64,
    justify: Justify,
    overflow: Overflow,
) -> Result<(), RichError> {
    match justify {
        Justify::Default => {}
        Justify::Left => {
            for line in lines.iter_mut() {
                line.truncate(width, Some(overflow), true);
            }
        }
        Justify::Center => {
            for line in lines.iter_mut() {
                line.rstrip();
                line.truncate(width, Some(overflow), false);
                let left = floor_div(width - line.cell_len() as i64, 2);
                line.pad_left(left.max(0) as usize, ' ');
                let right = width - line.cell_len() as i64;
                line.pad_right(right.max(0) as usize, ' ');
            }
        }
        Justify::Right => {
            for line in lines.iter_mut() {
                line.rstrip();
                line.truncate(width, Some(overflow), false);
                let left = width - line.cell_len() as i64;
                line.pad_left(left.max(0) as usize, ' ');
            }
        }
        Justify::Full => {
            // Every line but the last is stretched.
            let stretched = lines.len().saturating_sub(1);
            for line in lines.iter_mut().take(stretched) {
                let words = line.split(" ", false, false);
                let words_size: i64 = words.iter().map(|word| word.cell_len() as i64).sum();
                let mut num_spaces = words.len() as i64 - 1;
                let mut spaces: Vec<usize> = vec![1; num_spaces.max(0) as usize];
                let mut index = 0usize;
                if !spaces.is_empty() {
                    while words_size + num_spaces < width {
                        let slot = spaces.len() - index - 1;
                        spaces[slot] += 1;
                        num_spaces += 1;
                        index = (index + 1) % spaces.len();
                    }
                }
                let mut tokens: Vec<Text> = Vec::new();
                for (index, word) in words.iter().enumerate() {
                    tokens.push(word.clone());
                    if index < spaces.len() {
                        let style = word.style_at_offset(console, -1)?;
                        let next_style = words[index + 1].style_at_offset(console, 0)?;
                        let space_style = if style == next_style {
                            StyleRef::Style(style)
                        } else {
                            line.style.clone()
                        };
                        tokens.push(Text::with_style(&" ".repeat(spaces[index]), space_style));
                    }
                }
                *line = Text::new("").join(&tokens);
            }
        }
    }
    Ok(())
}

impl Renderable for Text {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let tab_size = self.tab_size.unwrap_or(console.tab_size());
        let justify = self.justify.or(options.justify).unwrap_or(Justify::Default);
        let overflow = self.overflow.or(options.overflow).unwrap_or(Overflow::Fold);
        let lines = self.wrap(
            console,
            options.max_width,
            Some(justify),
            Some(overflow),
            if tab_size == 0 { 8 } else { tab_size },
            Some(self.no_wrap.or(options.no_wrap).unwrap_or(false)),
        )?;
        let all_lines = Text::new("\n").join(&lines);
        all_lines.render_segments(console, &self.end)
    }

    fn measure(
        &self,
        _console: &Console,
        _options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        Ok(Some(self.measurement()))
    }

    fn print_kind(&self) -> PrintKind<'_> {
        PrintKind::Text(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn divides_spans_across_lines() {
        let mut text = Text::new("hello world");
        text.stylize("bold", 3, Some(8));
        let lines = text.divide(&[6]);
        assert_eq!(lines[0].plain(), "hello ");
        assert_eq!(lines[0].spans(), &[Span::new(3, 6, "bold")]);
        assert_eq!(lines[1].spans(), &[Span::new(0, 2, "bold")]);
    }

    #[test]
    fn splits_keeping_blank_lines() {
        let text = Text::new("a\n\nb\n");
        let lines: Vec<String> = text
            .split("\n", false, true)
            .iter()
            .map(|t| t.plain().to_string())
            .collect();
        assert_eq!(lines, ["a", "", "b", ""]);
    }

    #[test]
    fn expands_tabs_to_stops() {
        let mut text = Text::new("a\tbc\td");
        text.expand_tabs(Some(4));
        assert_eq!(text.plain(), "a   bc  d");
    }

    #[test]
    fn truncates_with_ellipsis() {
        let mut text = Text::new("abcdefgh");
        text.truncate(5, Some(Overflow::Ellipsis), false);
        assert_eq!(text.plain(), "abcd…");
    }
}
