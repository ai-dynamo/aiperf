// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Styled text segments and line utilities, mirroring rich.
//!
//! Segment boundaries are observable: each styled segment renders its own
//! `\x1b[..m ... \x1b[0m` pair, so every split, crop, and pad here mirrors
//! Rich exactly.

use crate::rich::cells::{cell_len, char_cell_size, is_single_cell_widths, set_cell_size_signed};
use crate::rich::pystr::{char_len, char_slice};
use crate::rich::style::Style;

/// A piece of text with an optional style (`rich.segment.Segment`).
#[derive(Debug, Clone, PartialEq)]
pub struct Segment {
    /// The text.
    pub text: String,
    /// The style, or `None` for unstyled text.
    pub style: Option<Style>,
    /// True for a non-printing control segment (zero width; dropped by
    /// non-terminal and plain-text output).
    pub is_control: bool,
}

/// One rendered line.
pub type Line = Vec<Segment>;

impl Segment {
    /// An unstyled segment.
    #[must_use]
    pub fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            style: None,
            is_control: false,
        }
    }

    /// A styled segment.
    #[must_use]
    pub fn styled(text: impl Into<String>, style: Option<Style>) -> Self {
        Self {
            text: text.into(),
            style,
            is_control: false,
        }
    }

    /// A newline segment (`Segment.line()`).
    #[must_use]
    pub fn line() -> Self {
        Self::plain("\n")
    }

    /// Cells needed to display the text; zero for control segments.
    #[must_use]
    pub fn cell_length(&self) -> usize {
        if self.is_control {
            0
        } else {
            cell_len(&self.text)
        }
    }

    fn with_text(&self, text: String) -> Self {
        Self {
            text,
            style: self.style.clone(),
            is_control: self.is_control,
        }
    }

    /// Split at a cell offset (`Segment.split_cells`); a double-width
    /// character straddling the cut becomes a space on each side.
    #[must_use]
    pub fn split_cells(&self, cut: usize) -> (Self, Self) {
        let text = &self.text;
        if is_single_cell_widths(text) {
            let length = char_len(text);
            if cut >= length {
                return (self.clone(), self.with_text(String::new()));
            }
            return (
                self.with_text(char_slice(text, 0, cut).to_string()),
                self.with_text(char_slice(text, cut, length).to_string()),
            );
        }
        let cell_length = self.cell_length();
        if cut >= cell_length {
            return (self.clone(), self.with_text(String::new()));
        }
        let chars: Vec<char> = text.chars().collect();
        let length = chars.len();
        let mut pos = ((cut as f64 / cell_length as f64) * length as f64) as usize;
        loop {
            let before: String = chars[..pos.min(length)].iter().collect();
            let cell_pos = cell_len(&before) as i64;
            let out_by = cell_pos - cut as i64;
            if out_by == 0 {
                let after: String = chars[pos.min(length)..].iter().collect();
                return (self.with_text(before), self.with_text(after));
            }
            if out_by == -1 && pos < length && char_cell_size(chars[pos]) == 2 {
                let mut head: String = chars[..pos].iter().collect();
                head.push(' ');
                let mut tail = String::from(" ");
                tail.extend(&chars[pos + 1..]);
                return (self.with_text(head), self.with_text(tail));
            }
            if out_by == 1 && pos > 0 && char_cell_size(chars[pos - 1]) == 2 {
                let mut head: String = chars[..pos - 1].iter().collect();
                head.push(' ');
                let mut tail = String::from(" ");
                tail.extend(&chars[pos..]);
                return (self.with_text(head), self.with_text(tail));
            }
            if (cell_pos as usize) < cut {
                pos += 1;
            } else {
                pos = pos.saturating_sub(1);
            }
        }
    }
}

/// Apply `style + segment.style` to every non-control segment
/// (`Segment.apply_style` with a base style only). A null style is a no-op.
#[must_use]
pub fn apply_style(segments: Vec<Segment>, style: &Style) -> Vec<Segment> {
    if style.is_null() {
        return segments;
    }
    segments
        .into_iter()
        .map(|segment| {
            if segment.is_control {
                Segment {
                    style: None,
                    ..segment
                }
            } else {
                let combined = match &segment.style {
                    Some(own) => style.combine(own),
                    None => style.clone(),
                };
                Segment {
                    style: Some(combined),
                    ..segment
                }
            }
        })
        .collect()
}

/// Split segments into lines at `\n` (`Segment.split_lines`).
#[must_use]
pub fn split_lines(segments: Vec<Segment>) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    let mut line: Line = Vec::new();
    for segment in segments {
        if segment.text.contains('\n') && !segment.is_control {
            let mut rest: &str = &segment.text;
            while !rest.is_empty() {
                let (text, has_newline, tail) = partition_newline(rest);
                if !text.is_empty() {
                    line.push(Segment::styled(text, segment.style.clone()));
                }
                if has_newline {
                    lines.push(std::mem::take(&mut line));
                }
                rest = tail;
            }
        } else {
            line.push(segment);
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

fn partition_newline(text: &str) -> (&str, bool, &str) {
    match text.find('\n') {
        Some(index) => (&text[..index], true, &text[index + 1..]),
        None => (text, false, ""),
    }
}

/// Split into lines and crop/pad each to `length` cells
/// (`Segment.split_and_crop_lines`).
#[must_use]
pub fn split_and_crop_lines(
    segments: Vec<Segment>,
    length: i64,
    style: Option<&Style>,
    pad: bool,
    include_new_lines: bool,
) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    let mut line: Line = Vec::new();
    for segment in segments {
        if segment.text.contains('\n') && !segment.is_control {
            let mut rest: &str = &segment.text;
            while !rest.is_empty() {
                let (text, has_newline, tail) = partition_newline(rest);
                if !text.is_empty() {
                    line.push(Segment::styled(text, segment.style.clone()));
                }
                if has_newline {
                    let mut cropped = adjust_line_length(&line, length, style, pad);
                    if include_new_lines {
                        cropped.push(Segment::line());
                    }
                    lines.push(cropped);
                    line.clear();
                }
                rest = tail;
            }
        } else {
            line.push(segment);
        }
    }
    if !line.is_empty() {
        lines.push(adjust_line_length(&line, length, style, pad));
    }
    lines
}

/// Crop or pad one line to `length` cells (`Segment.adjust_line_length`).
#[must_use]
pub fn adjust_line_length(line: &[Segment], length: i64, style: Option<&Style>, pad: bool) -> Line {
    let line_length: i64 = line.iter().map(|s| s.cell_length() as i64).sum();
    if line_length < length {
        let mut new_line = line.to_vec();
        if pad {
            new_line.push(Segment::styled(
                " ".repeat((length - line_length) as usize),
                style.cloned(),
            ));
        }
        return new_line;
    }
    if line_length > length {
        let mut new_line: Line = Vec::new();
        let mut line_length = 0i64;
        for segment in line {
            let segment_length = segment.cell_length() as i64;
            if line_length + segment_length < length || segment.is_control {
                new_line.push(segment.clone());
                line_length += segment_length;
            } else {
                let text = set_cell_size_signed(&segment.text, length - line_length);
                new_line.push(Segment::styled(text, segment.style.clone()));
                break;
            }
        }
        return new_line;
    }
    line.to_vec()
}

/// Cell length of a line, ignoring control segments
/// (`Segment.get_line_length`).
#[must_use]
pub fn line_length(line: &[Segment]) -> usize {
    line.iter()
        .filter(|segment| !segment.is_control)
        .map(|segment| cell_len(&segment.text))
        .sum()
}

/// `(max width, height)` of a list of lines (`Segment.get_shape`).
#[must_use]
pub fn shape(lines: &[Line]) -> (usize, usize) {
    let width = lines
        .iter()
        .map(|line| line_length(line))
        .max()
        .unwrap_or(0);
    (width, lines.len())
}

/// Pad/crop every line to `width` and pad with blank lines to `height`
/// (`Segment.set_shape`; like Rich, every input line is kept even when it
/// exceeds `height`).
#[must_use]
pub fn set_shape(
    lines: &[Line],
    width: i64,
    height: Option<usize>,
    style: Option<&Style>,
) -> Vec<Line> {
    let height = height.filter(|h| *h != 0).unwrap_or(lines.len());
    let mut shaped: Vec<Line> = lines
        .iter()
        .map(|line| adjust_line_length(line, width, style, true))
        .collect();
    if shaped.len() < height {
        let blank = vec![Segment::styled(
            " ".repeat(width.max(0) as usize),
            style.cloned(),
        )];
        shaped.resize(height, blank);
    }
    shaped
}

fn blank_line(width: i64, style: &Style) -> Line {
    vec![Segment::styled(
        " ".repeat(width.max(0) as usize),
        Some(style.clone()),
    )]
}

/// Add blank lines below (`Segment.align_top`).
#[must_use]
pub fn align_top(lines: &[Line], width: i64, height: usize, style: &Style) -> Vec<Line> {
    let extra = height as i64 - lines.len() as i64;
    if extra == 0 {
        return lines.to_vec();
    }
    let mut out: Vec<Line> = lines[..height.min(lines.len())].to_vec();
    for _ in 0..extra.max(0) {
        out.push(blank_line(width, style));
    }
    out
}

/// Add blank lines above (`Segment.align_bottom`).
#[must_use]
pub fn align_bottom(lines: &[Line], width: i64, height: usize, style: &Style) -> Vec<Line> {
    let extra = height as i64 - lines.len() as i64;
    if extra == 0 {
        return lines.to_vec();
    }
    let mut out: Vec<Line> = Vec::new();
    for _ in 0..extra.max(0) {
        out.push(blank_line(width, style));
    }
    out.extend_from_slice(&lines[..height.min(lines.len())]);
    out
}

/// Add blank lines above and below (`Segment.align_middle`).
#[must_use]
pub fn align_middle(lines: &[Line], width: i64, height: usize, style: &Style) -> Vec<Line> {
    let extra = height as i64 - lines.len() as i64;
    if extra == 0 {
        return lines.to_vec();
    }
    let top = extra.max(0) / 2;
    let bottom = extra.max(0) - top;
    let mut out: Vec<Line> = Vec::new();
    for _ in 0..top {
        out.push(blank_line(width, style));
    }
    out.extend_from_slice(&lines[..height.min(lines.len())]);
    for _ in 0..bottom {
        out.push(blank_line(width, style));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crops_and_pads_lines() {
        let line = vec![Segment::plain("hello"), Segment::plain(" world")];
        let cropped = adjust_line_length(&line, 7, None, true);
        assert_eq!(cropped, vec![Segment::plain("hello"), Segment::plain(" w")]);
        let padded = adjust_line_length(&line, 13, None, true);
        assert_eq!(padded.last().unwrap().text, "  ");
        let lines = split_and_crop_lines(vec![Segment::plain("ab\ncd")], 5, None, false, true);
        assert_eq!(
            lines,
            vec![
                vec![Segment::plain("ab"), Segment::line()],
                vec![Segment::plain("cd")]
            ]
        );
    }

    #[test]
    fn splits_wide_characters_with_spaces() {
        let (left, right) = Segment::plain("a中b").split_cells(2);
        assert_eq!((left.text.as_str(), right.text.as_str()), ("a ", " b"));
    }
}
