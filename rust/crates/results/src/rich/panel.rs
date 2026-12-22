// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A bordered box around a renderable.

use crate::rich::align::AlignMethod;
use crate::rich::boxes::BoxStyle;
use crate::rich::cells::cell_len;
use crate::rich::console::{Console, ConsoleOptions};
use crate::rich::error::RichError;
use crate::rich::markup;
use crate::rich::measure::{Measurement, measure_renderables};
use crate::rich::padding::{Edges, Padding};
use crate::rich::renderable::Renderable;
use crate::rich::segment::Segment;
use crate::rich::style::{Style, StyleRef};
use crate::rich::text::{Text, TextPart};

/// A title or caption: markup string or [`Text`] (`TextType`).
#[derive(Debug, Clone, PartialEq)]
pub enum TextType {
    /// Console markup.
    Markup(String),
    /// Rich text.
    Text(Text),
}

impl TextType {
    /// Python truthiness: non-empty.
    #[must_use]
    pub fn is_set(&self) -> bool {
        match self {
            Self::Markup(markup) => !markup.is_empty(),
            Self::Text(text) => !text.is_empty(),
        }
    }
}

impl From<&str> for TextType {
    fn from(value: &str) -> Self {
        Self::Markup(value.to_string())
    }
}

impl From<String> for TextType {
    fn from(value: String) -> Self {
        Self::Markup(value)
    }
}

impl From<Text> for TextType {
    fn from(value: Text) -> Self {
        Self::Text(value)
    }
}

/// A bordered panel (`rich.panel.Panel`).
pub struct Panel {
    /// The content.
    pub renderable: Box<dyn Renderable>,
    /// Border characters (default `ROUNDED`).
    pub box_style: BoxStyle,
    /// Title in the top border.
    pub title: Option<TextType>,
    /// Title alignment.
    pub title_align: AlignMethod,
    /// Subtitle in the bottom border.
    pub subtitle: Option<TextType>,
    /// Subtitle alignment.
    pub subtitle_align: AlignMethod,
    /// Fill the available width (true) or fit the content (false).
    pub expand: bool,
    /// Style of the border and content.
    pub style: StyleRef,
    /// Style of the border.
    pub border_style: StyleRef,
    /// Fixed width.
    pub width: Option<i64>,
    /// Fixed height.
    pub height: Option<i64>,
    /// Padding around the content (default `(0, 1)`).
    pub padding: Edges,
    /// Highlight string content.
    pub highlight: bool,
}

impl std::fmt::Debug for Panel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Panel")
            .field("box_style", &self.box_style)
            .field("title", &self.title)
            .field("expand", &self.expand)
            .finish_non_exhaustive()
    }
}

impl Panel {
    /// An expanding rounded panel with Rich's defaults.
    #[must_use]
    pub fn new(renderable: Box<dyn Renderable>) -> Self {
        Self {
            renderable,
            box_style: BoxStyle::Rounded,
            title: None,
            title_align: AlignMethod::Center,
            subtitle: None,
            subtitle_align: AlignMethod::Center,
            expand: true,
            style: StyleRef::Name("none".to_string()),
            border_style: StyleRef::Name("none".to_string()),
            width: None,
            height: None,
            padding: Edges::symmetric(0, 1),
            highlight: false,
        }
    }

    /// A panel sized to its content (`Panel.fit`).
    #[must_use]
    pub fn fit(renderable: Box<dyn Renderable>) -> Self {
        Self {
            expand: false,
            ..Self::new(renderable)
        }
    }

    /// `Panel._title` / `_subtitle`: single-line, tab-expanded, space-padded.
    fn annotation(text: &Option<TextType>) -> Result<Option<Text>, RichError> {
        let Some(title) = text.as_ref().filter(|title| title.is_set()) else {
            return Ok(None);
        };
        let mut title_text = match title {
            TextType::Markup(markup) => markup::render(markup, StyleRef::none(), true, None)?,
            TextType::Text(text) => text.clone(),
        };
        title_text.end = String::new();
        let single_line = title_text.plain().replace('\n', " ");
        title_text.set_plain(&single_line);
        title_text.no_wrap = Some(true);
        title_text.expand_tabs(None);
        title_text.pad(1, ' ');
        Ok(Some(title_text))
    }

    /// `align_text`: fit a title into the border, filling with `character`.
    fn align_text(
        console: &Console,
        text: &Text,
        width: i64,
        align: AlignMethod,
        character: char,
        style: &Style,
    ) -> Result<Text, RichError> {
        let mut text = text.clone();
        text.truncate(width, None, false);
        let excess_space = width - cell_len(text.plain()) as i64;
        if text.style.is_set() {
            let resolved = console.get_style(&text.style)?;
            text.stylize(resolved, 0, None);
        }
        if excess_space == 0 {
            return Ok(text);
        }
        let fill = |count: i64| -> String {
            std::iter::repeat_n(character, count.max(0) as usize).collect()
        };
        let style_ref = Some(StyleRef::Style(style.clone()));
        let mut assembled = match align {
            AlignMethod::Left => {
                let pad = fill(excess_space);
                Text::assemble([TextPart::Text(&text), TextPart::Str(&pad, style_ref)])
            }
            AlignMethod::Center => {
                let left = excess_space.div_euclid(2);
                let (left_pad, right_pad) = (fill(left), fill(excess_space - left));
                Text::assemble([
                    TextPart::Str(&left_pad, style_ref.clone()),
                    TextPart::Text(&text),
                    TextPart::Str(&right_pad, style_ref),
                ])
            }
            AlignMethod::Right => {
                let pad = fill(excess_space);
                Text::assemble([TextPart::Str(&pad, style_ref), TextPart::Text(&text)])
            }
        };
        assembled.no_wrap = Some(true);
        assembled.end = String::new();
        Ok(assembled)
    }
}

impl Renderable for Panel {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        let padded;
        let renderable: &dyn Renderable = if self.padding.any() {
            padded = Padding::new(self.renderable.as_ref(), self.padding);
            &padded
        } else {
            self.renderable.as_ref()
        };
        let style = console.get_style(&self.style)?;
        let border_style = style.combine(&console.get_style(&self.border_style)?);
        let width = match self.width {
            None => options.max_width,
            Some(width) => options.max_width.min(width),
        };
        let box_chars = self.box_style.chars().substitute(options);

        let mut title_text = Self::annotation(&self.title)?;
        if let Some(title) = &mut title_text {
            title.stylize_before(border_style.clone(), 0, None);
        }
        let mut child_width = if self.expand {
            width - 2
        } else {
            console
                .measure(renderable, &options.update_width(width - 2))?
                .maximum
        };
        let mut child_height = self.height.or(options.height).filter(|h| *h != 0);
        if let Some(height) = &mut child_height {
            *height -= 2;
        }
        if let Some(title) = &title_text {
            child_width = (options.max_width - 2).min(child_width.max(title.cell_len() as i64 + 2));
        }
        let width = child_width + 2;
        let child_options = options
            .update_width(child_width)
            .with_height(child_height)
            .with_highlight(Some(self.highlight));
        let lines = console.render_lines(renderable, &child_options, Some(&style), true, false)?;
        let border = Some(border_style.clone());
        let line_start = Segment::styled(box_chars.mid_left().to_string(), border.clone());
        let line_end = Segment::styled(box_chars.mid_right().to_string(), border.clone());
        let mut out: Vec<Segment> = Vec::new();
        match title_text {
            Some(title) if width > 4 => {
                let title = Self::align_text(
                    console,
                    &title,
                    width - 4,
                    self.title_align,
                    box_chars.top(),
                    &border_style,
                )?;
                out.push(Segment::styled(
                    format!("{}{}", box_chars.top_left(), box_chars.top()),
                    border.clone(),
                ));
                out.extend(console.render(&title, &child_options.update_width(width - 4))?);
                out.push(Segment::styled(
                    format!("{}{}", box_chars.top(), box_chars.top_right()),
                    border.clone(),
                ));
            }
            _ => out.push(Segment::styled(
                box_chars.top_line(&[width - 2]),
                border.clone(),
            )),
        }
        out.push(Segment::line());
        for line in lines {
            out.push(line_start.clone());
            out.extend(line);
            out.push(line_end.clone());
            out.push(Segment::line());
        }
        let mut subtitle_text = Self::annotation(&self.subtitle)?;
        if let Some(subtitle) = &mut subtitle_text {
            subtitle.stylize_before(border_style.clone(), 0, None);
        }
        match subtitle_text {
            Some(subtitle) if width > 4 => {
                let subtitle = Self::align_text(
                    console,
                    &subtitle,
                    width - 4,
                    self.subtitle_align,
                    box_chars.bottom(),
                    &border_style,
                )?;
                out.push(Segment::styled(
                    format!("{}{}", box_chars.bottom_left(), box_chars.bottom()),
                    border.clone(),
                ));
                out.extend(console.render(&subtitle, &child_options.update_width(width - 4))?);
                out.push(Segment::styled(
                    format!("{}{}", box_chars.bottom(), box_chars.bottom_right()),
                    border.clone(),
                ));
            }
            _ => out.push(Segment::styled(box_chars.bottom_line(&[width - 2]), border)),
        }
        out.push(Segment::line());
        Ok(out)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        let title = Self::annotation(&self.title)?;
        let padding = self.padding.left + self.padding.right;
        let width = match self.width {
            Some(width) => width,
            None => {
                let mut renderables: Vec<&dyn Renderable> = vec![self.renderable.as_ref()];
                if let Some(title) = &title {
                    renderables.push(title);
                }
                measure_renderables(
                    console,
                    &options.update_width(options.max_width - padding - 2),
                    &renderables,
                )?
                .maximum
                    + padding
                    + 2
            }
        };
        Ok(Some(Measurement::new(width, width)))
    }
}
