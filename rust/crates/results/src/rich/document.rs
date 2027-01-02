// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `aiperf.console-document/1` transport model: a lossless, serde-stable
//! record of `Console.print` calls.
//!
//! The document is the transport and test seam — the oracle dumper writes it,
//! a child process can ship it to its parent, and [`Document::render`]
//! replays it through the native renderables. Field names, defaults, and
//! tags mirror the Python encoder exactly; unknown fields are rejected.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use crate::rich::align::{AlignMethod, VerticalAlign};
use crate::rich::boxes::BoxStyle;
use crate::rich::color::ColorSystem;
use crate::rich::console::{AnsiEncoder, Console, ConsoleConfig, Encoder, PrintOptions};
use crate::rich::error::RichError;
use crate::rich::group::Group;
use crate::rich::padding::{Edges, Padding};
use crate::rich::panel::{Panel, TextType};
use crate::rich::renderable::Renderable;
use crate::rich::rule::Rule;
use crate::rich::style::StyleRef;
use crate::rich::table::{Column, Row, Table};
use crate::rich::text::{Justify, Overflow, Span, Text};

/// The schema identifier.
pub const SCHEMA: &str = "aiperf.console-document/1";

/// A sequence of print calls (`{"schema", "prints"}`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    /// The schema identifier, which can only be [`SCHEMA`].
    pub schema: DocumentSchema,
    /// The print calls in order.
    pub prints: Vec<PrintCall>,
}

/// The `"schema"` field: it serializes as [`SCHEMA`] and any other
/// identifier fails deserialization, so every [`Document`] value — including
/// one embedded in a strict wire type — is schema-checked by construction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DocumentSchema;

impl Serialize for DocumentSchema {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(SCHEMA)
    }
}

impl<'de> Deserialize<'de> for DocumentSchema {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let schema = String::deserialize(deserializer)?;
        if schema != SCHEMA {
            return Err(serde::de::Error::custom(format!(
                "expected schema {SCHEMA:?}, found {schema:?}"
            )));
        }
        Ok(Self)
    }
}

/// One `Console.print(*objects, **kwargs)` call with every keyword argument.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrintCall {
    /// Positional objects.
    pub objects: Vec<DocRenderable>,
    /// `sep`.
    pub sep: String,
    /// `end`.
    pub end: String,
    /// `style`.
    pub style: Option<String>,
    /// `justify`.
    pub justify: Option<Justify>,
    /// `overflow`.
    pub overflow: Option<Overflow>,
    /// `no_wrap`.
    pub no_wrap: Option<bool>,
    /// `emoji`.
    pub emoji: Option<bool>,
    /// `markup`.
    pub markup: Option<bool>,
    /// `highlight`.
    pub highlight: Option<bool>,
    /// `width`.
    pub width: Option<usize>,
    /// `height`.
    pub height: Option<usize>,
    /// `crop`.
    pub crop: bool,
    /// `soft_wrap`.
    pub soft_wrap: Option<bool>,
    /// `new_line_start`.
    pub new_line_start: bool,
}

/// A serialized renderable, tagged by `"type"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DocRenderable {
    /// A markup string rendered through `render_str`.
    Str(DocStr),
    /// `rich.text.Text`.
    Text(DocText),
    /// `rich.table.Table`.
    Table(DocTable),
    /// `rich.panel.Panel`.
    Panel(DocPanel),
    /// `rich.console.Group`.
    Group(DocGroup),
    /// `rich.padding.Padding`.
    Padding(DocPadding),
    /// `rich.rule.Rule`.
    Rule(DocRule),
}

/// `{"type": "str", "markup": ...}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocStr {
    /// The raw markup string.
    pub markup: String,
}

/// `rich.text.Text` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocText {
    /// Plain text.
    pub plain: String,
    /// Base style.
    pub style: Option<String>,
    /// `[start, end, style]` spans.
    pub spans: Vec<(usize, usize, String)>,
    /// Justify override.
    pub justify: Option<Justify>,
    /// Overflow override.
    pub overflow: Option<Overflow>,
    /// No-wrap override.
    pub no_wrap: Option<bool>,
    /// End string.
    pub end: String,
    /// Tab size override.
    pub tab_size: Option<usize>,
}

/// `rich.table.Table` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocTable {
    /// Title (`str` or `text`).
    pub title: Option<Box<DocRenderable>>,
    /// Caption (`str` or `text`).
    pub caption: Option<Box<DocRenderable>>,
    /// Title style.
    pub title_style: Option<String>,
    /// Caption style.
    pub caption_style: Option<String>,
    /// Title justification.
    pub title_justify: Justify,
    /// Caption justification.
    pub caption_justify: Justify,
    /// Box constant name.
    #[serde(rename = "box")]
    pub box_style: Option<BoxStyle>,
    /// `safe_box` (only affects legacy Windows; carried for fidelity).
    pub safe_box: Option<bool>,
    /// Show the header row.
    pub show_header: bool,
    /// Show the footer row.
    pub show_footer: bool,
    /// Draw the outer edge.
    pub show_edge: bool,
    /// Lines between rows.
    pub show_lines: bool,
    /// Blank lines between rows.
    pub leading: i64,
    /// Header style.
    pub header_style: Option<String>,
    /// Footer style.
    pub footer_style: Option<String>,
    /// Border style.
    pub border_style: Option<String>,
    /// Table style.
    pub style: Option<String>,
    /// Alternating row styles.
    pub row_styles: Vec<String>,
    /// Pad edge cells.
    pub pad_edge: bool,
    /// Expand to the available width.
    pub expand: bool,
    /// Fixed width.
    pub width: Option<i64>,
    /// Minimum width.
    pub min_width: Option<i64>,
    /// Cell padding `[top, right, bottom, left]`.
    pub padding: [i64; 4],
    /// Collapse padding.
    pub collapse_padding: bool,
    /// Highlight cells.
    pub highlight: bool,
    /// Columns.
    pub columns: Vec<DocColumn>,
    /// Rows.
    pub rows: Vec<DocRow>,
}

/// `rich.table.Column` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocColumn {
    /// Header renderable.
    pub header: DocRenderable,
    /// Footer renderable.
    pub footer: DocRenderable,
    /// Justification.
    pub justify: Justify,
    /// Vertical alignment.
    pub vertical: VerticalAlign,
    /// Overflow.
    pub overflow: Overflow,
    /// Fixed width.
    pub width: Option<i64>,
    /// Minimum width.
    pub min_width: Option<i64>,
    /// Maximum width.
    pub max_width: Option<i64>,
    /// Flex ratio.
    pub ratio: Option<i64>,
    /// Disable wrapping.
    pub no_wrap: bool,
    /// Cell style.
    pub style: Option<String>,
    /// Header style.
    pub header_style: Option<String>,
    /// Footer style.
    pub footer_style: Option<String>,
    /// Highlight cells.
    pub highlight: bool,
}

/// A table row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocRow {
    /// One renderable per column.
    pub cells: Vec<DocRenderable>,
    /// Row style.
    pub style: Option<String>,
    /// Section end.
    pub end_section: bool,
}

/// `rich.panel.Panel` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocPanel {
    /// Content.
    pub renderable: Box<DocRenderable>,
    /// Box constant name.
    #[serde(rename = "box")]
    pub box_style: BoxStyle,
    /// Title (`str` or `text`).
    pub title: Option<Box<DocRenderable>>,
    /// Title alignment.
    pub title_align: AlignMethod,
    /// Subtitle (`str` or `text`).
    pub subtitle: Option<Box<DocRenderable>>,
    /// Subtitle alignment.
    pub subtitle_align: AlignMethod,
    /// `safe_box` (legacy Windows only).
    pub safe_box: Option<bool>,
    /// Expand to the available width.
    pub expand: bool,
    /// Panel style.
    pub style: Option<String>,
    /// Border style.
    pub border_style: Option<String>,
    /// Fixed width.
    pub width: Option<i64>,
    /// Fixed height.
    pub height: Option<i64>,
    /// Padding `[top, right, bottom, left]`.
    pub padding: [i64; 4],
    /// Highlight string content.
    pub highlight: bool,
}

/// `rich.console.Group` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocGroup {
    /// Children.
    pub renderables: Vec<DocRenderable>,
    /// Fit to content.
    pub fit: bool,
}

/// `rich.padding.Padding` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocPadding {
    /// Content.
    pub renderable: Box<DocRenderable>,
    /// Padding `[top, right, bottom, left]`.
    pub padding: [i64; 4],
    /// Padding style.
    pub style: Option<String>,
    /// Expand to the available width.
    pub expand: bool,
}

/// `rich.rule.Rule` attributes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DocRule {
    /// Title (`str` or `text`); absent draws a plain line.
    pub title: Option<Box<DocRenderable>>,
    /// Line character(s) (default `"─"`).
    pub characters: String,
    /// Line style name (default `"rule.line"`).
    pub style: Option<String>,
    /// String appended after rendering (default `"\n"`).
    pub end: String,
    /// Title alignment.
    pub align: AlignMethod,
}

/// Where and how to render a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderTarget {
    /// Console width in cells.
    pub width: usize,
    /// Color system; `None` emits no SGR sequences (plain text).
    pub color_system: Option<ColorSystem>,
    /// Strip colors but keep attributes (`NO_COLOR`).
    pub no_color: bool,
    /// Whether the output is a terminal.
    pub is_terminal: bool,
}

fn style_ref(style: &Option<String>) -> StyleRef {
    style.clone().map_or_else(StyleRef::none, StyleRef::Name)
}

/// Largest width, height, padding, leading, ratio, or tab size a document
/// may carry; far above any console summary.
pub const MAX_LAYOUT_SIZE: i64 = 4096;

/// Total vertical expansion (padding, explicit heights, and table row leading)
/// a document may request, in lines.
pub const MAX_LAYOUT_LINES: i64 = 65_536;

fn add_lines(total: &mut i64, lines: i64) -> Result<(), RichError> {
    *total = total.saturating_add(lines);
    if *total > MAX_LAYOUT_LINES {
        return Err(RichError::Document(format!(
            "layout expands beyond {MAX_LAYOUT_LINES} lines"
        )));
    }
    Ok(())
}

fn as_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn check_size(value: Option<i64>) -> Result<(), RichError> {
    match value {
        Some(size) if !(0..=MAX_LAYOUT_SIZE).contains(&size) => Err(RichError::Document(format!(
            "layout size {size} is outside 0..={MAX_LAYOUT_SIZE}"
        ))),
        _ => Ok(()),
    }
}

fn check_padding(padding: [i64; 4], lines: &mut i64) -> Result<(), RichError> {
    padding
        .into_iter()
        .try_for_each(|edge| check_size(Some(edge)))?;
    add_lines(lines, padding[0].saturating_add(padding[2]))
}

impl DocRenderable {
    fn check_layout_limits(&self, lines: &mut i64) -> Result<(), RichError> {
        match self {
            Self::Str(_) => Ok(()),
            Self::Text(text) => check_size(text.tab_size.map(as_i64)),
            Self::Table(table) => {
                for size in [table.width, table.min_width, Some(table.leading)] {
                    check_size(size)?;
                }
                check_padding(table.padding, lines)?;
                // Leading is requested for every gap between body rows.
                let body_row_gaps = as_i64(table.rows.len().saturating_sub(1));
                add_lines(lines, table.leading.saturating_mul(body_row_gaps))?;
                for part in [&table.title, &table.caption].into_iter().flatten() {
                    part.check_layout_limits(lines)?;
                }
                for column in &table.columns {
                    for size in [
                        column.width,
                        column.min_width,
                        column.max_width,
                        column.ratio,
                    ] {
                        check_size(size)?;
                    }
                    column.header.check_layout_limits(lines)?;
                    column.footer.check_layout_limits(lines)?;
                }
                table
                    .rows
                    .iter()
                    .flat_map(|row| &row.cells)
                    .try_for_each(|object| object.check_layout_limits(lines))
            }
            Self::Panel(panel) => {
                check_size(panel.width)?;
                check_size(panel.height)?;
                add_lines(lines, panel.height.unwrap_or(0))?;
                check_padding(panel.padding, lines)?;
                panel.renderable.check_layout_limits(lines)?;
                for part in [&panel.title, &panel.subtitle].into_iter().flatten() {
                    part.check_layout_limits(lines)?;
                }
                Ok(())
            }
            Self::Group(group) => group
                .renderables
                .iter()
                .try_for_each(|object| object.check_layout_limits(lines)),
            Self::Padding(padding) => {
                check_padding(padding.padding, lines)?;
                padding.renderable.check_layout_limits(lines)
            }
            Self::Rule(rule) => {
                // The characters are repeated once per output column before
                // truncation, so a transport carrying a huge string with a
                // tiny display width would expand to gigabytes at render.
                // Reject the expansion at decode: bytes bounded, display
                // width at least one (the constructor's own rule).
                check_size(Some(rule.characters.len() as i64))?;
                if crate::rich::cells::cell_len(&rule.characters) < 1 {
                    return Err(RichError::Document(
                        "'characters' argument must have a cell width of at least 1".to_owned(),
                    ));
                }
                if let Some(title) = &rule.title {
                    title.check_layout_limits(lines)?;
                }
                Ok(())
            }
        }
    }
}

fn edges(padding: [i64; 4]) -> Edges {
    Edges::new(padding[0], padding[1], padding[2], padding[3])
}

impl Document {
    /// An empty document.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a print call.
    pub fn push(&mut self, call: PrintCall) {
        self.prints.push(call);
    }

    /// Parse a JSON document; a foreign schema identifier is an error.
    pub fn from_json(json: &str) -> Result<Self, RichError> {
        let document: Self =
            serde_json::from_str(json).map_err(|error| RichError::Document(error.to_string()))?;
        document.check_layout_limits()?;
        Ok(document)
    }

    /// Reject layout sizes (widths, heights, padding, leading, ratios, tab
    /// sizes) outside `0..=`[`MAX_LAYOUT_SIZE`]: a document is untrusted input
    /// and a huge size would make rendering allocate without bound.
    ///
    /// Vertical expansion (padding top and bottom, explicit heights, and table
    /// row leading) is also bounded across the whole document by
    /// [`MAX_LAYOUT_LINES`], since nested or repeated layout would otherwise
    /// multiply a small document into a huge render.
    pub fn check_layout_limits(&self) -> Result<(), RichError> {
        let mut lines = 0;
        for print in &self.prints {
            check_size(print.width.map(as_i64))?;
            check_size(print.height.map(as_i64))?;
            add_lines(&mut lines, print.height.map_or(0, as_i64))?;
            for object in &print.objects {
                object.check_layout_limits(&mut lines)?;
            }
        }
        Ok(())
    }

    /// Serialize to compact JSON.
    pub fn to_json(&self) -> Result<String, RichError> {
        serde_json::to_string(self).map_err(|error| RichError::Document(error.to_string()))
    }

    /// Replay `prints[range]` onto `console`.
    pub fn print_to(&self, console: &mut Console, range: Range<usize>) -> Result<(), RichError> {
        let end = range.end.min(self.prints.len());
        let start = range.start.min(end);
        for call in &self.prints[start..end] {
            call.print_to(console)?;
        }
        Ok(())
    }

    /// Render every print call on a fresh console for `target`.
    pub fn render(&self, target: &RenderTarget) -> Result<String, RichError> {
        self.render_range(target, 0..self.prints.len())
    }

    /// Render `prints[range]` on a fresh console for `target`.
    pub fn render_range(
        &self,
        target: &RenderTarget,
        range: Range<usize>,
    ) -> Result<String, RichError> {
        let mut config = ConsoleConfig::new(target.width);
        config.is_terminal = target.is_terminal;
        let encoder = AnsiEncoder {
            color_system: target.color_system,
            no_color: target.no_color,
            is_terminal: target.is_terminal,
        };
        self.render_with(config, &encoder, range)
    }

    /// Render `prints[range]` on a console built from `config`, encoded with
    /// `encoder`.
    pub fn render_with(
        &self,
        config: ConsoleConfig,
        encoder: &dyn Encoder,
        range: Range<usize>,
    ) -> Result<String, RichError> {
        let mut console = Console::new(config);
        self.print_to(&mut console, range)?;
        Ok(console.export(encoder))
    }
}

impl PrintCall {
    /// A call with `Console.print`'s default keyword arguments.
    #[must_use]
    pub fn new(objects: Vec<DocRenderable>) -> Self {
        Self {
            objects,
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

    /// The keyword arguments as [`PrintOptions`].
    #[must_use]
    pub fn print_options(&self) -> PrintOptions {
        PrintOptions {
            sep: self.sep.clone(),
            end: self.end.clone(),
            style: self.style.clone().map(StyleRef::Name),
            justify: self.justify,
            overflow: self.overflow,
            no_wrap: self.no_wrap,
            emoji: self.emoji,
            markup: self.markup,
            highlight: self.highlight,
            width: self.width,
            height: self.height,
            crop: self.crop,
            soft_wrap: self.soft_wrap,
            new_line_start: self.new_line_start,
        }
    }

    /// Build the objects and print them onto `console`.
    pub fn print_to(&self, console: &mut Console) -> Result<(), RichError> {
        let objects: Vec<Box<dyn Renderable>> = self
            .objects
            .iter()
            .map(DocRenderable::build)
            .collect::<Result<_, _>>()?;
        let refs: Vec<&dyn Renderable> = objects.iter().map(AsRef::as_ref).collect();
        console.print(&refs, &self.print_options())
    }
}

impl DocRenderable {
    /// A markup string object.
    #[must_use]
    pub fn markup(markup: impl Into<String>) -> Self {
        Self::Str(DocStr {
            markup: markup.into(),
        })
    }

    /// Build the native renderable.
    pub fn build(&self) -> Result<Box<dyn Renderable>, RichError> {
        Ok(match self {
            Self::Str(value) => Box::new(value.markup.clone()),
            Self::Text(text) => Box::new(text.build()),
            Self::Table(table) => Box::new(table.build()?),
            Self::Panel(panel) => Box::new(panel.build()?),
            Self::Group(group) => Box::new(Group {
                renderables: group
                    .renderables
                    .iter()
                    .map(Self::build)
                    .collect::<Result<_, _>>()?,
                fit: group.fit,
            }),
            Self::Padding(padding) => Box::new(Padding {
                renderable: padding.renderable.build()?,
                pad: edges(padding.padding),
                style: style_ref(&padding.style),
                expand: padding.expand,
            }),
            Self::Rule(rule) => Box::new(rule.build()?),
        })
    }

    /// Build a title/caption, which must be a `str` or `text`.
    fn build_text_type(&self) -> Result<TextType, RichError> {
        match self {
            Self::Str(value) => Ok(TextType::Markup(value.markup.clone())),
            Self::Text(text) => Ok(TextType::Text(text.build())),
            _ => Err(RichError::Document(
                "titles, subtitles, and captions must be str or text".to_string(),
            )),
        }
    }
}

impl DocText {
    /// Plain text with `Text()` defaults.
    #[must_use]
    pub fn new(plain: impl Into<String>) -> Self {
        Self {
            plain: plain.into(),
            style: Some(String::new()),
            spans: Vec::new(),
            justify: None,
            overflow: None,
            no_wrap: None,
            end: "\n".to_string(),
            tab_size: None,
        }
    }

    /// Build the native [`Text`].
    #[must_use]
    pub fn build(&self) -> Text {
        let mut text = Text::with_style(&self.plain, style_ref(&self.style));
        text.justify = self.justify;
        text.overflow = self.overflow;
        text.no_wrap = self.no_wrap;
        text.end = self.end.clone();
        text.tab_size = self.tab_size;
        text.set_spans(
            self.spans
                .iter()
                .map(|(start, end, style)| Span::new(*start, *end, style.as_str()))
                .collect(),
        );
        text
    }
}

impl Default for DocTable {
    /// `Table()` defaults.
    fn default() -> Self {
        Self {
            title: None,
            caption: None,
            title_style: None,
            caption_style: None,
            title_justify: Justify::Center,
            caption_justify: Justify::Center,
            box_style: Some(BoxStyle::HeavyHead),
            safe_box: None,
            show_header: true,
            show_footer: false,
            show_edge: true,
            show_lines: false,
            leading: 0,
            header_style: Some("table.header".to_string()),
            footer_style: Some("table.footer".to_string()),
            border_style: None,
            style: Some("none".to_string()),
            row_styles: Vec::new(),
            pad_edge: true,
            expand: false,
            width: None,
            min_width: None,
            padding: [0, 1, 0, 1],
            collapse_padding: false,
            highlight: false,
            columns: Vec::new(),
            rows: Vec::new(),
        }
    }
}

impl DocTable {
    /// Build the native [`Table`] (`Table(...)`, `add_column`, `add_row`).
    pub fn build(&self) -> Result<Table, RichError> {
        let mut table = Table::new();
        table.title = self
            .title
            .as_ref()
            .map(|t| t.build_text_type())
            .transpose()?;
        table.caption = self
            .caption
            .as_ref()
            .map(|t| t.build_text_type())
            .transpose()?;
        table.width = self.width;
        table.min_width = self.min_width;
        table.box_style = self.box_style;
        table.padding = edges(self.padding);
        table.collapse_padding = self.collapse_padding;
        table.pad_edge = self.pad_edge;
        table.expand = self.expand;
        table.show_header = self.show_header;
        table.show_footer = self.show_footer;
        table.show_edge = self.show_edge;
        table.show_lines = self.show_lines;
        table.leading = self.leading;
        table.style = style_ref(&self.style);
        table.row_styles = self
            .row_styles
            .iter()
            .map(|s| StyleRef::Name(s.clone()))
            .collect();
        table.header_style = style_ref(&self.header_style);
        table.footer_style = style_ref(&self.footer_style);
        table.border_style = self.border_style.clone().map(StyleRef::Name);
        table.title_style = self.title_style.clone().map(StyleRef::Name);
        table.caption_style = self.caption_style.clone().map(StyleRef::Name);
        table.title_justify = self.title_justify;
        table.caption_justify = self.caption_justify;
        table.highlight = self.highlight;
        for column in &self.columns {
            let mut native = Column::new(column.header.build()?);
            native.footer = column.footer.build()?;
            native.header_style = style_ref(&column.header_style);
            native.footer_style = style_ref(&column.footer_style);
            native.style = style_ref(&column.style);
            native.justify = column.justify;
            native.vertical = column.vertical;
            native.overflow = column.overflow;
            native.width = column.width;
            native.min_width = column.min_width;
            native.max_width = column.max_width;
            native.ratio = column.ratio;
            native.no_wrap = column.no_wrap;
            native.highlight = column.highlight;
            table.add_column(native);
        }
        for row in &self.rows {
            let cells = row
                .cells
                .iter()
                .map(DocRenderable::build)
                .collect::<Result<_, _>>()?;
            table.add_row(
                cells,
                Row {
                    style: row.style.clone().map(StyleRef::Name),
                    end_section: row.end_section,
                },
            );
        }
        Ok(table)
    }
}

impl DocColumn {
    /// A column with `Table.add_column` defaults.
    #[must_use]
    pub fn new(header: DocRenderable) -> Self {
        Self {
            header,
            footer: DocRenderable::markup(""),
            justify: Justify::Left,
            vertical: VerticalAlign::Top,
            overflow: Overflow::Ellipsis,
            width: None,
            min_width: None,
            max_width: None,
            ratio: None,
            no_wrap: false,
            style: Some(String::new()),
            header_style: Some(String::new()),
            footer_style: Some(String::new()),
            highlight: false,
        }
    }
}

impl DocRow {
    /// A row with no style.
    #[must_use]
    pub fn new(cells: Vec<DocRenderable>) -> Self {
        Self {
            cells,
            style: None,
            end_section: false,
        }
    }
}

impl DocPanel {
    /// A panel with `Panel(...)` defaults.
    #[must_use]
    pub fn new(renderable: DocRenderable) -> Self {
        Self {
            renderable: Box::new(renderable),
            box_style: BoxStyle::Rounded,
            title: None,
            title_align: AlignMethod::Center,
            subtitle: None,
            subtitle_align: AlignMethod::Center,
            safe_box: None,
            expand: true,
            style: Some("none".to_string()),
            border_style: Some("none".to_string()),
            width: None,
            height: None,
            padding: [0, 1, 0, 1],
            highlight: false,
        }
    }

    /// Build the native [`Panel`].
    pub fn build(&self) -> Result<Panel, RichError> {
        let mut panel = Panel::new(self.renderable.build()?);
        panel.box_style = self.box_style;
        panel.title = self
            .title
            .as_ref()
            .map(|t| t.build_text_type())
            .transpose()?;
        panel.title_align = self.title_align;
        panel.subtitle = self
            .subtitle
            .as_ref()
            .map(|t| t.build_text_type())
            .transpose()?;
        panel.subtitle_align = self.subtitle_align;
        panel.expand = self.expand;
        panel.style = style_ref(&self.style);
        panel.border_style = style_ref(&self.border_style);
        panel.width = self.width;
        panel.height = self.height;
        panel.padding = edges(self.padding);
        panel.highlight = self.highlight;
        Ok(panel)
    }
}

impl Default for DocRule {
    fn default() -> Self {
        Self::new()
    }
}

impl DocRule {
    /// A rule with `Rule(...)` defaults: no title, `"─"` characters, no
    /// style (an unstyled rule, matching the encoder's `style: null`),
    /// `"\n"` end, centered title.
    #[must_use]
    pub fn new() -> Self {
        Self {
            title: None,
            characters: "─".to_owned(),
            style: None,
            end: "\n".to_owned(),
            align: AlignMethod::Center,
        }
    }

    /// Build the native [`Rule`]. A `None` style builds an unstyled rule —
    /// the Python encoder's `Rule(style=None)` — not the native default's
    /// theme `rule.line`, exactly like every other renderable's `None`.
    pub fn build(&self) -> Result<Rule, RichError> {
        let mut rule = Rule::new()
            .with_characters(self.characters.clone())
            .with_end(self.end.clone())
            .with_style(style_ref(&self.style))
            .with_align(self.align);
        if let Some(title) = &self.title {
            rule = rule.with_title(title.build_text_type()?);
        }
        Ok(rule)
    }
}

#[cfg(test)]
mod tests {

    /// The `aiperf.console-document/1` transport carries rules, and the
    /// JSON shape matches the parity encoder's `rule` arm field for field.
    #[test]
    fn rule_round_trips_through_the_document_transport() {
        let mut rule = DocRule::new();
        rule.title = Some(Box::new(DocRenderable::markup("Caveats")));
        rule.style = Some("dim".to_owned());
        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::Rule(rule)]));
        let json: serde_json::Value =
            serde_json::from_str(&document.to_json().expect("encode")).expect("parse");
        assert_eq!(
            json["prints"][0]["objects"][0],
            serde_json::json!({
                "type": "rule",
                "title": {"type": "str", "markup": "Caveats"},
                "characters": "─",
                "style": "dim",
                "end": "\n",
                "align": "center",
            }),
            "{json}"
        );
        let decoded = Document::from_json(&document.to_json().expect("encode")).expect("decode");
        assert_eq!(decoded, document);
        // A `style: null` rule builds unstyled, matching the Python
        // encoder's `Rule(style=None)` — not the native default theme.
        let mut unstyled = Document::new();
        unstyled.push(PrintCall::new(vec![DocRenderable::Rule(DocRule::new())]));
        let rendered = unstyled
            .render(&RenderTarget {
                width: 40,
                color_system: Some(crate::rich::color::ColorSystem::Standard),
                no_color: false,
                is_terminal: true,
            })
            .expect("render");
        assert!(
            !rendered.contains("\x1b["),
            "a null style must render without SGR: {rendered:?}"
        );
    }

    #[test]
    fn oversized_layout_sizes_are_rejected_at_decode() {
        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::Padding(DocPadding {
            renderable: Box::new(DocRenderable::markup("x")),
            padding: [0, 200_000, 0, 0],
            style: None,
            expand: false,
        })]));
        let json = document.to_json().unwrap();
        assert!(Document::from_json(&json).is_err());

        let mut negative = Document::new();
        let mut panel = DocPanel::new(DocRenderable::markup("x"));
        panel.width = Some(-1);
        negative.push(PrintCall::new(vec![DocRenderable::Panel(panel)]));
        assert!(Document::from_json(&negative.to_json().unwrap()).is_err());

        // Many in-range paddings still cannot multiply past the line budget.
        let mut amplified = Document::new();
        amplified.push(PrintCall::new(vec![DocRenderable::Group(DocGroup {
            renderables: (0..50)
                .map(|_| {
                    DocRenderable::Padding(DocPadding {
                        renderable: Box::new(DocRenderable::markup("x")),
                        padding: [MAX_LAYOUT_SIZE, 0, 0, 0],
                        style: None,
                        expand: false,
                    })
                })
                .collect(),
            fit: true,
        })]));
        assert!(Document::from_json(&amplified.to_json().unwrap()).is_err());

        let mut fine = Document::new();
        fine.push(PrintCall::new(vec![DocRenderable::markup("x")]));
        assert!(Document::from_json(&fine.to_json().unwrap()).is_ok());
    }

    #[test]
    fn table_leading_counts_every_body_row_gap_at_decode() {
        let table = |row_count| DocTable {
            show_header: false,
            leading: MAX_LAYOUT_SIZE,
            columns: vec![DocColumn::new(DocRenderable::markup(""))],
            rows: (0..row_count)
                .map(|_| DocRow::new(vec![DocRenderable::markup("x")]))
                .collect(),
            ..DocTable::default()
        };
        let document = |object| {
            let mut document = Document::new();
            document.push(PrintCall::new(vec![object]));
            document
        };

        // Seventeen gaps request 69,632 blank lines from a compact document.
        let oversized = document(DocRenderable::Table(table(18)));
        let error = Document::from_json(&oversized.to_json().unwrap()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("layout expands beyond 65536 lines"),
            "{error}"
        );

        // Sixteen gaps land exactly on the budget, including through nesting.
        let boundary = document(DocRenderable::Table(table(17)));
        assert_eq!(
            Document::from_json(&boundary.to_json().unwrap()).unwrap(),
            boundary
        );
        let nested = document(DocRenderable::Group(DocGroup {
            renderables: vec![DocRenderable::Table(table(17))],
            fit: true,
        }));
        assert_eq!(
            Document::from_json(&nested.to_json().unwrap()).unwrap(),
            nested
        );
    }
    use super::*;

    #[test]
    fn rejects_unknown_fields_and_schema() {
        let bad_field = r#"{"schema":"aiperf.console-document/1","prints":[],"extra":1}"#;
        assert!(Document::from_json(bad_field).is_err());
        let bad_schema = r#"{"schema":"other","prints":[]}"#;
        assert!(Document::from_json(bad_schema).is_err());
        assert!(Document::from_json(r#"{"prints":[]}"#).is_err());
        assert_eq!(
            Document::new().to_json().unwrap(),
            r#"{"schema":"aiperf.console-document/1","prints":[]}"#
        );
        let bad_variant_field = r#"{"type":"str","markup":"x","bogus":true}"#;
        assert!(serde_json::from_str::<DocRenderable>(bad_variant_field).is_err());
    }

    #[test]
    fn round_trips_programmatic_documents() {
        let mut table = DocTable::default();
        table
            .columns
            .push(DocColumn::new(DocRenderable::markup("Metric")));
        table
            .rows
            .push(DocRow::new(vec![DocRenderable::markup("ttft")]));
        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::Table(table)]));
        let json = document.to_json().unwrap();
        assert_eq!(Document::from_json(&json).unwrap(), document);
        let output = document
            .render(&RenderTarget {
                width: 40,
                color_system: None,
                no_color: false,
                is_terminal: false,
            })
            .unwrap();
        assert_eq!(
            output,
            "┏━━━━━━━━┓\n┃ Metric ┃\n┡━━━━━━━━┩\n│ ttft   │\n└────────┘\n"
        );
    }
}
