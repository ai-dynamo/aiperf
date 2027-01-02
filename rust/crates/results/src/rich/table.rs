// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tables (the rich library): column width solving, cell padding, row
//! alignment, box drawing, and title/caption rendering.

use crate::rich::align::VerticalAlign;
use crate::rich::boxes::{BoxChars, BoxStyle, RowLevel};
use crate::rich::console::{Console, ConsoleOptions, RenderStrOptions};
use crate::rich::error::RichError;
use crate::rich::measure::Measurement;
use crate::rich::padding::{Edges, Padding};
use crate::rich::panel::TextType;
use crate::rich::ratio::{ratio_distribute, ratio_reduce};
use crate::rich::renderable::Renderable;
use crate::rich::segment::{Line, Segment, align_bottom, align_middle, align_top, set_shape};
use crate::rich::style::{Style, StyleRef};
use crate::rich::text::{Justify, Overflow};

/// A table column (`rich.table.Column`).
pub struct Column {
    /// Header renderable (default `""`).
    pub header: Box<dyn Renderable>,
    /// Footer renderable (default `""`).
    pub footer: Box<dyn Renderable>,
    /// Header style.
    pub header_style: StyleRef,
    /// Footer style.
    pub footer_style: StyleRef,
    /// Cell style.
    pub style: StyleRef,
    /// Cell justification (default left).
    pub justify: Justify,
    /// Vertical alignment (default top).
    pub vertical: VerticalAlign,
    /// Overflow method (default ellipsis).
    pub overflow: Overflow,
    /// Fixed content width.
    pub width: Option<i64>,
    /// Minimum content width.
    pub min_width: Option<i64>,
    /// Maximum content width.
    pub max_width: Option<i64>,
    /// Flexible ratio (requires an expanding table).
    pub ratio: Option<i64>,
    /// Disable wrapping.
    pub no_wrap: bool,
    /// Highlight string cells.
    pub highlight: bool,
    index: usize,
    cells: Vec<Box<dyn Renderable>>,
}

impl std::fmt::Debug for Column {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Column")
            .field("index", &self.index)
            .field("justify", &self.justify)
            .field("cells", &self.cells.len())
            .finish_non_exhaustive()
    }
}

impl Column {
    /// A column with Rich's `add_column` defaults.
    #[must_use]
    pub fn new(header: Box<dyn Renderable>) -> Self {
        Self {
            header,
            footer: Box::new(String::new()),
            header_style: StyleRef::none(),
            footer_style: StyleRef::none(),
            style: StyleRef::none(),
            justify: Justify::Left,
            vertical: VerticalAlign::Top,
            overflow: Overflow::Ellipsis,
            width: None,
            min_width: None,
            max_width: None,
            ratio: None,
            no_wrap: false,
            highlight: false,
            index: 0,
            cells: Vec::new(),
        }
    }

    fn is_flexible(&self) -> bool {
        self.ratio.is_some()
    }
}

/// Per-row options (`rich.table.Row`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    /// Row style.
    pub style: Option<StyleRef>,
    /// Draw a separator below this row.
    pub end_section: bool,
}

/// A console table (`rich.table.Table`).
pub struct Table {
    columns: Vec<Column>,
    rows: Vec<Row>,
    /// Title above the table.
    pub title: Option<TextType>,
    /// Caption below the table.
    pub caption: Option<TextType>,
    /// Fixed total width (implies expand).
    pub width: Option<i64>,
    /// Minimum total width.
    pub min_width: Option<i64>,
    /// Border characters, or `None` for no borders.
    pub box_style: Option<BoxStyle>,
    /// Cell padding (default `(0, 1)`).
    pub padding: Edges,
    /// Collapse adjacent padding.
    pub collapse_padding: bool,
    /// Pad the outer edge cells.
    pub pad_edge: bool,
    /// Expand to the available width.
    pub expand: bool,
    /// Show the header row.
    pub show_header: bool,
    /// Show the footer row.
    pub show_footer: bool,
    /// Draw the outer edge.
    pub show_edge: bool,
    /// Draw lines between rows.
    pub show_lines: bool,
    /// Blank lines between rows.
    pub leading: i64,
    /// Table style (default `"none"`).
    pub style: StyleRef,
    /// Alternating row styles.
    pub row_styles: Vec<StyleRef>,
    /// Header style (default `"table.header"`).
    pub header_style: StyleRef,
    /// Footer style (default `"table.footer"`).
    pub footer_style: StyleRef,
    /// Border style.
    pub border_style: Option<StyleRef>,
    /// Title style (default `"table.title"`).
    pub title_style: Option<StyleRef>,
    /// Caption style (default `"table.caption"`).
    pub caption_style: Option<StyleRef>,
    /// Title justification.
    pub title_justify: Justify,
    /// Caption justification.
    pub caption_justify: Justify,
    /// Highlight string cells by default.
    pub highlight: bool,
}

impl std::fmt::Debug for Table {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Table")
            .field("columns", &self.columns)
            .field("rows", &self.rows)
            .field("title", &self.title)
            .field("box_style", &self.box_style)
            .finish_non_exhaustive()
    }
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

/// A cell with its resolved style (`rich.table._Cell`).
struct Cell<'a> {
    style: Style,
    renderable: CellRenderable<'a>,
    vertical: VerticalAlign,
}

enum CellRenderable<'a> {
    Raw(&'a dyn Renderable),
    Padded(Padding<&'a dyn Renderable>),
}

impl Renderable for CellRenderable<'_> {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        match self {
            Self::Raw(renderable) => renderable.render(console, options),
            Self::Padded(padding) => padding.render(console, options),
        }
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        match self {
            Self::Raw(renderable) => renderable.measure(console, options),
            Self::Padded(padding) => padding.measure(console, options),
        }
    }
}

/// Shave the widest wrapable columns toward the next-widest until the
/// widths fit `max_width` (`Table._collapse_widths`). Non-wrapable columns
/// (fixed width or `no_wrap`) never shrink here; the result can still exceed
/// `max_width` when the wrapable columns alone cannot absorb the excess.
/// Widths include each column's padding.
#[must_use]
pub fn collapse_widths(widths: &[i64], wrapable: &[bool], max_width: i64) -> Vec<i64> {
    let mut widths = widths.to_vec();
    let mut total_width: i64 = widths.iter().sum();
    let mut excess_width = total_width - max_width;
    if wrapable.iter().any(|w| *w) {
        while total_width != 0 && excess_width > 0 {
            let max_column = widths
                .iter()
                .zip(wrapable)
                .filter(|(_, allow)| **allow)
                .map(|(width, _)| *width)
                .max()
                .unwrap_or(0);
            let second_max_column = widths
                .iter()
                .zip(wrapable)
                .map(|(width, allow)| {
                    if *allow && *width != max_column {
                        *width
                    } else {
                        0
                    }
                })
                .max()
                .unwrap_or(0);
            let column_difference = max_column - second_max_column;
            let ratios: Vec<i64> = widths
                .iter()
                .zip(wrapable)
                .map(|(width, allow)| i64::from(*width == max_column && *allow))
                .collect();
            if !ratios.iter().any(|r| *r != 0) || column_difference == 0 {
                break;
            }
            let max_reduce = vec![excess_width.min(column_difference); widths.len()];
            widths = ratio_reduce(excess_width, &ratios, &max_reduce, &widths);
            total_width = widths.iter().sum();
            excess_width = total_width - max_width;
        }
    }
    widths
}

/// The shrinking step of `Table._calculate_column_widths` for a table wider
/// than `max_width`: [`collapse_widths`], then an even [`ratio_reduce`]
/// across every column for whatever excess remains. Returns `widths`
/// unchanged when they already fit. Widths include each column's padding.
#[must_use]
pub fn shrink_column_widths(widths: &[i64], wrapable: &[bool], max_width: i64) -> Vec<i64> {
    let mut widths = collapse_widths(widths, wrapable, max_width);
    let table_width: i64 = widths.iter().sum();
    if table_width > max_width {
        let excess_width = table_width - max_width;
        widths = ratio_reduce(excess_width, &vec![1; widths.len()], &widths, &widths);
    }
    widths
}

impl Table {
    /// An empty table with Rich's defaults (`HEAVY_HEAD` box, `(0, 1)` padding).
    #[must_use]
    pub fn new() -> Self {
        Self {
            columns: Vec::new(),
            rows: Vec::new(),
            title: None,
            caption: None,
            width: None,
            min_width: None,
            box_style: Some(BoxStyle::HeavyHead),
            padding: Edges::symmetric(0, 1),
            collapse_padding: false,
            pad_edge: true,
            expand: false,
            show_header: true,
            show_footer: false,
            show_edge: true,
            show_lines: false,
            leading: 0,
            style: StyleRef::Name("none".to_string()),
            row_styles: Vec::new(),
            header_style: StyleRef::Name("table.header".to_string()),
            footer_style: StyleRef::Name("table.footer".to_string()),
            border_style: None,
            title_style: None,
            caption_style: None,
            title_justify: Justify::Center,
            caption_justify: Justify::Center,
            highlight: false,
        }
    }

    /// A borderless, headerless layout table (`Table.grid`).
    #[must_use]
    pub fn grid() -> Self {
        Self {
            box_style: None,
            padding: Edges::all(0),
            collapse_padding: true,
            show_header: false,
            show_footer: false,
            show_edge: false,
            pad_edge: false,
            ..Self::new()
        }
    }

    /// The columns.
    #[must_use]
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    /// The rows.
    #[must_use]
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Append a column (`Table.add_column`); its index is assigned here.
    pub fn add_column(&mut self, mut column: Column) {
        column.index = self.columns.len();
        self.columns.push(column);
    }

    /// Append a row (`Table.add_row`). Missing cells become `""`; extra
    /// cells add default columns.
    pub fn add_row(&mut self, cells: Vec<Box<dyn Renderable>>, row: Row) {
        let column_count = self.columns.len();
        let mut cells: Vec<Option<Box<dyn Renderable>>> = cells.into_iter().map(Some).collect();
        if cells.len() < column_count {
            cells.resize_with(column_count, || None);
        }
        for (index, cell) in cells.into_iter().enumerate() {
            if index == self.columns.len() {
                let mut column = Column::new(Box::new(String::new()));
                column.index = index;
                column.highlight = self.highlight;
                for _ in &self.rows {
                    column
                        .cells
                        .push(Box::new(crate::rich::text::Text::new("")));
                }
                self.columns.push(column);
            }
            let renderable = cell.unwrap_or_else(|| Box::new(String::new()));
            self.columns[index].cells.push(renderable);
        }
        self.rows.push(row);
    }

    fn is_expand(&self) -> bool {
        self.expand || self.width.is_some()
    }

    fn box_chars(&self) -> Option<BoxChars> {
        self.box_style.map(BoxStyle::chars)
    }

    fn extra_width(&self) -> i64 {
        let mut width = 0;
        if self.box_style.is_some() && self.show_edge {
            width += 2;
        }
        if self.box_style.is_some() {
            width += self.columns.len() as i64 - 1;
        }
        width
    }

    fn row_style(&self, console: &Console, index: usize) -> Result<Style, RichError> {
        let mut style = Style::null();
        if !self.row_styles.is_empty() {
            style =
                style.combine(&console.get_style(&self.row_styles[index % self.row_styles.len()])?);
        }
        if let Some(row_style) = &self.rows[index].style {
            style = style.combine(&console.get_style(row_style)?);
        }
        Ok(style)
    }

    fn padding_width(&self, column_index: usize) -> i64 {
        let Edges { right, left, .. } = self.padding;
        let left = if self.collapse_padding && column_index > 0 {
            (left - right).max(0)
        } else {
            left
        };
        left + right
    }

    fn cells<'a>(
        &self,
        console: &Console,
        column_index: usize,
        column: &'a Column,
    ) -> Result<Vec<Cell<'a>>, RichError> {
        let first_column = column_index == 0;
        let last_column = column_index + 1 == self.columns.len();
        let padding_for = |first_row: bool, last_row: bool| -> Edges {
            let Edges {
                mut top,
                mut right,
                mut bottom,
                mut left,
            } = self.padding;
            if self.collapse_padding {
                if !first_column {
                    left = (left - right).max(0);
                }
                if !last_row {
                    bottom = (top - bottom).max(0);
                }
            }
            if !self.pad_edge {
                if first_column {
                    left = 0;
                }
                if last_column {
                    right = 0;
                }
                if first_row {
                    top = 0;
                }
                if last_row {
                    bottom = 0;
                }
            }
            Edges::new(top, right, bottom, left)
        };
        let mut raw: Vec<(Style, &'a dyn Renderable)> = Vec::new();
        if self.show_header {
            let style = console
                .get_style(&self.header_style)?
                .combine(&console.get_style(&column.header_style)?);
            raw.push((style, column.header.as_ref()));
        }
        let cell_style = console.get_style(&column.style)?;
        for cell in &column.cells {
            raw.push((cell_style.clone(), cell.as_ref()));
        }
        if self.show_footer {
            let style = console
                .get_style(&self.footer_style)?
                .combine(&console.get_style(&column.footer_style)?);
            raw.push((style, column.footer.as_ref()));
        }
        let count = raw.len();
        let any_padding = self.padding.any();
        Ok(raw
            .into_iter()
            .enumerate()
            .map(|(index, (style, renderable))| Cell {
                style,
                renderable: if any_padding {
                    CellRenderable::Padded(Padding::new(
                        renderable,
                        padding_for(index == 0, index + 1 == count),
                    ))
                } else {
                    CellRenderable::Raw(renderable)
                },
                vertical: column.vertical,
            })
            .collect())
    }

    fn measure_column(
        &self,
        console: &Console,
        options: &ConsoleOptions,
        column: &Column,
    ) -> Result<Measurement, RichError> {
        let max_width = options.max_width;
        if max_width < 1 {
            return Ok(Measurement::new(0, 0));
        }
        let padding_width = self.padding_width(column.index);
        if let Some(width) = column.width {
            return Ok(
                Measurement::new(width + padding_width, width + padding_width)
                    .with_maximum(max_width),
            );
        }
        let mut min_widths: Vec<i64> = Vec::new();
        let mut max_widths: Vec<i64> = Vec::new();
        for cell in self.cells(console, column.index, column)? {
            let measurement = Measurement::get(console, options, &cell.renderable)?;
            min_widths.push(measurement.minimum);
            max_widths.push(measurement.maximum);
        }
        let measurement = Measurement::new(
            min_widths.iter().copied().max().unwrap_or(1),
            max_widths.iter().copied().max().unwrap_or(max_width),
        )
        .with_maximum(max_width);
        Ok(measurement.clamp(
            column.min_width.map(|width| width + padding_width),
            column.max_width.map(|width| width + padding_width),
        ))
    }

    fn calculate_column_widths(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<i64>, RichError> {
        let max_width = options.max_width;
        let columns = &self.columns;
        let width_ranges: Vec<Measurement> = columns
            .iter()
            .map(|column| self.measure_column(console, options, column))
            .collect::<Result<_, _>>()?;
        let mut widths: Vec<i64> = width_ranges
            .iter()
            .map(|range| if range.maximum != 0 { range.maximum } else { 1 })
            .collect();
        let extra_width = self.extra_width();
        if self.is_expand() {
            let ratios: Vec<i64> = columns
                .iter()
                .filter(|column| column.is_flexible())
                .map(|column| column.ratio.unwrap_or(0))
                .collect();
            if ratios.iter().any(|ratio| *ratio != 0) {
                let fixed_widths: Vec<i64> = width_ranges
                    .iter()
                    .zip(columns)
                    .map(|(range, column)| {
                        if column.is_flexible() {
                            0
                        } else {
                            range.maximum
                        }
                    })
                    .collect();
                let flex_minimum: Vec<i64> = columns
                    .iter()
                    .filter(|column| column.is_flexible())
                    .map(|column| {
                        column.width.filter(|w| *w != 0).unwrap_or(1)
                            + self.padding_width(column.index)
                    })
                    .collect();
                let flexible_width = max_width - fixed_widths.iter().sum::<i64>();
                let flex_widths = ratio_distribute(flexible_width, &ratios, Some(&flex_minimum));
                let mut iter_flex = flex_widths.into_iter();
                for (index, column) in columns.iter().enumerate() {
                    if column.is_flexible() {
                        widths[index] = fixed_widths[index] + iter_flex.next().unwrap_or(0);
                    }
                }
            }
        }
        let mut table_width: i64 = widths.iter().sum();
        if table_width > max_width {
            let wrapable: Vec<bool> = columns
                .iter()
                .map(|column| column.width.is_none() && !column.no_wrap)
                .collect();
            widths = shrink_column_widths(&widths, &wrapable, max_width);
            table_width = widths.iter().sum();
            let width_ranges: Vec<Measurement> = widths
                .iter()
                .zip(columns)
                .map(|(width, column)| {
                    self.measure_column(console, &options.update_width(*width), column)
                })
                .collect::<Result<_, _>>()?;
            widths = width_ranges.iter().map(|range| range.maximum).collect();
        }
        let below_min = self
            .min_width
            .is_some_and(|min_width| table_width < min_width - extra_width);
        if (table_width < max_width && self.is_expand()) || below_min {
            let target = match self.min_width {
                None => max_width,
                Some(min_width) => (min_width - extra_width).min(max_width),
            };
            let pad_widths = ratio_distribute(target - table_width, &widths, None);
            widths = widths
                .iter()
                .zip(pad_widths)
                .map(|(width, pad)| width + pad)
                .collect();
        }
        Ok(widths)
    }

    fn render_annotation(
        &self,
        console: &Console,
        render_options: &ConsoleOptions,
        text: &TextType,
        style: StyleRef,
        justify: Justify,
    ) -> Result<Vec<Segment>, RichError> {
        let options = render_options.with_justify(Some(justify));
        match text {
            TextType::Markup(markup) => {
                let render_text = console.render_str(
                    markup,
                    &RenderStrOptions {
                        style,
                        highlight: Some(false),
                        ..RenderStrOptions::default()
                    },
                )?;
                console.render(&render_text, &options)
            }
            TextType::Text(text) => console.render(text, &options),
        }
    }

    fn render_body(
        &self,
        console: &Console,
        options: &ConsoleOptions,
        widths: &[i64],
    ) -> Result<Vec<Segment>, RichError> {
        let table_style = console.get_style(&self.style)?;
        let border_style = table_style
            .combine(&console.get_style(self.border_style.as_ref().unwrap_or(&StyleRef::none()))?);
        let column_cells: Vec<Vec<Cell<'_>>> = self
            .columns
            .iter()
            .enumerate()
            .map(|(index, column)| self.cells(console, index, column))
            .collect::<Result<_, _>>()?;
        let row_count = column_cells.iter().map(Vec::len).min().unwrap_or(0);
        let box_chars = self.box_chars().map(|chars| chars.substitute(options));
        let box_chars = match box_chars {
            Some(chars) if !self.show_header => Some(chars.plain_headed()),
            other => other,
        };
        let border = Some(border_style.clone());
        let mut out: Vec<Segment> = Vec::new();
        let box_segments = box_chars.map(|chars| {
            let segment = |c: char| Segment::styled(c.to_string(), border.clone());
            [
                (
                    segment(chars.head_left()),
                    segment(chars.head_right()),
                    segment(chars.head_vertical()),
                ),
                (
                    segment(chars.mid_left()),
                    segment(chars.mid_right()),
                    segment(chars.mid_vertical()),
                ),
                (
                    segment(chars.foot_left()),
                    segment(chars.foot_right()),
                    segment(chars.foot_vertical()),
                ),
            ]
        });
        if let Some(chars) = &box_chars
            && self.show_edge
        {
            out.push(Segment::styled(chars.top_line(widths), border.clone()));
            out.push(Segment::line());
        }
        for index in 0..row_count {
            let first = index == 0;
            let last = index + 1 == row_count;
            let header_row = first && self.show_header;
            let footer_row = last && self.show_footer;
            let row = if !header_row && !footer_row {
                self.rows.get(index - usize::from(self.show_header))
            } else {
                None
            };
            let row_style = if header_row || footer_row {
                Style::null()
            } else {
                self.row_style(console, if self.show_header { index - 1 } else { index })?
            };
            let mut max_height = 1usize;
            let mut cells: Vec<Vec<Line>> = Vec::new();
            for ((width, column), column_cells) in
                widths.iter().zip(&self.columns).zip(&column_cells)
            {
                let cell = &column_cells[index];
                let render_options = options
                    .update_width(*width)
                    .with_justify(Some(column.justify))
                    .with_no_wrap(Some(column.no_wrap))
                    .with_overflow(Some(column.overflow))
                    .with_height(None)
                    .with_highlight(Some(column.highlight));
                let style = cell.style.combine(&row_style);
                let lines = console.render_lines(
                    &cell.renderable,
                    &render_options,
                    Some(&style),
                    true,
                    false,
                )?;
                max_height = max_height.max(lines.len());
                cells.push(lines);
            }
            let row_height = cells.iter().map(Vec::len).max().unwrap_or(0);
            let shaped: Vec<Vec<Line>> = cells
                .iter()
                .zip(widths)
                .zip(&column_cells)
                .map(|((cell_lines, width), column_cells)| {
                    let cell = &column_cells[index];
                    let style = cell.style.combine(&row_style);
                    let vertical = if header_row {
                        VerticalAlign::Bottom
                    } else if footer_row {
                        VerticalAlign::Top
                    } else {
                        cell.vertical
                    };
                    let aligned = match vertical {
                        VerticalAlign::Top => align_top(cell_lines, *width, row_height, &style),
                        VerticalAlign::Middle => {
                            align_middle(cell_lines, *width, row_height, &style)
                        }
                        VerticalAlign::Bottom => {
                            align_bottom(cell_lines, *width, row_height, &style)
                        }
                    };
                    set_shape(&aligned, *width, Some(max_height), None)
                })
                .collect();
            if let (Some(chars), Some(box_segments)) = (&box_chars, &box_segments) {
                if last && self.show_footer {
                    out.push(Segment::styled(
                        chars.row_line(widths, RowLevel::Foot, self.show_edge),
                        border.clone(),
                    ));
                    out.push(Segment::line());
                }
                let (left, right, divider) = &box_segments[if first {
                    0
                } else if last {
                    2
                } else {
                    1
                }];
                let divider = if divider.text.trim().is_empty() {
                    let style = row_style
                        .background_style()
                        .combine(divider.style.as_ref().unwrap_or(&Style::null()));
                    Segment::styled(divider.text.clone(), Some(style))
                } else {
                    divider.clone()
                };
                for line_no in 0..max_height {
                    if self.show_edge {
                        out.push(left.clone());
                    }
                    for (cell_index, rendered_cell) in shaped.iter().enumerate() {
                        out.extend(rendered_cell[line_no].iter().cloned());
                        if cell_index + 1 != shaped.len() {
                            out.push(divider.clone());
                        }
                    }
                    if self.show_edge {
                        out.push(right.clone());
                    }
                    out.push(Segment::line());
                }
            } else {
                for line_no in 0..max_height {
                    for rendered_cell in &shaped {
                        out.extend(rendered_cell[line_no].iter().cloned());
                    }
                    out.push(Segment::line());
                }
            }
            if let Some(chars) = &box_chars
                && first
                && self.show_header
            {
                out.push(Segment::styled(
                    chars.row_line(widths, RowLevel::Head, self.show_edge),
                    border.clone(),
                ));
                out.push(Segment::line());
            }
            let end_section = row.is_some_and(|row| row.end_section);
            if let Some(chars) = &box_chars
                && (self.show_lines || self.leading != 0 || end_section)
                && !last
                && !(self.show_footer && index + 2 >= row_count)
                && !(self.show_header && header_row)
            {
                if self.leading != 0 {
                    let line = chars.row_line(widths, RowLevel::Mid, self.show_edge);
                    out.push(Segment::styled(
                        line.repeat(self.leading.max(0) as usize),
                        border.clone(),
                    ));
                } else {
                    out.push(Segment::styled(
                        chars.row_line(widths, RowLevel::Row, self.show_edge),
                        border.clone(),
                    ));
                }
                out.push(Segment::line());
            }
        }
        if let Some(chars) = &box_chars
            && self.show_edge
        {
            out.push(Segment::styled(chars.bottom_line(widths), border));
            out.push(Segment::line());
        }
        Ok(out)
    }
}

impl Renderable for Table {
    fn render(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Vec<Segment>, RichError> {
        if self.columns.is_empty() {
            return Ok(vec![Segment::line()]);
        }
        let max_width = self.width.unwrap_or(options.max_width);
        let extra_width = self.extra_width();
        let widths =
            self.calculate_column_widths(console, &options.update_width(max_width - extra_width))?;
        let table_width = widths.iter().sum::<i64>() + extra_width;
        let render_options = options
            .update_width(table_width)
            .with_highlight(Some(self.highlight))
            .with_height(None);
        let mut out = Vec::new();
        if let Some(title) = self.title.as_ref().filter(|title| title.is_set()) {
            let style = self
                .title_style
                .clone()
                .unwrap_or_else(|| "table.title".into());
            out.extend(self.render_annotation(
                console,
                &render_options,
                title,
                style,
                self.title_justify,
            )?);
        }
        out.extend(self.render_body(console, &render_options, &widths)?);
        if let Some(caption) = self.caption.as_ref().filter(|caption| caption.is_set()) {
            let style = self
                .caption_style
                .clone()
                .unwrap_or_else(|| "table.caption".into());
            out.extend(self.render_annotation(
                console,
                &render_options,
                caption,
                style,
                self.caption_justify,
            )?);
        }
        Ok(out)
    }

    fn measure(
        &self,
        console: &Console,
        options: &ConsoleOptions,
    ) -> Result<Option<Measurement>, RichError> {
        let max_width = self.width.unwrap_or(options.max_width);
        if max_width < 0 {
            return Ok(Some(Measurement::new(0, 0)));
        }
        let extra_width = self.extra_width();
        let max_width: i64 = self
            .calculate_column_widths(console, &options.update_width(max_width - extra_width))?
            .iter()
            .sum();
        let measurements: Vec<Measurement> = self
            .columns
            .iter()
            .map(|column| self.measure_column(console, &options.update_width(max_width), column))
            .collect::<Result<_, _>>()?;
        let minimum_width = measurements.iter().map(|m| m.minimum).sum::<i64>() + extra_width;
        let maximum_width = match self.width {
            None => measurements.iter().map(|m| m.maximum).sum::<i64>() + extra_width,
            Some(width) => width,
        };
        Ok(Some(
            Measurement::new(minimum_width, maximum_width).clamp(self.min_width, None),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{collapse_widths, shrink_column_widths};

    /// Oracle: `Table._collapse_widths` followed by the even
    /// `ratio_reduce` step of `Table._calculate_column_widths` (rich==14.1.0).
    #[test]
    fn shrink_column_widths_matches_rich() {
        assert_eq!(
            shrink_column_widths(&[2, 10, 41, 4], &[true; 4], 47),
            [2, 10, 31, 4]
        );
        assert_eq!(shrink_column_widths(&[18, 31], &[true, true], 60), [18, 31]);
        assert_eq!(
            shrink_column_widths(&[30, 30, 10], &[true, true, false], 20),
            [5, 5, 10]
        );
        assert_eq!(
            shrink_column_widths(&[5, 40, 40], &[false, true, true], 30),
            [5, 12, 13]
        );
        // Non-wrapable columns never shrink in the collapse step itself.
        assert_eq!(
            collapse_widths(&[30, 30, 10], &[true, true, false], 20),
            [5, 5, 10]
        );
    }
}
