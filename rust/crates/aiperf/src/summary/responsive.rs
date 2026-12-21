// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native terminal-only summary compaction; recordings retain every column.

use std::borrow::Cow;

use aiperf_results::rich::console::{ConsoleConfig, PlainTextEncoder};
use aiperf_results::rich::document::{
    DocColumn, DocRenderable, DocRow, DocTable, Document, PrintCall,
};
use aiperf_results::rich::environment::ConsoleEnvironment;
use aiperf_results::rich::markup::{escape, escape_tags};
use aiperf_results::rich::text::Overflow;

/// A metrics table never compacts below the label and the first statistic.
const MIN_METRICS_COLUMNS: usize = 2;

/// Terminal geometry: valid positive COLUMNS, a probed size, then 80.
pub(crate) fn terminal_width(env: &ConsoleEnvironment) -> usize {
    env.columns
        .as_deref()
        .filter(|value| !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()))
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|width| *width > 0)
        .or(env.terminal_width.filter(|width| *width > 0))
        .unwrap_or(80)
}

/// Leave wide documents untouched; compact metrics tables on narrow terminals.
pub(super) fn document(document: &Document, width: usize) -> Cow<'_, Document> {
    if width >= 100 {
        return Cow::Borrowed(document);
    }
    let mut compact = document.clone();
    for print in &mut compact.prints {
        for object in &mut print.objects {
            compact_object(object, width);
        }
    }
    Cow::Owned(compact)
}

fn header(object: &DocRenderable) -> Option<&str> {
    match object {
        DocRenderable::Str(text) => Some(&text.markup),
        DocRenderable::Text(text) => Some(&text.plain),
        _ => None,
    }
}

/// A style that a markup tag must apply: absent, blank and `none` add nothing.
fn style_tag(style: Option<&str>) -> Option<&str> {
    style
        .map(str::trim)
        .filter(|style| !style.is_empty() && *style != "none")
}

fn styled(markup: String, style: Option<&str>) -> String {
    match style_tag(style) {
        Some(style) => format!("[{style}]{markup}[/]"),
        None => markup,
    }
}

/// Whether the backslash run ending `markup` consumes the tag appended after
/// it: an odd run escapes that tag, leaving it literal and the style unclosed.
fn escapes_following_tag(markup: &str) -> bool {
    let trailing = markup.chars().rev().take_while(|c| *c == '\\').count();
    trailing % 2 == 1
}

/// The markup that reproduces a cell inside a degraded line: its text on one
/// line, under its own style and its column's style (the table applies a
/// column style to every cell of that column).
fn cell_markup(object: &DocRenderable, column_style: Option<&str>) -> Option<String> {
    let (body, cell_style) = match object {
        // A label longer than 30 characters carries its unit on a second
        // line; a degraded line keeps the metric name and its value together.
        // The cell keeps its own markup verbatim, so a trailing backslash is
        // doubled only when the closing style tag follows it, exactly as a
        // `Text` cell's is; otherwise it would escape that tag.
        DocRenderable::Str(text) => {
            let mut body = text.markup.replace('\n', " ");
            if style_tag(column_style).is_some() && escapes_following_tag(&body) {
                body.push('\\');
            }
            (body, None)
        }
        DocRenderable::Text(text) => {
            let plain = text.plain.replace('\n', " ");
            let cell_style = text.style.as_deref();
            // A trailing backslash is doubled only when a closing tag follows
            // it; otherwise it would print as an extra `\`.
            let tagged = style_tag(cell_style).is_some() || style_tag(column_style).is_some();
            let escaped = if tagged {
                escape(&plain)
            } else {
                escape_tags(&plain)
            };
            (escaped, cell_style)
        }
        _ => return None,
    };
    Some(styled(styled(body, cell_style), column_style))
}

/// Whether `table` renders at `width` with every header and cell in full.
///
/// The renderer wraps a cell at word boundaries and truncates any word wider
/// than its column to `…`, so a render that adds no `…` named every metric
/// and printed every value. This measures the table's own cells: a fixed
/// per-column budget cannot tell a 4-character value from a 12-character one,
/// or `Metric` from `(tokens/sec/user)`. The title wraps instead of eliding,
/// so it is left out of the probe.
fn legible(table: &DocTable, width: usize) -> bool {
    if width < min_table_width(table) {
        return false;
    }
    let authored: usize = table
        .columns
        .iter()
        .map(|column| &column.header)
        .chain(table.rows.iter().flat_map(|row| &row.cells))
        .filter_map(header)
        .map(|text| text.matches('…').count())
        .sum();
    let table = DocTable {
        title: None,
        caption: None,
        ..table.clone()
    };
    let mut probe = Document::new();
    probe.push(PrintCall::new(vec![DocRenderable::Table(table)]));
    probe
        .render_with(ConsoleConfig::new(width), &PlainTextEncoder, 0..1)
        .is_ok_and(|out| out.matches('…').count() <= authored)
}

/// The narrowest render in which every column keeps at least one content
/// cell. Below it a column's `…` is cropped away with the rest of the cell, so
/// the probe would read a grid of empty cells as legible.
fn min_table_width(table: &DocTable) -> usize {
    let columns = table.columns.len();
    let edge = if table.show_edge { 2 } else { 0 };
    let borders = if table.box_style.is_some() {
        columns.saturating_sub(1) + edge
    } else {
        0
    };
    let [_, right, _, left] = table.padding;
    let padding = left.max(0).saturating_add(right.max(0));
    let padding = usize::try_from(padding).unwrap_or(0);
    borders + columns * (padding + 1)
}

/// The style a column applies to each of its cells.
fn column_style(table: &DocTable, index: usize) -> Option<&str> {
    table
        .columns
        .get(index)
        .and_then(|column| column.style.as_deref())
}

fn remove_column(table: &mut DocTable, index: usize) {
    table.columns.remove(index);
    for row in &mut table.rows {
        if index < row.cells.len() {
            row.cells.remove(index);
        }
    }
}

fn compact_object(object: &mut DocRenderable, width: usize) {
    match object {
        DocRenderable::Table(table)
            if table
                .columns
                .first()
                .is_some_and(|column| header(&column.header) == Some("Metric")) =>
        {
            // Match the metrics schema, not titles or report-provided strings.
            // Remove columns from the end to preserve cell/header alignment.
            for index in (1..table.columns.len()).rev() {
                let name = header(&table.columns[index].header);
                let drop = matches!(name, Some("std" | "p90"))
                    || (width < 80 && matches!(name, Some("min" | "max")));
                if drop {
                    remove_column(table, index);
                }
            }
            // The width policy above has no floor: the renderer elides every
            // word wider than its column, so a narrow table could keep all its
            // columns and name no metric. Drop whole columns (weakest
            // statistic first) until every surviving cell renders in full; a
            // table that already does is left exactly as the policy made it.
            while table.columns.len() > MIN_METRICS_COLUMNS && !legible(table, width) {
                let last = table.columns.len() - 1;
                remove_column(table, last);
            }
            // The label and the first statistic still cannot render in full:
            // print one labelled value per row instead.
            if !legible(table, width) {
                let lines = key_value_lines(table);
                *object = lines;
            }
        }
        DocRenderable::Group(group) => {
            for child in &mut group.renderables {
                compact_object(child, width);
            }
        }
        DocRenderable::Padding(padding) => compact_object(&mut padding.renderable, width),
        DocRenderable::Panel(panel) => compact_object(&mut panel.renderable, width),
        _ => {}
    }
}

/// A metrics table whose label and first statistic cannot render in full
/// degrades to one `label: value (statistic)` line per row. The statistic is
/// named so the number is not read as the metric's only one.
///
/// The lines are the rows of a borderless, headerless one-column grid that
/// keeps the table's title, caption and their styles and justification, so
/// the title renders exactly as the table form would. Cells keep their
/// column's style, and the column folds rather than elides a word wider than
/// the terminal, so no value is lost.
fn key_value_lines(table: &DocTable) -> DocRenderable {
    let statistic = table
        .columns
        .get(1)
        .and_then(|column| header(&column.header));
    let rows = table
        .rows
        .iter()
        .filter_map(|row| {
            let label = row
                .cells
                .first()
                .and_then(|cell| cell_markup(cell, column_style(table, 0)))?;
            let value = row
                .cells
                .get(1)
                .and_then(|cell| cell_markup(cell, column_style(table, 1)));
            let line = match (value, statistic) {
                (Some(value), Some(statistic)) => format!("{label}: {value} ({statistic})"),
                (Some(value), None) => format!("{label}: {value}"),
                (None, _) => label,
            };
            Some(DocRow::new(vec![DocRenderable::markup(line)]))
        })
        .collect();
    let mut column = DocColumn::new(DocRenderable::markup(""));
    column.overflow = Overflow::Fold;
    DocRenderable::Table(DocTable {
        title: table.title.clone(),
        caption: table.caption.clone(),
        title_style: table.title_style.clone(),
        caption_style: table.caption_style.clone(),
        title_justify: table.title_justify,
        caption_justify: table.caption_justify,
        style: table.style.clone(),
        box_style: None,
        show_header: false,
        show_footer: false,
        show_edge: false,
        pad_edge: false,
        padding: [0, 0, 0, 0],
        collapse_padding: true,
        columns: vec![column],
        rows,
        ..DocTable::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::rich::color::ColorSystem;
    use aiperf_results::rich::document::{DocGroup, DocText, RenderTarget};
    use aiperf_results::rich::text::Justify;

    const STATISTICS: [&str; 8] = ["Metric", "avg", "min", "max", "p99", "p90", "p50", "std"];

    /// Rows shaped like the console exporter's (`console_txt/metrics.rs`): a
    /// header over 30 characters carries its unit on a second line, two
    /// labels share a long prefix, and values are `comma_fixed(v, 2)`.
    const EXPORTER_ROWS: [(&str, &str); 3] = [
        (
            "Output Token Throughput Per User\n(tokens/sec/user)",
            "13,824.00",
        ),
        ("Effective Decode Throughput (tokens/sec)", "1,234,567.89"),
        ("Effective Decode Concurrency (requests)", "12.25"),
    ];

    /// A metrics table with a long label and four-character statistics.
    fn metrics_document() -> Document {
        let mut table = DocTable {
            title: Some(Box::new(DocRenderable::markup(
                "NVIDIA AIPerf | LLM Metrics: Effective",
            ))),
            columns: STATISTICS
                .into_iter()
                .map(|name| DocColumn::new(DocRenderable::markup(name)))
                .collect(),
            ..DocTable::default()
        };
        table.rows.push(DocRow::new(
            [
                "Effective Concurrency (requests)",
                "2.00",
                "1.00",
                "3.00",
                "2.00",
                "2.00",
                "2.00",
                "0.50",
            ]
            .into_iter()
            .map(DocRenderable::markup)
            .collect(),
        ));
        let mut source = Document::new();
        source.push(PrintCall::new(vec![DocRenderable::Table(table)]));
        source
    }

    /// A metrics table built the way the console exporter builds one: a
    /// right-justified `cyan` label column and `green` statistic columns.
    fn exporter_document() -> Document {
        let title = DocRenderable::markup("NVIDIA AIPerf | LLM Metrics");
        let mut table = DocTable {
            title: Some(Box::new(title)),
            ..DocTable::default()
        };
        for (index, name) in STATISTICS.into_iter().enumerate() {
            let mut column = DocColumn::new(DocRenderable::markup(name));
            column.justify = Justify::Right;
            let style = if index == 0 { "cyan" } else { "green" };
            column.style = Some(style.to_owned());
            table.columns.push(column);
        }
        for (label, value) in EXPORTER_ROWS {
            let mut cells = vec![DocRenderable::markup(label)];
            for _ in 1..STATISTICS.len() {
                cells.push(DocRenderable::markup(value));
            }
            table.rows.push(DocRow::new(cells));
        }
        let mut source = Document::new();
        source.push(PrintCall::new(vec![DocRenderable::Table(table)]));
        source
    }

    fn rendered(document: &Document, width: usize) -> String {
        document
            .render(&RenderTarget {
                width,
                color_system: None,
                no_color: false,
                is_terminal: false,
            })
            .expect("render the compacted document")
    }

    fn rendered_in_color(document: &Document, width: usize) -> String {
        document
            .render(&RenderTarget {
                width,
                color_system: Some(ColorSystem::Standard),
                no_color: false,
                is_terminal: true,
            })
            .expect("render the compacted document in color")
    }

    fn without_whitespace(out: &str) -> String {
        out.chars().filter(|c| !c.is_whitespace()).collect()
    }

    fn table_of(compact: &Document) -> &DocTable {
        match &compact.prints[0].objects[0] {
            DocRenderable::Table(table) => table,
            DocRenderable::Group(group) => match &group.renderables[0] {
                DocRenderable::Table(table) => table,
                _ => panic!("expected a metrics table"),
            },
            _ => panic!("expected a metrics table"),
        }
    }

    /// The borderless grid of labelled lines a table degrades to, or `None`
    /// while it is still a table.
    fn degraded(compact: &Document) -> Option<&DocTable> {
        match &compact.prints[0].objects[0] {
            DocRenderable::Table(table) if table.box_style.is_none() => Some(table),
            _ => None,
        }
    }

    fn column_names(compact: &Document) -> Vec<&str> {
        table_of(compact)
            .columns
            .iter()
            .map(|column| header(&column.header).unwrap())
            .collect()
    }

    #[test]
    fn compaction_preserves_cell_alignment_and_the_source_document() {
        let mut table = DocTable {
            columns: STATISTICS
                .into_iter()
                .map(|name| DocColumn::new(DocRenderable::markup(name)))
                .collect(),
            ..DocTable::default()
        };
        table.rows.push(DocRow::new(
            STATISTICS.into_iter().map(DocRenderable::markup).collect(),
        ));
        let mut source = Document::new();
        source.push(PrintCall::new(vec![DocRenderable::Group(DocGroup {
            renderables: vec![DocRenderable::Table(table)],
            fit: true,
        })]));
        let original = source.clone();
        for (width, expected) in [
            (80, vec!["Metric", "avg", "min", "max", "p99", "p50"]),
            (60, vec!["Metric", "avg", "p99", "p50"]),
        ] {
            let compact = document(&source, width);
            assert_eq!(column_names(&compact), expected);
            assert_eq!(
                table_of(&compact).rows[0]
                    .cells
                    .iter()
                    .map(|cell| header(cell).unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
        }
        assert_eq!(source, original);
        assert!(matches!(document(&source, 100), Cow::Borrowed(_)));
    }

    /// The width policy alone decides every width at which the table renders
    /// in full; the legibility floor drops whole columns only below that. The
    /// fixture's label needs 11 content columns (`Concurrency`) and each
    /// statistic 4 (`2.00`), so four columns fit from 36, three from 29 and
    /// two from 22; the widths checked sit clear of those edges.
    #[test]
    fn wide_widths_keep_every_documented_column() {
        let source = metrics_document();
        let original = source.clone();
        for width in [100, 120, 200] {
            assert!(matches!(document(&source, width), Cow::Borrowed(_)));
        }
        for (width, expected) in [
            (99, vec!["Metric", "avg", "min", "max", "p99", "p50"]),
            (80, vec!["Metric", "avg", "min", "max", "p99", "p50"]),
            (79, vec!["Metric", "avg", "p99", "p50"]),
            (60, vec!["Metric", "avg", "p99", "p50"]),
            (40, vec!["Metric", "avg", "p99", "p50"]),
            (32, vec!["Metric", "avg", "p99"]),
            (25, vec!["Metric", "avg"]),
        ] {
            assert_eq!(
                column_names(&document(&source, width)),
                expected,
                "width {width}"
            );
        }
        assert!(degraded(&document(&source, 15)).is_some());
        assert_eq!(source, original);
    }

    /// Every header a narrow table keeps prints in full on the header row.
    /// The title (`LLM Metrics`) is not the header row, so it cannot stand in
    /// for an elided `Metric`.
    #[test]
    fn every_kept_header_renders_in_full() {
        let source = metrics_document();
        for width in 1..100 {
            let compact = document(&source, width);
            if degraded(&compact).is_some() {
                continue;
            }
            let out = rendered(&compact, width);
            let header_row = out
                .lines()
                .find(|line| line.starts_with('┃'))
                .unwrap_or_else(|| panic!("width {width}: no header row\n{out}"));
            for name in column_names(&compact) {
                assert!(
                    header_row.contains(name),
                    "width {width}: header {name:?} is elided\n{out}"
                );
            }
        }
    }

    /// The defect this guards: a fixed per-column budget let a narrow table
    /// keep columns whose label and values the renderer then elided, so
    /// `Effective Decode Throughput` and `Effective Decode Concurrency` both
    /// printed with the same truncated prefix, while a 12-character value
    /// printed as `1,23…`. At every
    /// width each metric name and value prints in full, as a table or as
    /// labelled lines.
    #[test]
    fn no_width_elides_a_metric_name_or_value() {
        let source = exporter_document();
        for width in 1..100 {
            let out = rendered(&document(&source, width), width);
            assert!(!out.contains('…'), "width {width}: a cell is elided\n{out}");
            let flat = without_whitespace(&out);
            for (label, value) in EXPORTER_ROWS {
                for word in label.split_whitespace().chain([value]) {
                    assert!(
                        flat.contains(word),
                        "width {width}: {word:?} is not shown in full\n{out}"
                    );
                }
            }
        }
    }

    /// One more terminal column never shows fewer statistics: every cell a
    /// narrower terminal printed in full, a wider one prints too.
    #[test]
    fn a_wider_terminal_never_shows_fewer_statistics() {
        let source = exporter_document();
        let shown = |width: usize| {
            let compact = document(&source, width);
            if degraded(&compact).is_some() {
                1
            } else {
                table_of(&compact).columns.len() - 1
            }
        };
        for width in 1..100 {
            assert!(
                shown(width) <= shown(width + 1),
                "width {width} shows {} statistics, width {} shows {}",
                shown(width),
                width + 1,
                shown(width + 1)
            );
        }
    }

    /// The label and the first statistic still cannot render in full: each
    /// row becomes one labelled value, with no grid of empty borders.
    #[test]
    fn a_table_that_cannot_fit_two_columns_degrades_to_labelled_lines() {
        let source = metrics_document();
        for width in [1, 5, 10, 17] {
            let compact = document(&source, width);
            let grid = degraded(&compact)
                .unwrap_or_else(|| panic!("width {width}: expected labelled lines"));
            assert_eq!(grid.rows.len(), 1, "width {width}: one line per row");
            let out = rendered(&compact, width);
            assert!(!out.contains('┏'), "width {width}: still a table\n{out}");
            assert!(!out.contains('│'), "width {width}: still a table\n{out}");
            let flat = without_whitespace(&out);
            assert!(
                flat.contains("EffectiveConcurrency(requests):2.00(avg)"),
                "width {width}: the metric and its value are not readable\n{out}"
            );
        }
    }

    /// A label whose unit sits on a second line still forms one
    /// `label: value (statistic)` line, and each part keeps its column style.
    #[test]
    fn a_labelled_line_keeps_the_metric_name_value_and_styles_together() {
        let source = exporter_document();
        let compact = document(&source, 10);
        let grid = degraded(&compact).expect("labelled lines");
        let lines: Vec<&str> = grid
            .rows
            .iter()
            .map(|row| header(&row.cells[0]).unwrap())
            .collect();
        assert_eq!(
            lines[0],
            "[cyan]Output Token Throughput Per User (tokens/sec/user)[/]: \
             [green]13,824.00[/] (avg)"
        );
        assert!(lines.iter().all(|line| !line.contains('\n')), "{lines:?}");
        let out = rendered_in_color(&compact, 10);
        assert!(out.contains("\x1b[36m"), "the label lost its cyan\n{out:?}");
        assert!(
            out.contains("\x1b[32m"),
            "the value lost its green\n{out:?}"
        );
    }

    /// The labelled lines keep the table's own title, title style and
    /// justification instead of restyling the title.
    #[test]
    fn labelled_lines_keep_the_table_title_and_its_style() {
        let mut source = exporter_document();
        if let DocRenderable::Table(table) = &mut source.prints[0].objects[0] {
            table.title_style = Some("italic".to_owned());
        }
        let compact = document(&source, 10);
        let grid = degraded(&compact).expect("labelled lines");
        assert_eq!(grid.title_style.as_deref(), Some("italic"));
        assert_eq!(grid.title_justify, Justify::Center);
        assert_eq!(
            grid.title.as_deref().and_then(header),
            Some("NVIDIA AIPerf | LLM Metrics")
        );
    }

    /// A `Text` cell followed by plain text, not a tag, prints a trailing
    /// backslash once, whether or not its column wraps it in a style.
    #[test]
    fn a_labelled_text_cell_prints_its_trailing_backslash_once() {
        for style in [None, Some("green")] {
            let mut value = DocColumn::new(DocRenderable::markup("avg"));
            value.style = style.map(str::to_owned);
            let mut table = DocTable {
                columns: vec![DocColumn::new(DocRenderable::markup("Metric")), value],
                ..DocTable::default()
            };
            table.rows.push(DocRow::new(vec![
                DocRenderable::markup("Cache Directory"),
                DocRenderable::Text(DocText::new("C:\\cache\\")),
            ]));
            let mut source = Document::new();
            source.push(PrintCall::new(vec![DocRenderable::Table(table)]));
            let compact = document(&source, 5);
            assert!(degraded(&compact).is_some(), "{style:?}: expected lines");
            let flat = without_whitespace(&rendered(&compact, 5));
            assert!(
                flat.contains("CacheDirectory:C:\\cache\\(avg)"),
                "{style:?}: {flat}"
            );
        }
    }

    /// A `Str` cell keeps its markup, so the line's own closing style tag
    /// follows it: a single trailing backslash there escapes that tag and
    /// prints `[/]` literally with the column style left unclosed. The cell
    /// must still print the backslashes it authored.
    #[test]
    fn a_labelled_markup_cell_does_not_escape_the_closing_style_tag() {
        // (authored, markup, printed) backslash counts.
        let cases = [(1usize, 2usize, 1usize), (2, 2, 1), (3, 4, 2), (0, 0, 0)];
        for (authored, markup, printed) in cases {
            let mut value = DocColumn::new(DocRenderable::markup("avg"));
            value.style = Some("green".to_owned());
            let mut table = DocTable {
                columns: vec![DocColumn::new(DocRenderable::markup("Metric")), value],
                ..DocTable::default()
            };
            let cell = format!("C:\\cache{}", "\\".repeat(authored));
            table.rows.push(DocRow::new(vec![
                DocRenderable::markup("Cache Directory"),
                DocRenderable::markup(cell),
            ]));
            let mut source = Document::new();
            source.push(PrintCall::new(vec![DocRenderable::Table(table)]));
            let compact = document(&source, 5);
            let grid = degraded(&compact).expect("labelled lines");
            let line = header(&grid.rows[0].cells[0]).unwrap();
            let close = "\\".repeat(markup);
            let expected = format!("Cache Directory: [green]C:\\cache{close}[/] (avg)");
            assert_eq!(line, expected, "{authored}: markup");
            let out = rendered(&compact, 5);
            assert!(!out.contains("[/]"), "{authored}: tag leaked\n{out}");
            let shown = "\\".repeat(printed);
            let expected = format!("CacheDirectory:C:\\cache{shown}(avg)");
            assert_eq!(without_whitespace(&out), expected, "{authored}: text");
        }
    }

    #[test]
    fn columns_precedes_probe_even_without_lines_or_colors() {
        let mut env = ConsoleEnvironment {
            columns: Some("60".to_owned()),
            terminal_width: Some(240),
            term: Some("dumb".to_owned()),
            ..ConsoleEnvironment::default()
        };
        assert_eq!(terminal_width(&env), 60);
        for invalid in ["0", "", "-60", "6O", " 60", "999999999999999999999999999"] {
            env.columns = Some(invalid.to_owned());
            assert_eq!(terminal_width(&env), 240, "{invalid}");
        }
        env.terminal_width = Some(0);
        assert_eq!(terminal_width(&env), 80);
    }
}
