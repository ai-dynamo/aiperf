// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming sweep table rendered through [`crate::rich`].
//!
//! Byte parity target: the oracle's `_render`,
//! which builds `Table(box=SIMPLE_HEAVY, show_header=True)` with
//! right-justified parameter/metric/trials columns and a centered `pareto`
//! column, then prints it through
//! `Console(file=buf, force_terminal=False, width=200)` (rich==14.1.0) and
//! strips trailing newlines. This module builds the same
//! [`crate::rich::table::Table`] and prints it through an
//! [`crate::rich::console::Console`] configured like that oracle console
//! (200 cells, not a terminal, markup and emoji enabled, UTF-8 sink), so
//! markup parsing, control-code stripping, tab expansion, word wrapping,
//! ellipsis overflow, and column-width collapse all come from the shared
//! rich port rather than a sweep-local copy. The [`SweepTableBox::Ascii2`]
//! variant swaps the box for `ASCII2` (the oracle's `_box_style` choice for a
//! non-UTF-8 sink); everything else is identical.
//!
//! # Error suppression
//!
//! Cells are plain strings and therefore console markup, exactly like the
//! oracle. Unbalanced markup (a close tag with nothing open, a close whose
//! name never opened) or a closed `[@handler=parameters]` tag whose
//! parameters fail `ast.literal_eval` raises `MarkupError` in the oracle's
//! `_render`; the oracle's cell callback swallows it, keeps the row, and
//! emits nothing. [`render_sweep_table`] reports every such render failure
//! as [`SweepTableMarkupError`] so the caller can mirror that: keep the row,
//! skip the emission. Because the row stays, a poisoned cell silences every
//! later block too, exactly like the oracle.

use crate::rich::boxes::BoxStyle;
use crate::rich::console::{Console, ConsoleConfig, PlainTextEncoder, PrintOptions};
use crate::rich::error::RichError;
use crate::rich::renderable::Renderable;
use crate::rich::table::{Column, Row, Table};
use crate::rich::text::{Justify, Overflow, Text};

/// Width of the Rich console the oracle renders into.
const RENDER_WIDTH: usize = 200;

/// Box glyph set chosen by the sink encoding (oracle `_box_style`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SweepTableBox {
    /// Space edges with a heavy header rule; used when the sink is UTF-8.
    SimpleHeavy,
    /// Portable `+`/`-`/`|` grid; used on narrower encodings.
    Ascii2,
}

impl SweepTableBox {
    fn rich_box(self) -> BoxStyle {
        match self {
            Self::SimpleHeavy => BoxStyle::SimpleHeavy,
            Self::Ascii2 => BoxStyle::Ascii2,
        }
    }
}

/// Horizontal cell justification supported by the sweep table.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SweepTableJustify {
    /// Parameter, metric, and trials columns.
    Right,
    /// The Pareto marker column.
    Center,
}

impl SweepTableJustify {
    fn rich_justify(self) -> Justify {
        match self {
            Self::Right => Justify::Right,
            Self::Center => Justify::Center,
        }
    }
}

/// One column of the sweep table.
#[derive(Clone, Debug)]
pub struct SweepTableColumn {
    /// Header text, parsed as console markup like every cell.
    pub header: String,
    /// Cell justification.
    pub justify: SweepTableJustify,
}

/// The render raised where the oracle's `_render` raises (in practice
/// `MarkupError` from unbalanced or malformed cell markup). The emission
/// must be skipped while the row is kept.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SweepTableMarkupError {
    /// Human-readable diagnosis carrying rich's error wording.
    pub message: String,
}

impl std::fmt::Display for SweepTableMarkupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for SweepTableMarkupError {}

impl From<RichError> for SweepTableMarkupError {
    fn from(error: RichError) -> Self {
        let message = match error {
            RichError::Markup(message) => message,
            other => other.to_string(),
        };
        Self { message }
    }
}

/// The oracle's sweep-table console: `Console(file=StringIO(),
/// force_terminal=False, width=200)` keeps Rich's defaults for markup,
/// emoji, and highlighting and reports a UTF-8 encoding.
fn oracle_console() -> Console {
    Console::new(ConsoleConfig {
        is_terminal: false,
        ..ConsoleConfig::new(RENDER_WIDTH)
    })
}

/// `Text.wrap` for the console log path (`justify="default"`,
/// `overflow="fold"`, `no_wrap=False`, tab size 8): word-wrap one physical
/// line to `width` cells, folding over-long words into `width`-cell
/// continuation lines, and return each wrapped piece's plain text.
/// Justify `"default"` pads nothing, so pieces keep their content width.
pub fn fold_line_to_width(text: &str, width: usize) -> Vec<String> {
    let console = oracle_console();
    let width = i64::try_from(width).unwrap_or(i64::MAX);
    // Unstyled text with the default justify cannot hit a style lookup, so
    // the wrap is infallible here; fall back to the unwrapped line anyway
    // rather than dropping content.
    match Text::new(text).wrap(
        &console,
        width,
        Some(Justify::Default),
        Some(Overflow::Fold),
        8,
        Some(false),
    ) {
        Ok(lines) => lines.iter().map(|line| line.plain().to_owned()).collect(),
        Err(_) => vec![text.to_owned()],
    }
}

/// Render the accumulated sweep table to a string (no trailing newline),
/// byte-identical to the oracle's `Console(width=200).print(table)` followed
/// by `rstrip("\n")`.
///
/// # Errors
///
/// [`SweepTableMarkupError`] when rendering fails — the oracle's `_render`
/// raises `MarkupError` in the same situations, and the orchestrator
/// suppresses the emission while keeping the row.
pub fn render_sweep_table(
    columns: &[SweepTableColumn],
    rows: &[Vec<String>],
    box_style: SweepTableBox,
) -> Result<String, SweepTableMarkupError> {
    if columns.is_empty() {
        return Ok(String::new());
    }
    let mut table = Table::new();
    table.box_style = Some(box_style.rich_box());
    table.show_header = true;
    for column in columns {
        let mut rich_column = Column::new(Box::new(column.header.clone()));
        rich_column.justify = column.justify.rich_justify();
        table.add_column(rich_column);
    }
    for row in rows {
        let cells: Vec<Box<dyn Renderable>> = row
            .iter()
            .map(|cell| Box::new(cell.clone()) as Box<dyn Renderable>)
            .collect();
        table.add_row(cells, Row::default());
    }
    let mut console = oracle_console();
    console.print(&[&table], &PrintOptions::default())?;
    let rendered = console.export(&PlainTextEncoder);
    Ok(rendered.trim_end_matches('\n').to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(header: &str, justify: SweepTableJustify) -> SweepTableColumn {
        SweepTableColumn {
            header: header.to_owned(),
            justify,
        }
    }

    fn headline_columns(params: &[&str], pareto: bool) -> Vec<SweepTableColumn> {
        let mut columns: Vec<SweepTableColumn> = params
            .iter()
            .map(|name| column(name, SweepTableJustify::Right))
            .collect();
        for metric in [
            "output_token_throughput",
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
        ] {
            columns.push(column(metric, SweepTableJustify::Right));
        }
        columns.push(column("trials", SweepTableJustify::Right));
        if pareto {
            columns.push(column("pareto", SweepTableJustify::Center));
        }
        columns
    }

    /// Build an oracle SIMPLE_HEAVY expected block without trailing source
    /// whitespace (the pre-commit trim hook would otherwise eat the trailing
    /// pad cells inside string literals).
    fn heavy_fixture(width: usize, lines: &[&str]) -> String {
        let mut out = Vec::with_capacity(lines.len() + 2);
        out.push(" ".repeat(width));
        for line in lines {
            out.push(format!(
                "{}{}",
                line,
                " ".repeat(width - line.chars().count())
            ));
        }
        out.push(" ".repeat(width));
        out.join("\n")
    }

    fn render_ok(
        columns: &[SweepTableColumn],
        rows: &[Vec<String>],
        box_style: SweepTableBox,
    ) -> String {
        render_sweep_table(columns, rows, box_style).expect("fixture markup is balanced")
    }

    /// Oracle fixture: rich==14.1.0, `Console(file=buf, force_terminal=False,
    /// width=200).print(table)` on the same cells (reference
    /// generator, oracle `_render`).
    #[test]
    fn simple_heavy_two_cells_matches_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[
                vec![
                    "10".into(),
                    "1402.00".into(),
                    "45.10".into(),
                    "12.30".into(),
                    "88.50".into(),
                    "3".into(),
                ],
                vec![
                    "20".into(),
                    "2700.50".into(),
                    "47.00".into(),
                    "12.10".into(),
                    "90.20".into(),
                    "3".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        let expected = heavy_fixture(
            112,
            &[
                "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                &format!(" {}", "\u{2501}".repeat(110)),
                "           10                   1402.00                 45.10                 12.30             88.50        3",
                "           20                   2700.50                 47.00                 12.10             90.20        3",
            ],
        );
        assert_eq!(rendered, expected);
    }

    /// Same fixture through the ASCII2 box (non-UTF-8 sink rule).
    #[test]
    fn ascii2_two_cells_matches_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[
                vec![
                    "10".into(),
                    "1402.00".into(),
                    "45.10".into(),
                    "12.30".into(),
                    "88.50".into(),
                    "3".into(),
                ],
                vec![
                    "20".into(),
                    "2700.50".into(),
                    "47.00".into(),
                    "12.10".into(),
                    "90.20".into(),
                    "3".into(),
                ],
            ],
            SweepTableBox::Ascii2,
        );
        let expected = "\
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+
| concurrency | output_token_throughput | time_to_first_token | inter_token_latency | request_latency | trials |
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+
|          10 |                 1402.00 |               45.10 |               12.30 |           88.50 |      3 |
|          20 |                 2700.50 |               47.00 |               12.10 |           90.20 |      3 |
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+";
        assert_eq!(rendered, expected);
    }

    /// Oracle fixture: two parameter columns plus a centered pareto column.
    #[test]
    fn simple_heavy_pareto_matches_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency", "phases.profiling.duration"], true),
            &[
                vec![
                    "10".into(),
                    "30".into(),
                    "1402.00".into(),
                    "45.10".into(),
                    "12.30".into(),
                    "88.50".into(),
                    "1".into(),
                    "*".into(),
                ],
                vec![
                    "20".into(),
                    "30".into(),
                    "2700.50".into(),
                    "47.00".into(),
                    "12.10".into(),
                    "90.20".into(),
                    "2".into(),
                    "".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        let expected = heavy_fixture(
            149,
            &[
                "  concurrency   phases.profiling.duration   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials   pareto",
                &format!(" {}", "\u{2501}".repeat(147)),
                "           10                          30                   1402.00                 45.10                 12.30             88.50        1     *",
                "           20                          30                   2700.50                 47.00                 12.10             90.20        2",
            ],
        );
        assert_eq!(rendered, expected);
    }

    /// Oracle fixture: empty statistic cells render empty, never as text.
    #[test]
    fn ascii2_empty_stats_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], true),
            &[vec![
                "10".into(),
                "".into(),
                "".into(),
                "".into(),
                "".into(),
                "0".into(),
                "".into(),
            ]],
            SweepTableBox::Ascii2,
        );
        let expected = "\
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+--------+
| concurrency | output_token_throughput | time_to_first_token | inter_token_latency | request_latency | trials | pareto |
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+--------+
|          10 |                         |                     |                     |                 |      0 |        |
+-------------+-------------------------+---------------------+---------------------+-----------------+--------+--------+";
        assert_eq!(rendered, expected);
    }

    /// Oracle fixture: the first callback renders a single-row block.
    #[test]
    fn simple_heavy_first_callback_matches_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[vec![
                "10".into(),
                "1402.00".into(),
                "45.10".into(),
                "12.30".into(),
                "88.50".into(),
                "3".into(),
            ]],
            SweepTableBox::SimpleHeavy,
        );
        let expected = heavy_fixture(
            112,
            &[
                "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                &format!(" {}", "\u{2501}".repeat(110)),
                "           10                   1402.00                 45.10                 12.30             88.50        3",
            ],
        );
        assert_eq!(rendered, expected);
    }

    /// Over-budget tables shrink columns with ellipsized cells instead of
    /// wrapping (rich==14.1.0 overflow probe; oracle bytes from the same
    /// column set through `Console(width=200)`).
    #[test]
    fn overflow_matches_oracle_bytes() {
        let mut columns: Vec<SweepTableColumn> = (0..12)
            .map(|index| {
                column(
                    &format!("param_name_{index:02}_long"),
                    SweepTableJustify::Right,
                )
            })
            .collect();
        for metric in [
            "output_token_throughput",
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
            "trials",
        ] {
            columns.push(column(metric, SweepTableJustify::Right));
        }
        let mut row: Vec<String> = (0..12)
            .map(|_| "some_long_value_123456789".into())
            .collect();
        row.extend(
            ["1402.00", "45.10", "12.30", "88.50", "3"]
                .iter()
                .map(|cell| cell.to_string()),
        );
        let rendered = render_ok(&columns, &[row], SweepTableBox::SimpleHeavy);
        let header = format!(
            "  {}",
            [
                vec!["param_na…"; 12],
                vec!["output_t…", "time_to…", "inter_to…", "request…", "trials"],
            ]
            .concat()
            .join("   ")
        );
        let row_line = format!(
            "  {}",
            [
                vec!["some_lon…"; 12],
                vec!["  1402.00", "   45.10", "    12.30", "   88.50", "     3"],
            ]
            .concat()
            .join("   ")
        );
        let expected = heavy_fixture(
            RENDER_WIDTH,
            &[&header, &format!(" {}", "\u{2501}".repeat(198)), &row_line],
        );
        assert_eq!(rendered, expected);
    }

    /// Multi-word cells in collapsed columns wrap into multi-line rows
    /// (rich==14.1.0 golden): over-long words start their own line, short
    /// words pack greedily, and single-line cells top-align with blanks.
    #[test]
    fn collapsed_multiword_cells_wrap_in_multi_line_rows() {
        let mut columns: Vec<SweepTableColumn> = (0..12)
            .map(|index| {
                column(
                    &format!("param_name_{index:02}_long"),
                    SweepTableJustify::Right,
                )
            })
            .collect();
        for metric in [
            "output_token_throughput",
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
            "trials",
        ] {
            columns.push(column(metric, SweepTableJustify::Right));
        }
        let mut row: Vec<String> = (0..12)
            .map(|_| "some long value with spaces 123456789".into())
            .collect();
        row.extend(
            ["1402.00", "45.10", "12.30", "88.50", "3"]
                .iter()
                .map(|cell| cell.to_string()),
        );
        let rendered = render_ok(&columns, &[row], SweepTableBox::SimpleHeavy);
        let header = format!(
            "  {}",
            [
                vec!["param_na…"; 12],
                vec!["output_t…", "time_to…", "inter_to…", "request…", "trials"],
            ]
            .concat()
            .join("   ")
        );
        let wrapped = [
            "some long",
            "    value",
            "     with",
            "   spaces",
            "123456789",
        ];
        // Metric cells carry their values on the first row line and blank
        // content-width pads below (top alignment).
        let metric_widths = [9, 8, 9, 8, 6];
        let metrics = ["1402.00", "45.10", "12.30", "88.50", "3"];
        let mut row_lines = Vec::new();
        for (line_index, param_line) in wrapped.iter().enumerate() {
            let mut cells: Vec<String> = (0..12).map(|_| param_line.to_string()).collect();
            for (metric_index, width) in metric_widths.iter().enumerate() {
                cells.push(if line_index == 0 {
                    format!(
                        "{}{}",
                        " ".repeat(width - metrics[metric_index].len()),
                        metrics[metric_index]
                    )
                } else {
                    " ".repeat(*width)
                });
            }
            row_lines.push(format!("  {}", cells.join("   ")));
        }
        let fixture_lines: Vec<String> = vec![header, format!(" {}", "\u{2501}".repeat(198))]
            .into_iter()
            .chain(row_lines)
            .collect();
        let expected = heavy_fixture(
            RENDER_WIDTH,
            &fixture_lines.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        assert_eq!(rendered, expected);
    }

    /// A poisoned cell fails the whole render (oracle `_render` raising
    /// `MarkupError` inside the suppressed callback).
    #[test]
    fn unbalanced_markup_poisons_the_render() {
        let error = render_sweep_table(
            &headline_columns(&["concurrency"], false),
            &[vec![
                "[/red]".into(),
                "1.00".into(),
                "2.00".into(),
                "3.00".into(),
                "4.00".into(),
                "1".into(),
            ]],
            SweepTableBox::Ascii2,
        )
        .unwrap_err();
        assert!(error.message.contains("doesn't match any open tag"));
    }

    /// Markup, escapes, `@`-tag metadata validation, and `:emoji:` codes in a
    /// single-column `ASCII2` table, each against its oracle render
    /// (rich==14.1.0 `Console(file=buf, force_terminal=False, width=200)`;
    /// `None` = the oracle raises `MarkupError`, which poisons the render).
    #[test]
    fn cell_markup_and_emoji_match_oracle_renders() {
        let cases: &[(&str, Option<&str>)] = &[
            (
                "[red]foo[/red]",
                Some("+-----+\n|   h |\n+-----+\n| foo |\n+-----+"),
            ),
            (
                "[link=https://x]y[/link]",
                Some("+---+\n| h |\n+---+\n| y |\n+---+"),
            ),
            ("[red]x[/]", Some("+---+\n| h |\n+---+\n| x |\n+---+")),
            (
                "[notacolor]x[/notacolor]",
                Some("+---+\n| h |\n+---+\n| x |\n+---+"),
            ),
            ("[red]", Some("+---+\n| h |\n+---+\n|   |\n+---+")),
            (
                "price [1] list",
                Some(
                    "+----------------+\n|              h |\n+----------------+\n| price [1] list |\n+----------------+",
                ),
            ),
            ("[]", Some("+----+\n|  h |\n+----+\n| [] |\n+----+")),
            ("[red]x", Some("+---+\n| h |\n+---+\n| x |\n+---+")),
            (
                "\\[red]x",
                Some("+--------+\n|      h |\n+--------+\n| [red]x |\n+--------+"),
            ),
            (
                "\\\\[red]x[/red]",
                Some("+----+\n|  h |\n+----+\n| \\x |\n+----+"),
            ),
            ("a\\b", Some("+-----+\n|   h |\n+-----+\n| a\\b |\n+-----+")),
            ("[/]", None),
            ("[/red]", None),
            ("[red]x[/bold]", None),
            ("[RED]x[/RED]", None),
            ("\\[red]y[/red]", None),
            ("[@click=(]a[/@click]", None),
            ("[@click=foo(1]a[/@click]", None),
            ("[@click=foo(a)]a[/@click]", None),
            ("[@click=foo(1,2]a[/@click]", None),
            ("[@click=foo]a[/click]", None),
            ("[@click=(]a", Some("+---+\n| h |\n+---+\n| a |\n+---+")),
            (
                "[@click=foo(1,2)]a[/@click]",
                Some("+---+\n| h |\n+---+\n| a |\n+---+"),
            ),
            (
                "[@click=foo('a', \"b\")]a[/@click]",
                Some("+---+\n| h |\n+---+\n| a |\n+---+"),
            ),
            (
                "[@click=(1,)]a[/@click]",
                Some("+---+\n| h |\n+---+\n| a |\n+---+"),
            ),
            (
                "[@click=]a[/@click]",
                Some("+---+\n| h |\n+---+\n| a |\n+---+"),
            ),
            (
                ":smile: ok",
                Some("+-------+\n|     h |\n+-------+\n| 😄 ok |\n+-------+"),
            ),
            (
                ":thumbs_up:",
                Some("+----+\n|  h |\n+----+\n| 👍 |\n+----+"),
            ),
            (
                ":not_an_emoji:",
                Some(
                    "+----------------+\n|              h |\n+----------------+\n| :not_an_emoji: |\n+----------------+",
                ),
            ),
        ];
        for (cell, expected) in cases {
            let rendered = render_sweep_table(
                &[column("h", SweepTableJustify::Right)],
                &[vec![(*cell).to_owned()]],
                SweepTableBox::Ascii2,
            );
            match expected {
                Some(expected) => assert_eq!(
                    rendered.as_deref(),
                    Ok(*expected),
                    "oracle renders {cell:?}"
                ),
                None => assert!(rendered.is_err(), "oracle raises MarkupError for {cell:?}"),
            }
        }
    }

    /// Multi-line rows: data cells top-align, short cells pad with blanks.
    #[test]
    fn multi_line_rows_top_align() {
        let rendered = render_ok(
            &[
                column("c1", SweepTableJustify::Right),
                column("c2", SweepTableJustify::Right),
            ],
            &[vec!["one\ntwo\nthree".into(), "z".into()]],
            SweepTableBox::Ascii2,
        );
        let expected = "\
+-------+----+
|    c1 | c2 |
+-------+----+
|   one |  z |
|   two |    |
| three |    |
+-------+----+";
        assert_eq!(rendered, expected);
    }

    /// Markup is stripped before measuring: the column sizes to `foo`, not
    /// to the raw `[red]foo[/red]`.
    #[test]
    fn markup_is_stripped_before_measuring() {
        let rendered = render_ok(
            &[column("hdr", SweepTableJustify::Right)],
            &[vec!["[red]foo[/red]".into()]],
            SweepTableBox::Ascii2,
        );
        let expected = "\
+-----+
| hdr |
+-----+
| foo |
+-----+";
        assert_eq!(rendered, expected);
    }

    #[test]
    fn empty_column_set_renders_empty() {
        assert_eq!(render_ok(&[], &[], SweepTableBox::SimpleHeavy), "");
    }

    /// Rebuild a full-width expected block from per-line `(content, pad)`
    /// pairs, padding with computed spaces so the trailing-whitespace hook
    /// never sees a literal trailing space. Fixtures are oracle renders
    /// (rich==14.1.0, `Console(width=200)` print) of the same cells.
    fn padded_block(lines: &[(&str, usize)]) -> String {
        lines
            .iter()
            .map(|(content, pad)| format!("{content}{}", " ".repeat(*pad)))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Rich strips BEL/BS/VT/FF/CR from cell
    /// text (`_CONTROL_STRIP_TRANSLATE`) and trailing CPython-whitespace
    /// (NBSP, ideographic space) goes with `str.rstrip()`; NEL and FS stay
    /// as zero-width bytes.
    #[test]
    fn control_strip_and_unicode_rstrip_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[
                vec![
                    "a\x08b".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "x\ry".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "z\x07w".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "q\x0bv".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "m\x0cn".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "10\u{a0}".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "7\u{3000}".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "k\u{85}l".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "p\u{1c}q".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        // Controls: oracle layout with visible terminal-integrity escapes.
        let expected = padded_block(&[
            ("", 112),
            (
                "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "           ab                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           xy                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           zw                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           qv                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           mn                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           10                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "            7                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           k\\u{85}l                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "           p\\u{1c}q                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 112),
        ]);
        assert_eq!(rendered, expected);
    }

    /// Tabs advance to the next multiple-of-8 DISPLAY-cell
    /// stop — wide glyphs count two cells, combining marks zero.
    #[test]
    fn tab_stops_are_display_cell_based_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[
                vec![
                    "猫\tb".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "é\tb".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "a\tb".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "\tx".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "x\t".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "e\u{301}\tb".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        // Tabs: oracle render (r2_b_tabs.txt), table width 112 cells.
        let expected = padded_block(&[
            ("", 112),
            (
                "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "    猫      b                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "    é       b                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "    a       b                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "            x                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "            x                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "    e\u{301}       b                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 112),
        ]);
        assert_eq!(rendered, expected);
    }

    /// A collapsed multi-word header wraps; the shorter
    /// header cells bottom-align and their blank lines above are full
    /// content-width space runs, so every row line spans the table.
    #[test]
    fn wrapped_header_pads_full_width_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(
                &[
                    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi",
                    "b",
                ],
                false,
            ),
            &[vec![
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc".into(),
                "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd".into(),
                "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee".into(),
                "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff".into(),
                "gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg".into(),
                "hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh".into(),
                "9".into(),
            ]],
            SweepTableBox::SimpleHeavy,
        );
        // Header pads: oracle render (r2_c2_header_pads.txt), table width 200 cells.
        let expected = padded_block(&[
            ("", 200),
            ("         alpha beta gamma delta", 169),
            ("    epsilon zeta eta theta iota", 169),
            (
                "          kappa lambda mu nu xi                               b        output_token_throughput             time_to_first_token            inter_token_latency                 request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "  cccccccccccccccccccccccccccc\u{2026}   dddddddddddddddddddddddddddd\u{2026}   eeeeeeeeeeeeeeeeeeeeeeeeeee\u{2026}   ffffffffffffffffffffffffffff\u{2026}   ggggggggggggggggggggggggggg\u{2026}   hhhhhhhhhhhhhhhhhhhhhhhhhhhh\u{2026}        9",
                2,
            ),
            ("", 200),
        ]);
        assert_eq!(rendered, expected);
    }

    /// A parameter name AND all values that markup-strip to
    /// empty leave a column exactly two padding cells wide (Rich measures
    /// padding-inclusive, `_range.maximum or 1` never fires).
    #[test]
    fn fully_empty_column_is_two_cells_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["[red]"], false),
            &[
                vec![
                    "[red]".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "[bold]".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        // Empty column: oracle render (r2_d2_empty_column.txt), table width 101 cells.
        let expected = padded_block(&[
            ("", 101),
            (
                "     output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "                        1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "                        1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 101),
        ]);
        assert_eq!(rendered, expected);
    }

    /// `@`-tags with valid handler metadata are consumed
    /// like any other tag (the metadata only feeds span styling the
    /// plain-text render discards).
    #[test]
    fn at_tags_with_valid_metadata_render_match_oracle_bytes() {
        let rendered = render_ok(
            &headline_columns(&["[red]"], false),
            &[
                vec![
                    "[@click=foo]ok[/@click]".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "[@click=foo(1,2)]ok2[/@click]".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "[@click]ok3[/@click]".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        // Empty header: oracle render (r2_d_empty_header.txt), table width 104 cells.
        let expected = padded_block(&[
            ("", 104),
            (
                "        output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "   ok                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "  ok2                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            (
                "  ok3                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 104),
        ]);
        assert_eq!(rendered, expected);
    }

    /// `divide_line`'s word splitter uses
    /// CPython's whitespace set, so `\x1c`–`\x1f` separate words exactly like
    /// spaces — an `\x1c`-separated run wraps into many short physical lines
    /// instead of gluing into one over-long word.
    #[test]
    fn word_separators_match_oracle_bytes() {
        let mut long_cell = "word\u{1c}".repeat(60);
        long_cell.push('z');
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[
                vec![
                    long_cell,
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
                vec![
                    "aa\u{1d}bb\u{1e}cc\u{1f}d".into(),
                    "1.00".into(),
                    "2.00".into(),
                    "3.00".into(),
                    "4.00".into(),
                    "1".into(),
                ],
            ],
            SweepTableBox::SimpleHeavy,
        );
        // Word separators: oracle layout with visible terminal-integrity escapes.
        let expected = padded_block(&[
            ("", 112),
            (
                "  concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "     word\\u{1c}word                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("     word\\u{1c}word", 99),
            ("    word\\u{1c}word\\u{1c}z", 99),
            (
                "      aa\\u{1d}bb\\u{1e}cc\\u{1f}d                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 112),
        ]);
        assert_eq!(rendered, expected);
    }

    /// A parameter value with ZWJ + combining mark sitting exactly at the ellipsize
    /// boundary. Rich's `set_cell_size` binary search retains the
    /// zero-width glyphs before the `…`; a naive linear crop drops them.
    #[test]
    fn zero_width_glyphs_survive_the_crop_boundary_match_oracle_bytes() {
        let value = format!("猫{}\u{200d}\u{301}{}", "a".repeat(96), "X".repeat(10));
        let rendered = render_ok(
            &headline_columns(&["concurrency"], false),
            &[vec![
                value,
                "1.00".into(),
                "2.00".into(),
                "3.00".into(),
                "4.00".into(),
                "1".into(),
            ]],
            SweepTableBox::SimpleHeavy,
        );
        // ZWJ boundary: oracle layout with the ZWJ visibly escaped.
        let expected = padded_block(&[
            ("", 200),
            (
                "                                                                                          concurrency   output_token_throughput   time_to_first_token   inter_token_latency   request_latency   trials",
                2,
            ),
            (
                " ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                1,
            ),
            (
                "  猫aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\u{200d}\u{301}\u{2026}                      1.00                  2.00                  3.00              4.00        1",
                2,
            ),
            ("", 200),
        ]);
        assert_eq!(rendered, expected);
    }
}
