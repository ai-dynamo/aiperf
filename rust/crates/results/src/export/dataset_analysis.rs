// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JSON and CSV sinks for the `--dry-run` dataset analysis.
//!
//! [`write_dataset_analysis_json`] emits the full [`DatasetAnalysis`] as pretty
//! JSON; [`write_dataset_analysis_csv`] emits one row per distribution metric
//! using the genai_perf stat-key columns so the file loads with the same schema
//! as the primary metrics export.

use std::io::Write;
use std::path::Path;

use crate::export::crlf_csv_writer;
use aiperf_core::model::metrics::analysis::{DatasetAnalysis, StatSummary};
use aiperf_core::model::metrics::definition::definition;

/// Distribution stat-key columns, matching the genai_perf CSV schema.
const STAT_KEYS: &[&str] = &[
    "avg", "min", "max", "sum", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "std",
];

/// Return the CSV row-name token for an analyzer base concept, read from the
/// metric registry rather than a hardcoded literal.
///
/// The token is the base def's `short_header` (e.g. `analyzer.per_turn_isl` →
/// `isl`); the concrete emitted names (`isl`, `turn0_isl`, `conv[a]_osl`, …) are
/// composed from these tokens so the metric names keep their prior spelling.
#[expect(
    clippy::panic,
    reason = "invariant: every id is a literal analyzer base-catalog id with a \
              short_header, which the analysis unit tests render"
)]
fn token(id: &str) -> &'static str {
    definition(id)
        .and_then(|d| d.short_header)
        .unwrap_or_else(|| panic!("analyzer base definition {id} missing short_header"))
}

/// Write the analysis as pretty-printed JSON to `path`.
///
/// Every serialized `f64` is already finite (guaranteed by `analyze`), so the
/// output never contains `NaN`/`Infinity` tokens.
pub fn write_dataset_analysis_json(a: &DatasetAnalysis, path: &Path) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    write_dataset_analysis_json_writer(a, file)
}

/// Serialize the analysis as pretty JSON and commit it to `writer`.
fn write_dataset_analysis_json_writer<W: Write>(
    a: &DatasetAnalysis,
    writer: W,
) -> std::io::Result<()> {
    let mut writer = std::io::BufWriter::new(writer);
    serde_json::to_writer_pretty(&mut writer, a).map_err(std::io::Error::other)?;
    writer.flush()
}

/// Write the analysis's distribution metrics as a CSV to `path`.
///
/// The header is `metric` followed by the `STAT_KEYS` columns; each subsequent
/// row is one named distribution (`StatSummary`) drawn from the shape, length,
/// per-turn-index, timeline, and optional per-conversation sections.
///
/// The file is written through [`crlf_csv_writer`], so it is RFC-4180
/// CRLF-terminated and fields are quoted when they contain a comma, quote, or
/// line break. Row names embed the user-authored conversation id
/// (`conv[{id}]_{stat}`), so an id containing a comma must be quoted rather
/// than allowed to split the cell and shift every following column.
/// File creation, record writes and final flush preserve the original I/O error
/// kind and OS error code; non-I/O CSV errors use `std::io::ErrorKind::Other`.
pub fn write_dataset_analysis_csv(a: &DatasetAnalysis, path: &Path) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    write_dataset_analysis_csv_writer(a, std::io::BufWriter::new(file))
}

/// Serialize CSV through the same injectable sink used by the file boundary.
fn write_dataset_analysis_csv_writer<W: Write>(
    a: &DatasetAnalysis,
    writer: W,
) -> std::io::Result<()> {
    let mut rows: Vec<(String, &StatSummary)> = Vec::new();
    if let Some(s) = a.shape.turns_per_conversation.as_ref() {
        rows.push((token("analyzer.turns_per_conversation").to_string(), s));
    }
    if let Some(s) = a.lengths.isl.as_ref() {
        rows.push((token("analyzer.isl").to_string(), s));
    }
    if let Some(s) = a.lengths.osl.as_ref() {
        rows.push((token("analyzer.osl").to_string(), s));
    }
    if let Some(s) = a.lengths.total.as_ref() {
        rows.push((token("analyzer.total").to_string(), s));
    }
    if let Some(s) = a.lengths.isl_osl_ratio.as_ref() {
        rows.push((token("analyzer.isl_osl_ratio").to_string(), s));
    }
    for row in &a.turns.by_index {
        let ti = row.turn_index;
        if let Some(s) = row.isl.as_ref() {
            rows.push((format!("turn{ti}_{}", token("analyzer.per_turn_isl")), s));
        }
        if let Some(s) = row.osl.as_ref() {
            rows.push((format!("turn{ti}_{}", token("analyzer.per_turn_osl")), s));
        }
        if let Some(s) = row.authored_think_time_ms.as_ref() {
            rows.push((
                format!("turn{ti}_{}", token("analyzer.per_turn_think_time_ms")),
                s,
            ));
        }
    }
    if let Some(t) = a.timeline.as_ref()
        && let Some(s) = t.queue.queue_delay_ms.as_ref()
    {
        rows.push((token("analyzer.queue_delay_ms").to_string(), s));
    }
    // Per-conversation length rows, emitted only when the breakdown was requested.
    if let Some(conversations) = a.conversations.as_ref() {
        for summary in conversations {
            let id = &summary.conversation_id;
            if let Some(s) = summary.lengths.isl.as_ref() {
                rows.push((format!("conv[{id}]_{}", token("analyzer.isl")), s));
            }
            if let Some(s) = summary.lengths.osl.as_ref() {
                rows.push((format!("conv[{id}]_{}", token("analyzer.osl")), s));
            }
        }
    }

    let mut writer = crlf_csv_writer(writer);

    let mut header = Vec::with_capacity(STAT_KEYS.len() + 1);
    header.push("metric".to_string());
    header.extend(STAT_KEYS.iter().map(|key| (*key).to_string()));
    writer.write_record(&header).map_err(csv_error_to_io)?;

    for (name, s) in rows {
        let mut record = Vec::with_capacity(STAT_KEYS.len() + 1);
        record.push(name);
        record.extend(STAT_KEYS.iter().map(|key| format_stat(s, key)));
        writer.write_record(&record).map_err(csv_error_to_io)?;
    }
    writer.flush()?;
    Ok(())
}

/// Preserve the original I/O error instead of csv's blanket `Other` conversion.
fn csv_error_to_io(error: csv::Error) -> std::io::Error {
    if !error.is_io_error() {
        return std::io::Error::other(error);
    }
    // csv guarantees that is_io_error() is true only for ErrorKind::Io.
    match error.into_kind() {
        csv::ErrorKind::Io(error) => error,
        other => std::io::Error::other(format!("{other:?}")),
    }
}

/// Select and format one stat field from a [`StatSummary`] as a plain decimal.
fn format_stat(s: &StatSummary, key: &str) -> String {
    let value = match key {
        "avg" => s.mean,
        "min" => s.min,
        "max" => s.max,
        "sum" => s.sum,
        "p1" => s.p1,
        "p5" => s.p5,
        "p10" => s.p10,
        "p25" => s.p25,
        "p50" => s.p50,
        "p75" => s.p75,
        "p90" => s.p90,
        "p95" => s.p95,
        "p99" => s.p99,
        "std" => s.std,
        _ => 0.0,
    };
    format!("{value}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::analysis::*;

    #[derive(Default)]
    struct FlushFailWriter(Vec<u8>);

    impl Write for FlushFailWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "flush failed",
            ))
        }
    }

    struct WriteFailWriter;

    impl Write for WriteFailWriter {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "write failed",
            ))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn csv_writer_preserves_mid_record_io_error_kind() {
        let mut analysis = tiny();
        analysis.conversations = Some(vec![ConversationSummary {
            // Exceed csv's 8 KiB buffer so write_record, not the final flush,
            // encounters the failing sink while emitting a conversation row.
            conversation_id: "a".repeat(64 * 1024),
            turns: 1,
            lengths: analysis.lengths.clone(),
        }]);
        let error = write_dataset_analysis_csv_writer(&analysis, WriteFailWriter).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(error.to_string(), "write failed");
    }

    #[test]
    fn csv_writer_preserves_flush_error_kind() {
        let error = write_dataset_analysis_csv_writer(&tiny(), FlushFailWriter::default())
            .expect_err("flush failure must be returned");
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(error.to_string(), "flush failed");
    }

    #[test]
    fn csv_error_mapping_preserves_os_error_and_format_diagnostics() {
        let original = std::io::Error::from_raw_os_error(28);
        let kind = original.kind();
        let error = csv_error_to_io(csv::Error::from(original));
        assert_eq!(error.kind(), kind);
        assert_eq!(error.raw_os_error(), Some(28));

        let mut writer = crlf_csv_writer(Vec::new());
        writer.write_record(["one", "two"]).unwrap();
        let original = writer.write_record(["one"]).unwrap_err();
        let message = original.to_string();
        let error = csv_error_to_io(original);
        assert_eq!(error.kind(), std::io::ErrorKind::Other);
        assert_eq!(error.to_string(), message);
    }

    fn tiny() -> DatasetAnalysis {
        let turns = vec![AnalyzedTurn {
            conversation_id: "a".into(),
            turn_index: 0,
            input_tokens: 32,
            max_output_tokens: 8,
            delay_ms: None,
            block_ids: Some(vec![1, 2]),
            system_handle: None,
        }];
        let records = vec![AnalyzedRecord {
            conversation_id: "a".into(),
            turn_index: 0,
            start_ns: 0,
            end_ns: 1_000_000_000,
            admit_ns: Some(0),
            first_token_ns: Some(0),
            input_tokens: 32,
            output_tokens: 8,
        }];
        analyze(&turns, &records, &AnalysisOptions::default())
    }

    #[test]
    fn json_and_csv_write_finite() {
        let dir = tempfile::tempdir().unwrap();
        let a = tiny();
        let jp = dir.path().join("dataset_analysis.json");
        write_dataset_analysis_json(&a, &jp).unwrap();
        let json = std::fs::read_to_string(&jp).unwrap();
        let _: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(json.contains("\"cache\""));
        assert!(!json.contains("NaN"));
        let cp = dir.path().join("dataset_analysis.csv");
        write_dataset_analysis_csv(&a, &cp).unwrap();
        let csv = std::fs::read_to_string(&cp).unwrap();
        assert!(
            csv.starts_with("metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std\r\n")
        );
        assert!(
            csv.split_inclusive("\r\n")
                .any(|row| { row == "isl,32,32,32,32,32,32,32,32,32,32,32,32,32,0\r\n" })
        );
        assert!(!csv.replace("\r\n", "").contains(['\r', '\n']));
    }

    /// Distinct sentinel values per stat column, so a mis-mapped `format_stat`
    /// key (or `QuoteStyle::Always`) cannot pass: the plain, comma-free row must
    /// stay unquoted and every column must carry its own value.
    #[test]
    fn csv_plain_header_and_stat_columns_keep_their_exact_bytes() {
        let mut a = tiny();
        let stats = a.lengths.isl.as_mut().expect("input length stats");
        stats.mean = 1.0;
        stats.min = 2.0;
        stats.max = 3.0;
        stats.sum = 4.0;
        stats.p1 = 5.0;
        stats.p5 = 6.0;
        stats.p10 = 7.0;
        stats.p25 = 8.0;
        stats.p50 = 9.0;
        stats.p75 = 10.0;
        stats.p90 = 11.0;
        stats.p95 = 12.0;
        stats.p99 = 13.0;
        stats.std = 14.0;
        let mut bytes = Vec::new();
        write_dataset_analysis_csv_writer(&a, &mut bytes).expect("CSV bytes");
        let text = String::from_utf8(bytes).expect("UTF-8 CSV");
        assert!(
            text.starts_with("metric,avg,min,max,sum,p1,p5,p10,p25,p50,p75,p90,p95,p99,std\r\n")
        );
        assert_eq!(
            text.split_inclusive('\n')
                .find(|line| line.starts_with("isl,"))
                .expect("unquoted fixed metric name"),
            "isl,1,2,3,4,5,6,7,8,9,10,11,12,13,14\r\n"
        );
    }

    #[test]
    fn every_emitted_csv_row_name_resolves_to_its_analyzer_base() {
        // `aiperf metrics describe` resolves emitted row names through
        // `definition::resolve`; it must be the inverse of this writer for
        // every row family: bare aggregates, `turn<N>_*`, the timeline queue
        // delay, and the per-conversation `conv[<id>]_*` rows.
        fn turn(conversation_id: &str, turn_index: usize, delay_ms: Option<f64>) -> AnalyzedTurn {
            AnalyzedTurn {
                conversation_id: conversation_id.into(),
                turn_index,
                input_tokens: 32 + turn_index as u64,
                max_output_tokens: 8,
                delay_ms,
                block_ids: None,
                system_handle: None,
            }
        }
        let turns = vec![
            turn("a", 0, None),
            turn("a", 1, Some(250.0)),
            turn("b", 0, None),
        ];
        let records = vec![AnalyzedRecord {
            conversation_id: "a".into(),
            turn_index: 0,
            start_ns: 1_000_000,
            end_ns: 1_000_000_000,
            admit_ns: Some(0),
            first_token_ns: Some(2_000_000),
            input_tokens: 32,
            output_tokens: 8,
        }];
        let a = analyze(
            &turns,
            &records,
            &AnalysisOptions {
                per_conversation: true,
                ..AnalysisOptions::default()
            },
        );
        let dir = tempfile::tempdir().unwrap();
        let cp = dir.path().join("dataset_analysis.csv");
        write_dataset_analysis_csv(&a, &cp).unwrap();
        let csv = std::fs::read_to_string(&cp).unwrap();
        let names: Vec<&str> = csv
            .lines()
            .skip(1)
            .map(|line| line.split(',').next().unwrap())
            .collect();

        let expected = [
            ("turns_per_conversation", "analyzer.turns_per_conversation"),
            ("isl", "analyzer.isl"),
            ("osl", "analyzer.osl"),
            ("total", "analyzer.total"),
            ("isl_osl_ratio", "analyzer.isl_osl_ratio"),
            ("turn0_isl", "analyzer.per_turn_isl"),
            ("turn1_osl", "analyzer.per_turn_osl"),
            ("turn1_think_time_ms", "analyzer.per_turn_think_time_ms"),
            ("queue_delay_ms", "analyzer.queue_delay_ms"),
            ("conv[a]_isl", "analyzer.isl"),
            ("conv[b]_osl", "analyzer.osl"),
        ];
        for (name, _) in expected {
            assert!(
                names.contains(&name),
                "fixture must emit {name:?}; got {names:?}"
            );
        }
        for (name, base) in expected {
            assert_eq!(
                aiperf_core::model::metrics::definition::resolve(name).map(|d| d.id),
                Some(base),
                "emitted row {name:?} must resolve to {base:?}"
            );
        }
        for name in names {
            assert!(
                aiperf_core::model::metrics::definition::resolve(name).is_some(),
                "emitted row {name:?} must resolve to a registered definition"
            );
        }
    }

    /// Planned turns whose authored think time exercises every absence path:
    ///
    /// - turn 0: two finite delays of `f64::MAX`, whose sum (and so mean and
    ///   std) overflows — finite inputs, overflowed derived summary;
    /// - turn 1: one NaN delay — an invalid input sample;
    /// - turn 2: one measured `0.0` delay — a real zero that must survive.
    ///
    /// Lengths are integer token counts, so every other summary stays present.
    fn absent_think_time() -> DatasetAnalysis {
        fn turn(conversation_id: &str, turn_index: usize, delay_ms: f64) -> AnalyzedTurn {
            AnalyzedTurn {
                conversation_id: conversation_id.into(),
                turn_index,
                input_tokens: 32 + 16 * turn_index as u64,
                max_output_tokens: 8,
                delay_ms: Some(delay_ms),
                block_ids: None,
                system_handle: None,
            }
        }
        let turns = vec![
            turn("a", 0, f64::MAX),
            turn("b", 0, f64::MAX),
            turn("a", 1, f64::NAN),
            turn("a", 2, 0.0),
        ];
        let a = analyze(&turns, &[], &AnalysisOptions::default());
        let think: Vec<_> = a
            .turns
            .by_index
            .iter()
            .map(|row| (row.turn_index, row.authored_think_time_ms.is_some()))
            .collect();
        assert_eq!(think, [(0, false), (1, false), (2, true)], "fixture shape");
        a
    }

    /// The summary `stat_summary(&[0.0])` produces, as serialized JSON.
    fn measured_zero_think_time() -> serde_json::Value {
        serde_json::json!({
            "count": 1, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "sum": 0.0,
            "p1": 0.0, "p5": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0,
            "p90": 0.0, "p95": 0.0, "p99": 0.0,
        })
    }

    #[test]
    fn json_writes_explicit_null_for_an_absent_summary_and_keeps_a_measured_zero() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dataset_analysis.json");
        write_dataset_analysis_json(&absent_think_time(), &path).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();

        // Explicit `null` members, not omitted keys and not zero-filled
        // summaries: one for the overflowed turn and one for the NaN turn.
        assert_eq!(
            raw.matches("\"authored_think_time_ms\": null").count(),
            2,
            "{raw}"
        );
        for token in ["NaN", "Infinity", "inf"] {
            assert!(!raw.contains(token), "{token} leaked into {raw}");
        }

        let json: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let rows = json["turns"]["by_index"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        for row in &rows[..2] {
            let row = row.as_object().unwrap();
            assert_eq!(
                row.get("authored_think_time_ms"),
                Some(&serde_json::Value::Null),
                "{row:?}"
            );
            // Only the invalid distribution is absent; its row's length
            // summaries are still reported.
            assert!(row["isl"].is_object(), "{row:?}");
        }
        assert_eq!(
            rows[2]["authored_think_time_ms"],
            measured_zero_think_time()
        );
    }

    #[test]
    fn csv_omits_an_absent_summary_row_and_keeps_a_measured_zero() {
        let mut bytes = Vec::new();
        write_dataset_analysis_csv_writer(&absent_think_time(), &mut bytes).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let rows: Vec<&str> = text.split_inclusive("\r\n").collect();

        assert!(!text.contains("turn0_think_time_ms"), "{text}");
        assert!(!text.contains("turn1_think_time_ms"), "{text}");
        assert!(
            rows.contains(&"turn2_think_time_ms,0,0,0,0,0,0,0,0,0,0,0,0,0,0\r\n"),
            "{text}"
        );
        // The sibling length rows of the absent turns are still emitted.
        assert!(
            rows.iter().any(|row| row.starts_with("turn0_isl,")),
            "{text}"
        );
        assert!(
            rows.iter().any(|row| row.starts_with("turn1_isl,")),
            "{text}"
        );
        for token in ["NaN", "inf"] {
            assert!(!text.contains(token), "{token} leaked into {text}");
        }
    }

    #[test]
    fn text_shows_a_dash_for_an_absent_think_time_and_keeps_a_measured_zero() {
        let out = crate::export::analysis_txt::render_analysis_txt(&absent_think_time())
            .expect("render analysis");
        let start = out.find("Turn-by-Turn").expect("turn table title");
        // Body rows of the Turn-by-Turn table: `│`-delimited lines up to the
        // table's bottom border.
        let rows: Vec<Vec<&str>> = out[start..]
            .lines()
            .take_while(|line| !line.starts_with('└'))
            .filter(|line| line.starts_with('│'))
            .map(|line| {
                let cells: Vec<&str> = line.split('│').map(str::trim).collect();
                cells[1..cells.len() - 1].to_vec()
            })
            .collect();
        // turn, reaching, isl avg, osl avg, history growth, think ms avg.
        assert_eq!(
            rows,
            [
                ["0", "2", "32.00", "8.00", "-", "-"],
                ["1", "1", "48.00", "8.00", "16.00", "-"],
                ["2", "1", "64.00", "8.00", "16.00", "0.00"],
            ],
            "{out}"
        );
        for token in ["NaN", "inf"] {
            assert!(!out.contains(token), "{token} leaked into {out}");
        }
    }

    #[test]
    fn html_embeds_null_for_an_absent_summary_and_keeps_a_measured_zero() {
        let html = crate::export::analysis_html::render_analysis_html(&absent_think_time());
        // The report embeds the compact JSON: explicit nulls for the
        // overflowed and NaN turns, and the measured zero unchanged.
        assert_eq!(
            html.matches("\"authored_think_time_ms\":null").count(),
            2,
            "embedded DATA must carry both absent summaries as null"
        );
        assert!(html.contains("\"mean_history_growth\":null,\"authored_think_time_ms\":null}"));
        assert!(html.contains(
            "\"authored_think_time_ms\":{\"count\":1,\"mean\":0.0,\"std\":0.0,\"min\":0.0,\
             \"max\":0.0,\"sum\":0.0,\"p1\":0.0,\"p5\":0.0,\"p10\":0.0,\"p25\":0.0,\
             \"p50\":0.0,\"p75\":0.0,\"p90\":0.0,\"p95\":0.0,\"p99\":0.0}"
        ));
        // The embedded renderer shows `—` for a null think-time cell and
        // leaves a null turn out of the think-time chart.
        assert!(
            html.contains(
                "(r.authored_think_time_ms ? num(r.authored_think_time_ms.p50, 1) : '—')"
            )
        );
        assert!(html.contains("rows.filter(function(r){ return r.authored_think_time_ms; })"));

        // The embedded DATA (not the template's own script) is valid JSON with
        // no non-finite tokens, and carries the same values as the JSON sink.
        let data = html
            .split("const DATA = ")
            .nth(1)
            .and_then(|rest| rest.split(";\n").next())
            .expect("embedded DATA");
        for token in ["NaN", "Infinity"] {
            assert!(!data.contains(token), "{token} leaked into {data}");
        }
        let data: serde_json::Value = serde_json::from_str(data).unwrap();
        let rows = data["turns"]["by_index"].as_array().unwrap();
        assert!(rows[0]["authored_think_time_ms"].is_null());
        assert!(rows[1]["authored_think_time_ms"].is_null());
        assert_eq!(
            rows[2]["authored_think_time_ms"],
            measured_zero_think_time()
        );
    }

    #[test]
    fn json_writer_propagates_flush_error() {
        let error = write_dataset_analysis_json_writer(&tiny(), FlushFailWriter::default())
            .expect_err("flush failure must be returned");
        assert_eq!(error.to_string(), "flush failed");
    }

    /// Each CSV quoting trigger must independently preserve the authored id as
    /// one field, including embedded CR, LF and CRLF inside a quoted field.
    #[test]
    fn csv_quotes_conversation_ids_containing_delimiters() {
        let ids = ["a,b", "a\"b", "a\rb", "a\nb", "a\r\nb"];
        let turns: Vec<_> = ids
            .iter()
            .map(|id| AnalyzedTurn {
                conversation_id: (*id).into(),
                turn_index: 0,
                input_tokens: 32,
                max_output_tokens: 8,
                delay_ms: None,
                block_ids: Some(vec![1, 2]),
                system_handle: None,
            })
            .collect();
        let a = analyze(
            &turns,
            &[],
            &AnalysisOptions {
                per_conversation: true,
                ..Default::default()
            },
        );
        assert!(a.conversations.is_some(), "breakdown must be requested");

        let dir = tempfile::tempdir().unwrap();
        let cp = dir.path().join("dataset_analysis.csv");
        write_dataset_analysis_csv(&a, &cp).unwrap();
        let bytes = std::fs::read(&cp).unwrap();
        let text = String::from_utf8(bytes.clone()).unwrap();

        // Quoted line breaks belong to the field, not a new CSV record.
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(true)
            .from_reader(bytes.as_slice());
        assert_eq!(reader.headers().unwrap().len(), 15);
        let mut conversation_metrics = Vec::new();
        for record in reader.records() {
            let record = record.expect("every row must parse at the header width");
            assert_eq!(record.len(), 15, "{record:?}");
            let metric = record.get(0).unwrap();
            if metric.starts_with("conv[") {
                conversation_metrics.push(metric.to_string());
            }
        }
        let mut expected: Vec<_> = ids
            .iter()
            .flat_map(|id| [format!("conv[{id}]_isl"), format!("conv[{id}]_osl")])
            .collect();
        expected.sort();
        conversation_metrics.sort();
        assert_eq!(
            conversation_metrics, expected,
            "ids must round-trip: {text}"
        );
        for id in ids {
            let escaped = id.replace('"', "\"\"");
            for stat in ["isl", "osl"] {
                assert!(
                    text.contains(&format!("\"conv[{escaped}]_{stat}\",")),
                    "{text}"
                );
            }
        }
        // Record terminators stay CRLF; authored line breaks stay inside fields.
        assert!(text.ends_with("\r\n"), "{text}");
    }
}
