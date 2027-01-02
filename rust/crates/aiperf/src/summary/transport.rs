// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Reassembly of the child's `console_summary` parts into one strictly
//! decoded console document.

use aiperf_core::protocol::runner_v2::{
    ConsoleExportV2, ConsoleSummaryV2, MAX_CONSOLE_SUMMARY_BYTES, MAX_CONSOLE_SUMMARY_PARTS,
};
use aiperf_results::rich::document::Document;
use anyhow::{Context, Result, ensure};

/// The child's end-of-run console output.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConsoleSummary {
    /// The console exporters' print calls.
    pub document: Document,
    /// Files the exporters announced, in oracle display order.
    pub exports: Vec<ConsoleExportV2>,
    /// The run's benchmark duration, when it has one.
    pub duration: Option<aiperf_core::protocol::runner_v2::ConsoleDurationV2>,
}

/// Collects one run's parts in order. Like every malformed event, a part out
/// of order, past the bounds, after completion, or a document that fails its
/// strict decode is a protocol error that fails the run closed; only a
/// document missing its tail (a part the child could not queue) is dropped.
#[derive(Debug, Default)]
pub(crate) struct ConsoleSummaryAssembler {
    benchmark_id: Option<String>,
    parts: Option<u32>,
    received: u32,
    json: String,
    complete: Option<ConsoleSummary>,
}

impl ConsoleSummaryAssembler {
    /// Accept the next part.
    pub(crate) fn accept(&mut self, part: ConsoleSummaryV2) -> Result<()> {
        ensure!(
            self.complete.is_none(),
            "native execution child sent a second console_summary"
        );
        ensure!(
            (1..=MAX_CONSOLE_SUMMARY_PARTS).contains(&part.parts),
            "console_summary declares {} parts",
            part.parts
        );
        ensure!(
            *self.parts.get_or_insert(part.parts) == part.parts,
            "console_summary part count changed mid-document"
        );
        ensure!(
            *self
                .benchmark_id
                .get_or_insert_with(|| part.benchmark_id.clone())
                == part.benchmark_id,
            "console_summary benchmark id changed mid-document"
        );
        ensure!(
            part.part == self.received,
            "console_summary part {} arrived when part {} was expected",
            part.part,
            self.received
        );
        ensure!(
            self.json.len() + part.document.len() <= MAX_CONSOLE_SUMMARY_BYTES,
            "console_summary exceeds {MAX_CONSOLE_SUMMARY_BYTES} bytes"
        );
        let last = part.part + 1 == part.parts;
        ensure!(
            last || (part.exports.is_empty() && part.duration.is_none()),
            "console_summary exports or duration arrived before the final part"
        );
        self.json.push_str(&part.document);
        self.received += 1;
        if last {
            let document = Document::from_json(&std::mem::take(&mut self.json))
                .context("decode the console summary document")?;
            self.complete = Some(ConsoleSummary {
                document,
                exports: part.exports,
                duration: part.duration,
            });
        }
        Ok(())
    }

    /// The finished summary. A document still missing its tail (a part the
    /// child could not queue) is dropped with a warning.
    pub(crate) fn finish(self) -> Option<ConsoleSummary> {
        if self.complete.is_none() && self.parts.is_some() {
            tracing::warn!(
                received = self.received,
                parts = self.parts,
                "console summary is incomplete; skipping it"
            );
        }
        self.complete
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::protocol::runner_v2::{RunEventKindV2, console_summary_parts};
    use aiperf_results::rich::document::{DocRenderable, PrintCall};

    fn document() -> Document {
        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::markup(
            "[cyan]x[/cyan] ".repeat(30_000),
        )]));
        document
    }

    fn parts(document: &Document, exports: Vec<ConsoleExportV2>) -> Vec<ConsoleSummaryV2> {
        let json = document.to_json().unwrap();
        let slices = console_summary_parts(&json);
        let count = slices.len() as u32;
        let mut exports = Some(exports);
        (0u32..)
            .zip(slices)
            .map(|(part, slice)| ConsoleSummaryV2 {
                protocol_version: 2,
                event: RunEventKindV2::ConsoleSummary,
                sequence: u64::from(part),
                benchmark_id: "b".to_owned(),
                part,
                parts: count,
                document: slice.to_owned(),
                exports: if part + 1 == count {
                    exports.take().unwrap()
                } else {
                    Vec::new()
                },
                duration: None,
            })
            .collect()
    }

    fn export() -> ConsoleExportV2 {
        ConsoleExportV2 {
            label: "CSV Export".to_owned(),
            file_name: "profile_export_aiperf.csv".to_owned(),
        }
    }

    #[test]
    fn multi_part_documents_reassemble_exactly() {
        let document = document();
        let parts = parts(&document, vec![export()]);
        assert!(parts.len() > 1, "fixture must span several parts");
        let mut assembler = ConsoleSummaryAssembler::default();
        for part in parts {
            assembler.accept(part).unwrap();
        }
        let summary = assembler.finish().unwrap();
        assert_eq!(summary.document, document);
        assert_eq!(summary.exports, vec![export()]);
    }

    #[test]
    fn out_of_order_duplicate_and_inconsistent_parts_are_rejected() {
        let document = document();
        let mut out_of_order = parts(&document, Vec::new());
        out_of_order.swap(0, 1);
        assert!(
            ConsoleSummaryAssembler::default()
                .accept(out_of_order.remove(0))
                .is_err()
        );

        let mut assembler = ConsoleSummaryAssembler::default();
        for part in parts(&Document::new(), Vec::new()) {
            assembler.accept(part).unwrap();
        }
        let again = parts(&Document::new(), Vec::new()).remove(0);
        assert!(assembler.accept(again).is_err(), "a second summary");

        let mut changed = parts(&document, Vec::new());
        changed[1].parts += 1;
        let mut assembler = ConsoleSummaryAssembler::default();
        assembler.accept(changed.remove(0)).unwrap();
        assert!(assembler.accept(changed.remove(0)).is_err());

        let mut early = parts(&document, Vec::new());
        early[0].exports.push(export());
        assert!(
            ConsoleSummaryAssembler::default()
                .accept(early.remove(0))
                .is_err()
        );
    }

    #[test]
    fn the_duration_rides_the_final_part_only() {
        let duration = aiperf_core::protocol::runner_v2::ConsoleDurationV2 {
            value: 12.5,
            unit: "sec".to_owned(),
        };
        let mut multi = parts(&document(), Vec::new());
        multi.last_mut().unwrap().duration = Some(duration.clone());
        let mut assembler = ConsoleSummaryAssembler::default();
        for part in multi {
            assembler.accept(part).unwrap();
        }
        assert_eq!(assembler.finish().unwrap().duration, Some(duration.clone()));

        let mut early = parts(&document(), Vec::new());
        early[0].duration = Some(duration);
        assert!(
            ConsoleSummaryAssembler::default()
                .accept(early.remove(0))
                .is_err()
        );
    }

    #[test]
    fn a_foreign_schema_fails_and_a_missing_part_is_dropped() {
        let mut bad = parts(&Document::new(), Vec::new()).remove(0);
        bad.document = bad
            .document
            .replace("console-document/1", "console-document/9");
        assert!(ConsoleSummaryAssembler::default().accept(bad).is_err());

        let mut assembler = ConsoleSummaryAssembler::default();
        assembler
            .accept(parts(&document(), Vec::new()).remove(0))
            .unwrap();
        assert!(assembler.finish().is_none());
    }
}
