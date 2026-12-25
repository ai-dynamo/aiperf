// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle-shaped native accuracy records, independent of ordinary record export level.

use std::io::{BufWriter, Write};
use std::path::Path;

use crate::report::model::exporter::Exporter;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::stemmed_export_name;
use aiperf_core::model::report::report_view::ReportView;

/// Native per-record accuracy JSONL exporter.
pub struct AccuracyJsonlExporter;

impl AccuracyJsonlExporter {
    /// Clear the configured prior-run gold artifact before accuracy execution.
    /// Other leaves are untouched; unsafe destinations fail closed.
    pub fn begin_run(artifact_dir: &Path, stem: Option<&str>) -> anyhow::Result<()> {
        let filename = stemmed_export_name(stem, "accuracy_export.jsonl", "_accuracy.jsonl");
        aiperf_core::fsio::atomic_replace::discard_previous(artifact_dir, &filename)?;
        Ok(())
    }
}

impl Exporter for AccuracyJsonlExporter {
    fn name(&self) -> &'static str {
        "accuracy_jsonl"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.accuracy_jsonl.enabled
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        Self::begin_run(artifact_dir, cfg.accuracy_jsonl.stem.as_deref())?;
        let Some(records) = report.accuracy_export_records() else {
            if report
                .accuracy()
                .is_some_and(|analysis| analysis.summary.overall.n > 0)
            {
                tracing::warn!(
                    "accuracy JSONL unavailable: the Python-fallback wire carries only the strict grade, not the full gold-bearing per-record result; use a native grader path for this artifact"
                );
            }
            return Ok(());
        };
        if !records
            .iter()
            .any(|record| record.benchmark_phase == "profiling")
        {
            return Ok(());
        }
        let filename = stemmed_export_name(
            cfg.accuracy_jsonl.stem.as_deref(),
            "accuracy_export.jsonl",
            "_accuracy.jsonl",
        );
        // Validate the authored leaf before creating directories or opening a file.
        aiperf_core::model::report::export_config::export_artifact_path(artifact_dir, &filename)?;
        std::fs::create_dir_all(artifact_dir)?;
        aiperf_core::fsio::atomic_replace::publish(
            artifact_dir,
            &filename,
            crate::export::ACCURACY_TEMPORARY_PREFIX,
            |file| {
                let mut writer = BufWriter::new(file);
                for record in records
                    .iter()
                    .filter(|record| record.benchmark_phase == "profiling")
                {
                    serde_json::to_writer(&mut writer, record).map_err(std::io::Error::other)?;
                    writer.write_all(b"\n")?;
                }
                writer.flush()
            },
        )?;
        Ok(())
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "AccuracyJsonlExporter",
    },
    id: "accuracy_jsonl",
    emit_order: 3,
    register: |registry| {
        registry.register_declared_exporter(
            "accuracy_jsonl",
            3,
            std::sync::Arc::new(AccuracyJsonlExporter),
        )
    },
});

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::{AccumulatorSummary, NativeReport};
    use aiperf_core::model::report::accuracy_output::AccuracyExportRecord;
    use serde_json::Value;

    fn row() -> AccuracyExportRecord {
        AccuracyExportRecord {
            session_num: 7,
            conversation_id: Some("same-problem".into()),
            x_request_id: Some("distinct-request".into()),
            worker_id: "rust-2".into(),
            benchmark_phase: "profiling".into(),
            timestamp_ns: 19,
            task: Some("task".into()),
            grader_name: "exact_match".into(),
            grader_engine: "python".into(),
            grader_elapsed_ms: Some(1.5),
            passed: false,
            unparsed: true,
            confidence: 0.0,
            expected: "gold".into(),
            actual: String::new(),
            explanation: String::new(),
            model_output: "reasoning\n\"answer\"".into(),
            model_thinking: Some("reasoning\n\"answer\"".into()),
        }
    }

    fn report(rows: Option<Vec<AccuracyExportRecord>>) -> NativeReport {
        let mut report = NativeReport::new(&AccumulatorSummary::default(), None);
        report.accuracy_export_records = rows;
        report
    }

    fn config(stem: Option<&str>) -> ExportConfig {
        let mut cfg = ExportConfig::default();
        cfg.accuracy_jsonl.enabled = true;
        cfg.accuracy_jsonl.stem = stem.map(str::to_string);
        cfg
    }

    #[test]
    fn strict_wire_fallback_warns_without_artifact_or_score_mutation() {
        use aiperf_core::model::report::accuracy_output::AccuracyAnalysis;
        use aiperf_core::model::report::accuracy_output::AccuracyRollup;
        use aiperf_core::model::report::accuracy_output::AccuracySummary;
        use std::sync::{Arc, Mutex};
        use tracing::{Event, Metadata, Subscriber, span};

        #[derive(Clone)]
        struct Warnings(Arc<Mutex<Vec<String>>>);
        impl Subscriber for Warnings {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() == tracing::Level::WARN
            }
            fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }
            fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
            fn enter(&self, _: &span::Id) {}
            fn exit(&self, _: &span::Id) {}
            fn event(&self, event: &Event<'_>) {
                struct Message(String);
                impl tracing::field::Visit for Message {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message" {
                            self.0 = format!("{value:?}");
                        }
                    }
                }
                let mut message = Message(String::new());
                event.record(&mut message);
                self.0.lock().unwrap().push(message.0);
            }
        }

        let mut report = report(None);
        report.accuracy = Some(AccuracyAnalysis {
            summary: AccuracySummary {
                overall: AccuracyRollup {
                    n: 2,
                    correct_count: 1,
                    accuracy: Some(0.5),
                    ..AccuracyRollup::default()
                },
                per_task: Default::default(),
            },
            accuracy_at_load: None,
            correct_answers_per_kwh: None,
        });
        let before = serde_json::to_value(&report).unwrap();
        let warnings = Warnings(Arc::new(Mutex::new(Vec::new())));
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("accuracy_export.jsonl"),
            "previous-run gold\n",
        )
        .unwrap();
        tracing::subscriber::with_default(warnings.clone(), || {
            AccuracyJsonlExporter.export(&report, dir.path(), &config(None))
        })
        .unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert_eq!(serde_json::to_value(&report).unwrap(), before);
        let messages = warnings.0.lock().unwrap();
        assert_eq!(messages.len(), 1);
        assert!(messages[0].contains("Python-fallback wire carries only the strict grade"));
        assert!(messages[0].contains("not the full gold-bearing per-record result"));
        assert!(messages[0].contains("use a native grader path"));
    }

    #[test]
    fn exact_fields_omit_none_preserve_empty_strings_and_do_not_widen_report() {
        let full = row();
        let mut minimal = full.clone();
        minimal.conversation_id = None;
        minimal.x_request_id = None;
        minimal.task = None;
        minimal.model_thinking = None;
        minimal.grader_elapsed_ms = None;
        let mut empty = minimal.clone();
        empty.conversation_id = Some(String::new());
        empty.x_request_id = Some(String::new());
        empty.task = Some(String::new());
        empty.model_thinking = Some(String::new());
        empty.grader_elapsed_ms = Some(0.0);
        empty.expected = String::new();
        let report = report(Some(vec![full.clone(), minimal, empty]));
        assert!(
            serde_json::to_value(&report)
                .unwrap()
                .get("accuracy_export_records")
                .is_none()
        );
        let dir = tempfile::tempdir().unwrap();
        AccuracyJsonlExporter
            .export(&report, dir.path(), &config(None))
            .unwrap();
        let text = std::fs::read_to_string(dir.path().join("accuracy_export.jsonl")).unwrap();
        assert!(text.ends_with('\n'));
        let rows: Vec<Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], serde_json::to_value(full).unwrap());
        assert_eq!(rows[0].as_object().unwrap().len(), 18);
        assert_eq!(rows[1].as_object().unwrap().len(), 13);
        assert_eq!(rows[2].as_object().unwrap().len(), 18);
        assert_eq!(rows[0]["grader_elapsed_ms"], 1.5);
        assert!(rows[1].get("grader_elapsed_ms").is_none());
        for name in ["conversation_id", "x_request_id", "task", "model_thinking"] {
            assert!(rows[1].get(name).is_none());
            assert_eq!(rows[2][name], "");
        }
        assert_eq!(rows[2]["expected"], "");
        assert_eq!(rows[0]["actual"], "");
        assert_eq!(rows[0]["explanation"], "");
        assert!(rows[0].get("record_type").is_none());
    }

    #[test]
    fn prefix_and_profiling_filter_are_independent_of_csv() {
        let mut warmup = row();
        warmup.benchmark_phase = "warmup".into();
        let dir = tempfile::tempdir().unwrap();
        let cfg = config(Some("profile_export"));
        assert!(!cfg.accuracy_csv.enabled);
        assert!(AccuracyJsonlExporter.enabled(&cfg));
        AccuracyJsonlExporter
            .export(&report(Some(vec![warmup, row()])), dir.path(), &cfg)
            .unwrap();
        let text =
            std::fs::read_to_string(dir.path().join("profile_export_accuracy.jsonl")).unwrap();
        assert_eq!(text.lines().count(), 1);
        assert!(!dir.path().join("accuracy_export.jsonl").exists());
        for rows in [None, Some(Vec::new())] {
            let empty = tempfile::tempdir().unwrap();
            AccuracyJsonlExporter
                .export(&report(rows), empty.path(), &config(None))
                .unwrap();
            assert_eq!(std::fs::read_dir(empty.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn unavailable_or_empty_export_removes_previous_runs_gold() {
        for stem in [None, Some("foo"), Some("profile_export")] {
            let mut warmup = row();
            warmup.benchmark_phase = "warmup".into();
            for rows in [None, Some(Vec::new()), Some(vec![warmup])] {
                let dir = tempfile::tempdir().unwrap();
                let name = stemmed_export_name(stem, "accuracy_export.jsonl", "_accuracy.jsonl");
                let leaf = dir.path().join(name);
                std::fs::write(&leaf, "previous-run gold\n").unwrap();
                let unrelated = dir.path().join("unrelated.jsonl");
                std::fs::write(&unrelated, "keep\n").unwrap();
                AccuracyJsonlExporter
                    .export(&report(rows), dir.path(), &config(stem))
                    .unwrap();
                assert!(!leaf.exists(), "stale accuracy artifact for {stem:?}");
                assert_eq!(std::fs::read_to_string(unrelated).unwrap(), "keep\n");
            }
        }
    }

    #[test]
    fn invalid_confidence_removes_stale_destination_and_cleans_temporary() {
        for invalid in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("accuracy_export.jsonl");
            std::fs::write(&path, "previous\n").unwrap();
            let mut bad = row();
            bad.confidence = invalid;
            assert!(
                AccuracyJsonlExporter
                    .export(&report(Some(vec![row(), bad])), dir.path(), &config(None))
                    .is_err()
            );
            assert!(
                !path.exists(),
                "failed export must not retain previous-run gold"
            );
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn maximum_length_destination_does_not_lengthen_temporary_name() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = "a".repeat(240);
        let filename = format!("{prefix}_accuracy.jsonl");
        assert_eq!(filename.len(), 255);
        AccuracyJsonlExporter
            .export(
                &report(Some(vec![row()])),
                dir.path(),
                &config(Some(&prefix)),
            )
            .unwrap();
        let text = std::fs::read_to_string(dir.path().join(filename)).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(text.trim()).unwrap()["expected"],
            "gold"
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn begin_run_clears_only_configured_leaf_and_does_not_create_missing_root() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("not-created");
        AccuracyJsonlExporter::begin_run(&missing, None).unwrap();
        assert!(!missing.exists());
        std::fs::write(dir.path().join("foo_accuracy.jsonl"), "old gold\n").unwrap();
        std::fs::write(dir.path().join("accuracy_results.csv"), "keep\n").unwrap();
        AccuracyJsonlExporter::begin_run(dir.path(), Some("foo")).unwrap();
        AccuracyJsonlExporter::begin_run(dir.path(), Some("foo")).unwrap();
        assert!(!dir.path().join("foo_accuracy.jsonl").exists());
        assert_eq!(
            std::fs::read_to_string(dir.path().join("accuracy_results.csv")).unwrap(),
            "keep\n"
        );
    }

    #[test]
    fn unsafe_prefixes_are_rejected() {
        for prefix in ["../escape", "/absolute", "nested/leaf", "nul\0leaf"] {
            let dir = tempfile::tempdir().unwrap();
            assert!(
                AccuracyJsonlExporter
                    .export(
                        &report(Some(vec![row()])),
                        dir.path(),
                        &config(Some(prefix))
                    )
                    .is_err()
            );
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[cfg(unix)]
    #[test]
    fn private_atomic_publication_rejects_links_and_directories_but_allows_root_link() {
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        let outside = dir.path().join("outside");
        std::fs::write(&outside, "untouched").unwrap();
        let root = dir.path().join("artifacts");
        std::fs::create_dir(&root).unwrap();
        let leaf = root.join("accuracy_export.jsonl");
        symlink(&outside, &leaf).unwrap();
        assert!(
            AccuracyJsonlExporter
                .export(&report(Some(vec![row()])), &root, &config(None))
                .is_err()
        );
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "untouched");
        std::fs::remove_file(&leaf).unwrap();
        std::fs::create_dir(&leaf).unwrap();
        assert!(
            AccuracyJsonlExporter
                .export(&report(Some(vec![row()])), &root, &config(None))
                .is_err()
        );
        std::fs::remove_dir(&leaf).unwrap();
        let root_link = dir.path().join("root-link");
        symlink(&root, &root_link).unwrap();
        for _ in 0..2 {
            AccuracyJsonlExporter
                .export(&report(Some(vec![row()])), &root_link, &config(None))
                .unwrap();
        }
        assert_eq!(
            std::fs::metadata(&leaf).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(std::fs::read_dir(root).unwrap().count(), 1);
    }
}
