// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Final selected-summary validation for run export planning.

#[cfg(test)]
use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
#[cfg(test)]
use aiperf_core::model::report::run_export::{
    ArtifactSpecV2, artifacts_for_run, export_for_run, export_for_run_with_authored_seed,
    profile_summary_context_for_run,
};
use anyhow::{Context, Result};
use serde_json::Value;

/// Validate selected JSON against the CURRENT final public input_config. The
/// coordinator calls this only after its late seed-scope stamp and redaction.
/// The owning exporter recomputes projection again at actual render time.
pub fn validate_selected_summary_export(
    export: &aiperf_core::model::report::export_config::ExportConfig,
) -> Result<()> {
    let summary = &export.genai_perf;
    if !summary.enabled
        || !summary.json
        || summary.envelope.profile_contract == ProfileArtifactContract::Native
    {
        return Ok(());
    }
    let input = summary
        .envelope
        .input_config
        .as_ref()
        .context("selected summary final public input_config is missing")?;
    let context = summary
        .envelope
        .profile_summary_context
        .as_ref()
        .context("selected summary typed projection context is missing")?;
    let mut preflight = input.view().clone();
    for target in &context.phase_targets {
        let Some(phase) = preflight
            .get_mut("phases")
            .and_then(Value::as_array_mut)
            .and_then(|phases| phases.get_mut(target.index))
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        if target.resolved_sessions.is_none()
            && phase.get("sessions").and_then(Value::as_str) == Some("all")
        {
            // Preflight proves only shape. The executed count is supplied after
            // normalization and required by the real render, never this placeholder.
            phase.insert("sessions".to_owned(), Value::from(1));
        }
    }
    crate::export::selected_summary::validate_input_config(&preflight, context)
}

#[cfg(test)]
mod exact_records_tests {
    use super::*;
    use aiperf_core::config::model::dataset::Dataset;

    // Records-local exactness witnesses. The exported config is a redacted DISPLAY
    // projection: these pin only the records-local untouched-byte guarantee
    // and the privacy substitutions, not a whole-document byte contract. The
    // negative-wide lexeme is generic codec coverage, not a WEKA hash id.
    const RECORDS_A: &str = r#"[{"hash_ids":[18446744073709551616],"text":"hi"}]"#;
    const RECORDS_B: &str = r#"[{"hash_ids":[18446744073709551617],"text":"hi"}]"#;
    const PRETTY_RECORDS: &str = r#"[{
  "z": 1e2,
  "hash_ids": [18446744073709551616, 18446744073709551617, -18446744073709551617],
  "\u0061": "literal-A and \u0041 plus \uD83D\uDE00"
}]"#;

    fn run_with_exact_records(records: &str) -> BenchmarkRun {
        // Self-contained strict seed: the sibling dispatch_mode_tests helpers
        // are private to that module, so this builds the complete typed run
        // inline (same shapes as the proven suite constructor).
        let mut run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "exact-records-run",
            "artifact_dir": "/tmp/not-created",
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
                    "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                    "proxy_from_env": false,
                    "use_legacy_max_tokens": false, "use_server_token_count": false,
                    "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
                    "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "transport": {"type": "http"},
                "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
                "datasets": [{"type":"file","format":"weka_trace","sampling":"sequential","options":{}}],
                "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "exclude_from_results": false, "seamless": false, "requests": 1}],
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        }))
        .expect("typed run");
        let aiperf_core::config::model::dataset::Dataset::File(file) =
            &mut run.cfg.datasets.as_mut().unwrap()[0]
        else {
            panic!("file dataset")
        };
        file.records = Some(
            serde_json::value::RawValue::from_string(records.to_owned()).expect("records raw JSON"),
        );
        run
    }

    #[test]
    fn raw_export_lowers_effective_records_without_changing_authored_selection() {
        let mut run = run_with_exact_records(RECORDS_A);
        run.cfg.artifacts = Some(aiperf_core::config::model::artifacts::Artifacts {
            inputs_path: "inputs.json".to_owned(),
            records_path: None,
            raw_path: Some("bench_raw.jsonl".to_owned()),
            export_stem: Some("bench".to_owned()),
            ..aiperf_core::config::model::artifacts::Artifacts::default()
        });
        let lowered = artifacts_for_run(&run).expect("lower raw-only artifact policy");
        assert_eq!(
            lowered.records_path,
            Some(std::path::PathBuf::from("bench.jsonl"))
        );
        assert!(
            run.cfg
                .artifacts
                .as_ref()
                .is_some_and(|artifacts| artifacts.records_path.is_none()),
            "execution lowering must not rewrite the authored records selection"
        );
    }

    /// The server-metrics Parquet header's `concurrency` / `request_rate` come
    /// from the **head profiling phase**, spelled the way the reference spells
    /// them.
    ///
    /// The reference takes `get_profiling_phases()[0]` and falls back to
    /// `cfg.phases[0]` when nothing is profiling, renders concurrency with
    /// `str(getattr(phase, "concurrency", None))`, and emits a rate only for a
    /// rate-paced phase (`a56e9873:src/aiperf/server_metrics/parquet_exporter.py:341-352`).
    /// The exporter cannot derive any of this — it is handed the decoded export
    /// policy, not the run config — so the producer must, and this pins that it
    /// does.
    #[test]
    fn server_metrics_policy_records_the_head_profiling_phase() {
        let with_phases = |phases: serde_json::Value| {
            let mut run = run_with_exact_records(RECORDS_A);
            run.cfg.phases = Some(serde_json::from_value(phases).expect("typed phases"));
            export_for_run(&run).unwrap().server_metrics
        };

        // A warmup phase first, then a rate-paced profiling phase: the header
        // describes the PROFILING phase, not the first phase, and a rate phase
        // with no cap renders the reference's literal "None".
        let policy = with_phases(serde_json::json!([
            {"name": "warmup", "type": "concurrency", "concurrency": 8,
             "exclude_from_results": false, "seamless": false, "requests": 1},
            {"name": "profiling", "type": "poisson", "rate": 10.0,
             "exclude_from_results": false, "seamless": false, "requests": 1},
        ]));
        assert_eq!(
            policy.concurrency.as_deref(),
            Some("None"),
            "a rate phase with no cap is the reference's literal \"None\", not an absent key"
        );
        assert_eq!(
            policy.request_rate.as_deref(),
            Some("10.0"),
            "Python str(10.0) spelling, taken from the profiling phase"
        );

        // A concurrency-paced phase has no rate at all: absent, never zero.
        let policy = with_phases(serde_json::json!([
            {"name": "profiling", "type": "concurrency", "concurrency": 4,
             "exclude_from_results": false, "seamless": false, "requests": 1},
        ]));
        assert_eq!(policy.concurrency.as_deref(), Some("4"));
        assert_eq!(
            policy.request_rate, None,
            "a concurrency-paced phase has no rate; the key is absent, not 0"
        );

        // No profiling phase falls back to the first phase.
        let policy = with_phases(serde_json::json!([
            {"name": "warmup", "type": "concurrency", "concurrency": 2,
             "exclude_from_results": false, "seamless": false, "requests": 1},
        ]));
        assert_eq!(
            policy.concurrency.as_deref(),
            Some("2"),
            "no profiling phase falls back to cfg.phases[0]"
        );

        // A run with no phases records neither fact.
        let mut run = run_with_exact_records(RECORDS_A);
        run.cfg.phases = None;
        let policy = export_for_run(&run).unwrap().server_metrics;
        assert_eq!(policy.concurrency, None);
        assert_eq!(policy.request_rate, None);
    }

    /// Serialize each produced config copy.
    fn serialized_config_copies(
        export: &aiperf_core::model::report::export_config::ExportConfig,
    ) -> Vec<(&'static str, String)> {
        vec![
            (
                "summary",
                serde_json::to_string(&export.genai_perf.envelope.input_config).unwrap(),
            ),
            (
                "timeslice",
                serde_json::to_string(&export.timeslice.input_config).unwrap(),
            ),
            (
                "server_metrics",
                serde_json::to_string(&export.server_metrics.input_config).unwrap(),
            ),
            (
                "wandb_config_json",
                export.wandb.config_json.clone().unwrap(),
            ),
        ]
    }

    /// Extract the carried records member's exact text via RawValue capture.
    fn exported_records_text(serialized_config: &str) -> String {
        #[derive(serde::Deserialize)]
        struct ExportedDataset {
            records: Option<Box<serde_json::value::RawValue>>,
        }
        #[derive(serde::Deserialize)]
        struct ExportedCfg {
            datasets: Vec<ExportedDataset>,
        }
        let parsed: ExportedCfg =
            serde_json::from_str(serialized_config).expect("produced config parses");
        parsed.datasets[0]
            .records
            .as_ref()
            .expect("records retained")
            .get()
            .to_owned()
    }

    /// Adjacent wide record ids must stay distinct through the shared producer
    /// into every exported config copy; a
    /// `to_value` round trip would round both to the same f64.
    #[test]
    fn export_for_run_keeps_distinct_wide_record_ids_in_all_config_copies() {
        let export_a = export_for_run(&run_with_exact_records(RECORDS_A)).unwrap();
        let export_b = export_for_run(&run_with_exact_records(RECORDS_B)).unwrap();
        // Aggregate every surface x arm observation before asserting, so one
        // early mismatch cannot hide the rest.
        let mut failures = Vec::new();
        for (arm, export, expected) in [("A", &export_a, RECORDS_A), ("B", &export_b, RECORDS_B)] {
            for (name, text) in serialized_config_copies(export) {
                let actual = exported_records_text(&text);
                if actual != expected {
                    failures.push(format!(
                        "{arm}/{name}: carried {actual:?}, authored {expected:?}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "records exactness failures:\n{}",
            failures.join("\n")
        );
    }

    /// The selected records member retains its authored bytes — whitespace,
    /// key order, escape spellings, and noncanonical numeric lexemes — in
    /// every exported copy.
    #[test]
    fn export_for_run_preserves_records_byte_spelling() {
        let export = export_for_run(&run_with_exact_records(PRETTY_RECORDS)).unwrap();
        // Aggregate every copy's observation before asserting.
        let mut failures = Vec::new();
        for (name, text) in serialized_config_copies(&export) {
            let actual = exported_records_text(&text);
            if actual != PRETTY_RECORDS {
                failures.push(format!(
                    "{name}: carried {actual:?}, authored {PRETTY_RECORDS:?}"
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "records byte-spelling failures:\n{}",
            failures.join("\n")
        );
    }

    /// The W&B producer config_json keeps exact record lexemes before the sink
    /// AND after a nonempty unrelated inventory redaction pass (the two
    /// upstream loss points are independent).
    #[test]
    fn export_for_run_wandb_config_json_keeps_wide_ids_after_unrelated_inventory_pass() {
        let mut export = export_for_run(&run_with_exact_records(RECORDS_A)).unwrap();
        // Observe BEFORE the inventory pass, then run it and observe AFTER, so
        // the second loss point is exercised even when the first already
        // failed. (The after-leg distinguishes the second loss once the producer
        // is exact.)
        let mut failures = Vec::new();
        let before = exported_records_text(&export.wandb.config_json.clone().unwrap());
        if before != RECORDS_A {
            failures.push(format!(
                "before-inventory: carried {before:?}, authored {RECORDS_A:?}"
            ));
        }
        export.redact_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new([
            "unrelated-secret-canary".to_owned(),
        ]));
        let after = exported_records_text(&export.wandb.config_json.clone().unwrap());
        if after != RECORDS_A {
            failures.push(format!(
                "after-inventory: carried {after:?}, authored {RECORDS_A:?}"
            ));
        }
        assert!(
            failures.is_empty(),
            "wandb config_json exactness failures:\n{}",
            failures.join("\n")
        );
    }

    /// Authorship policy pins: default selection retains records; an explicit fields selection that
    /// omits datasets drops them.
    #[test]
    fn export_for_run_records_selection_and_omission_policy_unchanged() {
        let export = export_for_run(&run_with_exact_records(RECORDS_A)).unwrap();
        let text = serde_json::to_string(&export.timeslice.input_config).unwrap();
        assert!(text.contains(r#""records""#));
        let mut run = run_with_exact_records(RECORDS_A);
        run.cfg.input_config_fields =
            Some(std::collections::BTreeSet::from(["endpoint".to_owned()]));
        let export = export_for_run(&run).unwrap();
        let text = serde_json::to_string(&export.timeslice.input_config).unwrap();
        assert!(!text.contains(r#""records""#));
        assert!(text.contains(r#""endpoint""#));
    }

    /// Inventory redaction covers known secrets inside records — as a value
    /// under an escape-spelled benign key, as a key, and in a shadowed
    /// duplicate occurrence — in every exported copy. Raw carriers must inspect
    /// every retained occurrence, not only the last-wins value.
    #[test]
    fn export_for_run_inventory_redaction_covers_records_secret_value_key_and_shadowed() {
        let records = r#"[{"note":"prefix record-s\u0065cret-4q suffix"},{"record-secret-4q":"v"},{"a":"shadow-canary-7e","a":"benign"}]"#;
        let mut export = export_for_run(&run_with_exact_records(records)).unwrap();
        export.redact_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new([
            "record-secret-4q".to_owned(),
            "shadow-canary-7e".to_owned(),
        ]));
        for (name, text) in serialized_config_copies(&export) {
            assert!(
                !text.contains("record-secret-4q"),
                "{name} leaked decoded secret"
            );
            assert!(
                !text.contains(r"record-s\u0065cret-4q"),
                "{name} leaked escape-spelled secret"
            );
            assert!(
                !text.contains("shadow-canary-7e"),
                "{name} leaked shadowed secret"
            );
        }
    }

    /// Nonfinite record numbers keep failing closed at the producer.
    #[test]
    fn export_for_run_refuses_nonfinite_record_numbers() {
        let run = run_with_exact_records(r#"[{"note":1e999}]"#);
        assert!(export_for_run(&run).is_err());
    }

    #[test]
    fn export_for_run_partial_records_map_source_indices_after_compaction() {
        let mut run = run_with_exact_records(RECORDS_A);
        let mut second = run.cfg.datasets.as_ref().unwrap()[0].clone();
        let Dataset::File(file) = &mut second else {
            panic!("file dataset")
        };
        file.records = Some(
            serde_json::value::RawValue::from_string(
                r#"[0, { "id":18446744073709551617,"drop":"unselected-raw-child"}]"#.to_owned(),
            )
            .unwrap(),
        );
        run.cfg.datasets.as_mut().unwrap().push(second);
        run.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
            "datasets.1.records.1.id".to_owned(),
        ]));
        let mut export = export_for_run(&run).unwrap();
        for pass in 0..2 {
            for (name, text) in serialized_config_copies(&export) {
                assert_eq!(
                    exported_records_text(&text),
                    r#"[{"id":18446744073709551617}]"#,
                    "{name}, pass {pass}"
                );
                assert!(!text.contains("unselected-raw-child"));
                assert_eq!(
                    serde_json::from_str::<Value>(&text).unwrap()["datasets"]
                        .as_array()
                        .unwrap()
                        .len(),
                    1
                );
            }
            export.redact_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new(
                ["unrelated-inventory".to_owned()],
            ));
        }
    }

    #[test]
    fn export_for_run_partial_subtree_keeps_raw_privacy_and_omits_siblings() {
        let kept = r#"{ "note":"private-\u0063arrier-canary","note":"safe","private-carrier-canary":"x","id":18446744073709551617,"n":1e2 }"#;
        let raw = format!(r#"[0, {{"keep":{kept},"drop":"unselected-private-child"}}]"#);
        let mut run = run_with_exact_records(&raw);
        run.cfg.input_config_fields = Some(std::collections::BTreeSet::from([
            "datasets.0.records.1.keep".to_owned(),
        ]));
        let mut export = export_for_run(&run).unwrap();
        let expected = format!(r#"[{{"keep":{kept}}}]"#);
        for (name, text) in serialized_config_copies(&export) {
            assert_eq!(exported_records_text(&text), expected, "{name}");
            assert!(!text.contains("unselected-private-child"));
        }
        export.redact_secret_values(&aiperf_core::model::exchange::redact::SecretValues::new([
            "private-carrier-canary".to_owned(),
        ]));
        let expected = expected
            .replace(
                r"private-\u0063arrier-canary",
                aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
            )
            .replace(
                "private-carrier-canary",
                aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE,
            );
        for (name, text) in serialized_config_copies(&export) {
            assert_eq!(exported_records_text(&text), expected, "{name}");
            assert!(!text.contains("unselected-private-child"));
        }
    }
}

#[cfg(test)]
mod tests;
