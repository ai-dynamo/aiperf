// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed benchmark run serialized directly as the runner request body.
//!
//! Wire-present optional fields serialize as explicit nulls.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::config::BenchmarkConfig;

/// Outer-loop variation coordinates carried through process results.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VariationSpec {
    /// Zero-based variation index.
    pub index: u32,
    /// Stable display/search label.
    pub label: String,
    /// Canonical parameter path to authored value.
    pub values: BTreeMap<String, Value>,
}

/// Controller-authored recorded-replay assignment for a worker group.
///
/// `template_trace_id` is a required explicit null when unassigned.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedReplayTrace {
    /// Worker group assigned by the controller before execution.
    pub worker_group_id: u32,
    /// Template graph trace identity selected for this instance.
    #[serde(deserialize_with = "Option::deserialize")]
    pub template_trace_id: Option<String>,
    /// Planned trace-local trajectory identity.
    pub trajectory_id: String,
    /// Planned graph trace instance identity.
    pub trace_id: String,
}

/// Controller-authored corpus preparation bounds for a worker group.
///
/// Worker-group partitioning rewrites each group's `cfg.phases[].requests` to
/// the slice it owns, so a worker cannot recover the run-wide values that
/// selected the controller's prepared corpus from its own run. The controller
/// records them here from the authored run, before partitioning, and the
/// worker binds its corpus preparation request to these values instead.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AuthoredCorpusBounds {
    /// The authored run's [`BenchmarkConfig::profiling_request_cap`];
    /// an explicit null when the authored run sets no profiling request bound.
    #[serde(deserialize_with = "Option::deserialize")]
    pub profiling_request_cap: Option<u64>,
}

/// A benchmark run serialized directly as the runner request body.
///
/// Computed or caller-defined open bags remain JSON values. Nullable members
/// are required keys carrying an explicit null when unset; the controller-only
/// [`Self::authored_corpus_bounds`] is the exception and is omitted when unset.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRun {
    /// Stable benchmark identifier.
    pub benchmark_id: String,
    /// Runner-owned artifact directory.
    pub artifact_dir: PathBuf,
    /// Canonical benchmark configuration.
    pub cfg: BenchmarkConfig,
    /// Redacted invoking command line (invocation-derived).
    #[serde(deserialize_with = "Option::deserialize")]
    pub cli_command: Option<String>,
    /// Human-readable run label.
    pub label: String,
    /// Deterministic root seed when authored.
    #[serde(deserialize_with = "Option::deserialize")]
    pub random_seed: Option<u64>,
    /// Controller-authored recorded-replay assignments for this worker group.
    #[serde(deserialize_with = "deserialize_planned_replay_traces")]
    pub planned_replay_traces: BTreeSet<PlannedReplayTrace>,
    /// Controller-authored run-wide corpus bounds for this worker group.
    ///
    /// Present only on a run the controller partitioned for a worker group;
    /// absent on every authored run. Omitted from the wire when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_corpus_bounds: Option<AuthoredCorpusBounds>,
    /// Outer sweep identifier (absent for a bare single run).
    #[serde(deserialize_with = "Option::deserialize")]
    pub sweep_id: Option<String>,
    /// Zero-based trial number.
    pub trial: u32,
    /// Sweep variation metadata (absent for a bare single run).
    #[serde(deserialize_with = "Option::deserialize")]
    pub variation: Option<VariationSpec>,
    /// Envelope-level template variables. Open bag.
    pub variables: serde_json::Map<String, serde_json::Value>,
}

fn deserialize_planned_replay_traces<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeSet<PlannedReplayTrace>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let traces = Vec::<PlannedReplayTrace>::deserialize(deserializer)?;
    let mut unique = BTreeSet::new();
    for trace in &traces {
        if !unique.insert(trace) {
            return Err(serde::de::Error::custom(
                "run.planned_replay_traces contains a duplicate assignment",
            ));
        }
    }
    if traces.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(serde::de::Error::custom(
            "run.planned_replay_traces must use canonical order",
        ));
    }
    Ok(traces.into_iter().collect())
}

impl BenchmarkRun {
    /// The profiling request cap of the run as its author wrote it.
    ///
    /// A worker-group run carries the controller's value in
    /// [`Self::authored_corpus_bounds`]: its own `cfg.phases` hold only the
    /// slice its group owns and must not be read for this. Without that field
    /// this uses the cap derived from the local phases. If that cap differs from
    /// the authored one the preparation digest differs and restoration refuses;
    /// otherwise absence alone does not prevent restoration. The deciding
    /// condition is the derived cap, not whether the phases were partitioned:
    /// partitioning can slice a phase's concurrency while leaving its request
    /// cap unchanged.
    #[must_use]
    pub fn authored_profiling_request_cap(&self) -> Option<u64> {
        match &self.authored_corpus_bounds {
            Some(bounds) => bounds.profiling_request_cap,
            None => self.cfg.profiling_request_cap(),
        }
    }

    /// Whether collection is enabled and the authored display mode is
    /// `realtime_dashboard`. Default dashboard runs may request live mode on
    /// key 5; a collection-disabled run must retain its specific rejection reason.
    #[must_use]
    pub fn is_gpu_telemetry_realtime_dashboard(&self) -> bool {
        self.cfg
            .gpu_telemetry
            .as_ref()
            .is_some_and(|policy| policy.enabled && policy.mode == "realtime_dashboard")
    }

    /// Whether live GPU telemetry publishes from the start of collection:
    /// `gpu_telemetry.mode: realtime_dashboard`, or the dashboard UI (the
    /// oracle forces realtime publication for a dashboard consumer,
    /// `_realtime_telemetry_publish_enabled`).
    #[must_use]
    pub fn is_gpu_telemetry_live_from_start(&self) -> bool {
        let is_realtime = self
            .cfg
            .gpu_telemetry
            .as_ref()
            .is_some_and(|policy| policy.enabled && policy.mode == "realtime_dashboard");
        let is_dashboard_ui = self
            .cfg
            .runtime
            .as_ref()
            .is_some_and(|runtime| runtime.ui == super::runtime::UiType::Dashboard);
        is_realtime || is_dashboard_ui
    }

    /// Validate canonical direct-run invariants before runtime factory binding.
    pub fn validate_run_outer(&self) -> Result<()> {
        ensure!(
            !self.benchmark_id.trim().is_empty(),
            "run.benchmark_id cannot be empty"
        );
        ensure!(
            !self.artifact_dir.as_os_str().is_empty(),
            "run.artifact_dir cannot be empty"
        );

        let has_datasets = self
            .cfg
            .datasets
            .as_ref()
            .is_some_and(|datasets| !datasets.is_empty());
        let has_streams = self.cfg.dataset_streams.is_some();
        if let Some(datasets) = self.cfg.datasets.as_ref() {
            ensure!(
                datasets.len() <= 1,
                "run.cfg.datasets must contain exactly one dataset; found {}",
                datasets.len()
            );
        }
        ensure!(
            !(has_datasets && has_streams),
            "run.cfg cannot author both datasets and dataset_streams"
        );
        if self.cfg.accuracy.is_some() {
            ensure!(
                has_datasets,
                "accuracy benchmarking requires a finite dataset and is not supported with dataset_streams"
            );
        }
        let is_accuracy = self.cfg.accuracy.is_some();
        ensure!(
            has_datasets || has_streams || is_accuracy,
            "run.cfg must contain exactly one dataset or one dataset_streams resource"
        );
        ensure!(
            has_streams == self.cfg.shadow_replay.is_some(),
            "run.cfg.dataset_streams and run.cfg.shadow_replay must be authored together"
        );
        if let Some(artifacts) = self.cfg.artifacts.as_ref() {
            artifacts.validate_outer()?;
        }
        // Runner-v2 runs (direct JSON decode, distributed roles) validate
        // through this entry point, not `validate`, so the finite-replay
        // eligibility rule must run here as well.
        crate::config::validate::validate_finite_replay_eligibility(&self.cfg)?;
        crate::config::validate::validate_tokenizer_server_url(&self.cfg)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wire_run() -> serde_json::Value {
        serde_json::json!({
            "benchmark_id": "b",
            "artifact_dir": "/tmp/x",
            "cfg": {},
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {},
        })
    }

    #[test]
    fn realtime_dashboard_mode_is_distinct_from_dashboard_ui_and_collection() {
        use crate::config::model::runtime::{Runtime, UiType};
        use crate::config::model::telemetry::GpuTelemetryConfig;

        let mut run: BenchmarkRun = serde_json::from_value(wire_run()).expect("wire run");
        assert!(!run.is_gpu_telemetry_realtime_dashboard());
        assert!(!run.is_gpu_telemetry_live_from_start());

        run.cfg.runtime = Some(Runtime {
            ui: UiType::Dashboard,
            ..Runtime::default()
        });
        run.cfg.gpu_telemetry = Some(GpuTelemetryConfig {
            enabled: true,
            mode: "summary".to_owned(),
            ..GpuTelemetryConfig::default()
        });
        assert!(!run.is_gpu_telemetry_realtime_dashboard());
        assert!(run.is_gpu_telemetry_live_from_start());

        run.cfg
            .gpu_telemetry
            .as_mut()
            .expect("telemetry configured above")
            .mode = "realtime_dashboard".to_owned();
        assert!(run.is_gpu_telemetry_realtime_dashboard());
        assert!(run.is_gpu_telemetry_live_from_start());

        run.cfg
            .gpu_telemetry
            .as_mut()
            .expect("telemetry configured above")
            .enabled = false;
        run.cfg.runtime = None;
        assert!(!run.is_gpu_telemetry_realtime_dashboard());
        assert!(!run.is_gpu_telemetry_live_from_start());
    }

    #[test]
    fn wire_requires_every_outer_field_including_null_and_empty_values() {
        for field in [
            "cli_command",
            "label",
            "random_seed",
            "planned_replay_traces",
            "sweep_id",
            "trial",
            "variation",
            "variables",
        ] {
            let mut value = wire_run();
            value
                .as_object_mut()
                .expect("wire run is an object")
                .remove(field);
            let result = serde_json::from_value::<BenchmarkRun>(value);
            assert!(result.is_err(), "missing field {field} was accepted");
            let error = result.expect_err("asserted above");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn variation_index_rejects_values_above_u32() {
        let mut value = wire_run();
        value["variation"] = serde_json::json!({
            "index": 4_294_967_296_u64,
            "label": "baseline",
            "values": {},
        });
        let error = serde_json::from_value::<BenchmarkRun>(value)
            .expect_err("variation index must be a u32");
        assert!(error.to_string().contains("4294967296"), "{error}");
    }

    #[test]
    fn none_optionals_emit_null_not_absent() {
        let run = BenchmarkRun {
            benchmark_id: "b".into(),
            artifact_dir: "/tmp/x".into(),
            cfg: BenchmarkConfig::default(),
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        };
        let v = serde_json::to_value(&run).unwrap();
        assert!(v.get("random_seed").is_some());
        assert_eq!(v["random_seed"], serde_json::Value::Null);
        assert_eq!(v["sweep_id"], serde_json::Value::Null);
    }

    #[test]
    fn authored_corpus_bounds_are_wire_inert_when_absent_and_strict_when_present() {
        let run: BenchmarkRun = serde_json::from_value(wire_run()).expect("wire run");
        assert_eq!(run.authored_corpus_bounds, None);
        assert!(
            serde_json::to_value(&run)
                .unwrap()
                .get("authored_corpus_bounds")
                .is_none(),
            "an unpartitioned run must not grow the controller-only key"
        );

        let mut value = wire_run();
        value["authored_corpus_bounds"] = serde_json::json!({"profiling_request_cap": 7});
        let run: BenchmarkRun = serde_json::from_value(value).expect("carried bounds");
        assert_eq!(
            run.authored_corpus_bounds,
            Some(AuthoredCorpusBounds {
                profiling_request_cap: Some(7)
            })
        );
        assert_eq!(run.authored_profiling_request_cap(), Some(7));
        assert_eq!(
            serde_json::to_value(&run).unwrap()["authored_corpus_bounds"],
            serde_json::json!({"profiling_request_cap": 7})
        );

        let mut value = wire_run();
        value["authored_corpus_bounds"] = serde_json::json!({"profiling_request_cap": null});
        let run: BenchmarkRun = serde_json::from_value(value).expect("explicit uncapped bounds");
        assert_eq!(run.authored_profiling_request_cap(), None);

        for bounds in [
            serde_json::json!({}),
            serde_json::json!({"profiling_request_cap": 7, "unexpected": true}),
        ] {
            let mut value = wire_run();
            value["authored_corpus_bounds"] = bounds.clone();
            assert!(
                serde_json::from_value::<BenchmarkRun>(value).is_err(),
                "{bounds} was accepted"
            );
        }
    }

    #[test]
    fn unknown_top_level_field_is_rejected() {
        let error = serde_json::from_value::<BenchmarkRun>(serde_json::json!({
            "benchmark_id": "b",
            "artifact_dir": "/tmp/x",
            "cfg": {},
            "unexpected": true,
        }))
        .expect_err("runner input must reject unknown top-level fields");
        assert!(error.to_string().contains("unexpected"));
    }

    #[test]
    fn variation_rejects_unknown_fields() {
        let error = serde_json::from_value::<BenchmarkRun>(serde_json::json!({
            "benchmark_id": "b",
            "artifact_dir": "/tmp/x",
            "cfg": {},
            "variation": {
                "index": 0,
                "label": "baseline",
                "unexpected": true,
            },
        }))
        .expect_err("variation must retain the strict runner schema");
        assert!(error.to_string().contains("unexpected"));
    }

    #[test]
    fn planned_replay_traces_reject_unknown_fields() {
        let error = serde_json::from_value::<BenchmarkRun>(serde_json::json!({
            "benchmark_id": "b",
            "artifact_dir": "/tmp/x",
            "cfg": {},
            "planned_replay_traces": [{
                "worker_group_id": 0,
                "trajectory_id": "trajectory-1",
                "trace_id": "trace-1",
                "unexpected": true,
            }],
        }))
        .expect_err("replay assignments must retain a strict schema");
        assert!(error.to_string().contains("unexpected"));
    }

    #[test]
    fn planned_replay_trace_requires_a_nullable_template_id() {
        let mut value = wire_run();
        value["planned_replay_traces"] = serde_json::json!([{
            "worker_group_id": 0,
            "template_trace_id": null,
            "trajectory_id": "trajectory-1",
            "trace_id": "trace-1",
        }]);
        serde_json::from_value::<BenchmarkRun>(value.clone())
            .expect("an explicit null template trace id is canonical");

        value["planned_replay_traces"][0]
            .as_object_mut()
            .expect("trace is an object")
            .remove("template_trace_id");
        let error = serde_json::from_value::<BenchmarkRun>(value)
            .expect_err("a missing nullable template trace id must be rejected");
        assert!(error.to_string().contains("template_trace_id"), "{error}");
    }

    #[test]
    fn validate_run_outer_rejects_missing_run_resources() {
        let run = BenchmarkRun {
            benchmark_id: " ".into(),
            artifact_dir: "".into(),
            cfg: BenchmarkConfig::default(),
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        };

        let error = run
            .validate_run_outer()
            .expect_err("canonical runner input requires an identity and resource");
        assert_eq!(error.to_string(), "run.benchmark_id cannot be empty");
    }

    #[test]
    fn validate_run_outer_redacts_tokenizer_url_validation_errors() {
        let mut value = wire_run();
        value["cfg"]["datasets"] = serde_json::json!([{
            "type": "synthetic",
            "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {}},
            "sampling": "sequential",
            "turn_delay_ratio": 1.0,
        }]);
        value["cfg"]["tokenizer"] = serde_json::json!({
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "server_url": "https://user:direct-wire-secret@example.test",
        });
        let run: BenchmarkRun = serde_json::from_value(value).expect("wire run");

        let error = run
            .validate_run_outer()
            .expect_err("direct-wire userinfo must be refused");
        assert!(!error.to_string().contains("direct-wire-secret"), "{error}");
    }

    #[test]
    fn validate_run_outer_rejects_multiple_datasets() {
        let dataset: crate::config::model::dataset::Dataset =
            serde_json::from_value(serde_json::json!({
                "type": "synthetic",
                "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {}},
                "sampling": "sequential",
                "turn_delay_ratio": 1.0,
            }))
            .expect("dataset");
        let run = BenchmarkRun {
            benchmark_id: "b".into(),
            artifact_dir: "/tmp/x".into(),
            cfg: BenchmarkConfig {
                datasets: Some(vec![dataset.clone(), dataset]),
                ..BenchmarkConfig::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        };

        let error = run
            .validate_run_outer()
            .expect_err("a canonical run may select only one finite dataset");
        assert_eq!(
            error.to_string(),
            "run.cfg.datasets must contain exactly one dataset; found 2"
        );
    }

    #[test]
    fn validate_run_outer_rejects_mixed_dataset_resources() {
        let cfg = BenchmarkConfig {
            datasets: Some(vec![
                serde_json::from_value(serde_json::json!({
                    "type": "synthetic",
                    "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {}},
                    "sampling": "sequential",
                    "turn_delay_ratio": 1.0,
                }))
                .expect("dataset"),
            ]),
            dataset_streams: Some(
                serde_json::from_value(serde_json::json!({
                    "items": [],
                    "reliability": {
                        "partition_retry_limit": 3,
                        "endpoint_retry_limit": 0,
                        "export_retry_limit": 3,
                        "retry_backoff_ms": 100,
                        "partition_holes_before_admission_fence": null,
                        "quarantines_before_admission_fence": null,
                        "endpoint_failures_before_admission_fence": null
                    },
                }))
                .expect("dataset streams"),
            ),
            ..Default::default()
        };
        let run = BenchmarkRun {
            benchmark_id: "b".into(),
            artifact_dir: "/tmp/x".into(),
            cfg,
            cli_command: None,
            label: String::new(),
            random_seed: None,
            planned_replay_traces: BTreeSet::new(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: serde_json::Map::new(),
        };

        let error = run
            .validate_run_outer()
            .expect_err("finite and streaming dataset resources are exclusive");
        assert_eq!(
            error.to_string(),
            "run.cfg cannot author both datasets and dataset_streams"
        );
    }

    /// Closure evidence: the Vec-first decode rejects duplicate assignments before collecting
    /// the set — stronger than sort-on-collect.
    #[test]
    fn planned_replay_traces_reject_duplicate_assignments() {
        let mut value = wire_run();
        value["planned_replay_traces"] = serde_json::json!([
            {"worker_group_id": 0, "template_trace_id": null, "trajectory_id": "t0", "trace_id": "g0"},
            {"worker_group_id": 0, "template_trace_id": null, "trajectory_id": "t0", "trace_id": "g0"},
        ]);
        let error = serde_json::from_value::<BenchmarkRun>(value)
            .expect_err("duplicate assignments refuse");
        assert!(
            error.to_string().contains("duplicate assignment"),
            "{error}"
        );
    }

    /// Closure evidence: a non-canonical (unsorted) authored order refuses.
    #[test]
    fn planned_replay_traces_reject_noncanonical_order() {
        let mut value = wire_run();
        value["planned_replay_traces"] = serde_json::json!([
            {"worker_group_id": 1, "template_trace_id": null, "trajectory_id": "t0", "trace_id": "g1"},
            {"worker_group_id": 0, "template_trace_id": null, "trajectory_id": "t0", "trace_id": "g0"},
        ]);
        let error =
            serde_json::from_value::<BenchmarkRun>(value).expect_err("non-canonical order refuses");
        assert!(error.to_string().contains("canonical order"), "{error}");
    }
}
