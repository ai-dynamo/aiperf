// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Typed runner-consumed benchmark configuration.
//!
//! Deserialization fails closed: every model struct denies unknown fields, so
//! an unrecognized key is a decode error, never silently dropped.

use serde::{Deserialize, Serialize};

use super::artifacts::Artifacts;
use super::content_server::ContentServerConfig;
use super::dataset::Dataset;
use super::endpoint::Endpoint;
use super::export::Export;
use super::metrics::Metrics;
use super::models::Models;
use super::phase::{Phase, PhaseKind, PhaseRole, infer_phase_role};
use super::runtime::Runtime;
use super::telemetry::{GpuTelemetryConfig, NetworkLatencyConfig, ServerMetricsConfig};
use super::tokenizer::Tokenizer;
use super::transport::Transport;

/// The AgentPerf v2 loop scenario identifier (Python `AGENTPERF_V2`).
pub const AGENTPERF_V2_SCENARIO: &str = "agentperf-v2";

/// Accuracy policy present only when `--accuracy-benchmark` is set.
///
/// Optional fields serialize as explicit nulls.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Accuracy {
    /// Benchmark id (`--accuracy-benchmark`, e.g. `mmlu`).
    pub benchmark: String,
    /// Chain-of-thought toggle (`--accuracy-enable-cot`/`--accuracy-no-enable-cot`; null default).
    pub enable_cot: Option<bool>,
    /// Grader id (`--accuracy-grader`; null default).
    pub grader: Option<String>,
    /// Grading engine (`--accuracy-grader-engine`; null selects the per-grader
    /// default — native where the Rust grader is proven equivalent to the
    /// oracle or the python engine cannot serve it (`code_execution`, extension
    /// graders), otherwise the oracle-backed `python` engine). Engine
    /// names are `python` and `native`; the default is chosen per grader.
    pub grader_engine: Option<crate::model::metrics::GraderEngine>,
    /// Few-shot example count (`--accuracy-n-shots`; null default).
    pub n_shots: Option<i64>,
    /// System prompt override (`--accuracy-system-prompt`; null default).
    pub system_prompt: Option<String>,
    /// Selected task ids (`--accuracy-tasks`; null default).
    pub tasks: Option<Vec<String>>,
    /// Verbose grader output (`--accuracy-verbose`; false default).
    pub verbose: bool,
}

/// User-authored environment provenance for a benchmark run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    /// Free-form endpoint hardware description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware: Option<String>,
    /// Endpoint placement relative to recorded tool execution.
    pub endpoint_placement: String,
}

/// Unauthored lower bound of the trajectory-start window (the Python AIPerf
/// phase model's `trajectory_start_min_ratio`). The materializer applies it
/// when neither an authored value nor the scenario's locked bound supplies
/// one, so the wire always carries a concrete bound.
pub const DEFAULT_TRAJECTORY_START_MIN_RATIO: f64 = 0.25;

/// Unauthored upper bound of the trajectory-start window (the Python AIPerf
/// phase model's `trajectory_start_max_ratio`), applied the same way.
pub const DEFAULT_TRAJECTORY_START_MAX_RATIO: f64 = 0.75;

/// Authored dataset members lost by execution-only lowering or path resolution.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputConfigDataset {
    /// Plan-layer dataset name; runtime's single dataset DTO does not own it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Original path spelling, never used to acquire execution resources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<std::path::PathBuf>,
}

/// The runner-consumed benchmark configuration.
///
/// Unset sections are omitted from serialized requests.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkConfig {
    /// Authored-field paths for the exported input-config projection. This is
    /// producer provenance, not execution policy; values come from resolved cfg.
    ///
    /// It is also the typed run's authorship record — the analogue of
    /// pydantic's `model_fields_set` — and the tokenizer capability rule reads
    /// the `tokenizer.*` leaves to tell an authored tokenizer from the
    /// materialized default (`aiperf_engine::runtime::registry_validation`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_config_fields: Option<std::collections::BTreeSet<String>>,
    /// Authored dataset names and path spellings retained across execution-only
    /// lowering. These values affect only the redacted input-config view.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub input_config_datasets: std::collections::BTreeMap<usize, InputConfigDataset>,
    /// Model-selection policy (`cfg.models`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub models: Option<Models>,
    /// Default endpoint profile (`cfg.endpoint`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<Endpoint>,
    /// Tokenizer acquisition policy (`cfg.tokenizer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<Tokenizer>,
    /// Inline transport selection (`cfg.transport`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transport: Option<Transport>,
    /// Worker/worker group runtime policy (`cfg.runtime`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<Runtime>,
    /// Native logging threshold (`cfg.logging`). The parent consumes this one
    /// resolved value for its existing subscriber and execution-child directive.
    #[serde(default)]
    pub logging: crate::config::logging::Logging,
    /// Native metrics policy (`cfg.metrics`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    /// Native output policy (`cfg.artifacts`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Artifacts>,
    /// User-authored environment provenance (`cfg.metadata`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Metadata>,
    /// Canonical single-dataset list (`cfg.datasets`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datasets: Option<Vec<Dataset>>,
    /// Native streaming dataset resources (`cfg.dataset_streams`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_streams: Option<super::dataset_stream::DatasetStreams>,
    /// Shadow-replay execution policy (`cfg.shadow_replay`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_replay: Option<super::dataset_stream::ShadowReplay>,
    /// Ordered phase policy (`cfg.phases`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phases: Option<Vec<Phase>>,
    /// Post-report export policy (`cfg.export`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export: Option<Export>,
    /// Raw GPU-telemetry policy (`cfg.gpu_telemetry`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_telemetry: Option<GpuTelemetryConfig>,
    /// Raw server-metrics policy (`cfg.server_metrics`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_metrics: Option<ServerMetricsConfig>,
    /// Raw network-latency policy (`cfg.network_latency`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_latency: Option<NetworkLatencyConfig>,
    /// Content-server delivery policy (`cfg.content_server`). Unlike the
    /// telemetry policies this section is omitted entirely when unconfigured:
    /// absent means the run owns no content server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_server: Option<ContentServerConfig>,
    // These fields are always emitted, including their defaults.
    /// Accuracy-benchmark policy (`cfg.accuracy`; null unless an accuracy run).
    #[serde(default)]
    pub accuracy: Option<Accuracy>,
    /// Live-agent workload policy (`cfg.agent`; null unless an agent run).
    /// Present selects `WorkloadKind::Agent` (see `workload_kind`).
    #[serde(default)]
    pub agent: Option<super::agent::Agent>,
    /// Per-endpoint override profiles (`cfg.endpoint_profiles`; empty by default).
    #[serde(default)]
    pub endpoint_profiles: serde_json::Map<String, serde_json::Value>,
    /// Named submission scenario (`cfg.scenario`; `--scenario`).
    #[serde(default)]
    pub scenario: Option<String>,
    /// Replay engine (`trajectory`|`graph`, CLI `--replay-engine`).
    /// Unset resolves per dataset format through
    /// [`ReplayEngine::resolve_for_run`](super::replay_engine::ReplayEngine::resolve_for_run):
    /// `weka_trace` defaults to trajectory (graph under a profiling
    /// `fixed_schedule`), `dag_jsonl` under agentic timing defaults to
    /// trajectory, and every other graph input defaults to graph.
    #[serde(default)]
    pub replay_engine: Option<String>,
    /// Global idle cap for graph replay or scheduled `agentic_replay`
    /// (`--system-idle-gap-cap-seconds`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Align agentic replay phase starts at one shared wall-clock instant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burst_phase_starts: Option<bool>,
    /// Opt-in finite agentic replay: each selected root runs once
    /// at its recorded turn 0 with no lane recycle and whole-tree drain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_replay: Option<bool>,
    /// Ignore relative inter-turn delays in scheduled runtime timing views while
    /// preserving absolute timestamps. Graph mode instead ignores recorded edge
    /// delays so nodes fire as soon as their inputs are ready (`--ignore-trace-delays`).
    #[serde(default)]
    pub ignore_trace_delays: bool,
    /// Recorded-graph trajectory-start window upper ratio (`--trajectory-start-max-ratio`).
    ///
    /// The materializer resolves the window (an authored bound beats the
    /// scenario's locked bound, which beats [`DEFAULT_TRAJECTORY_START_MAX_RATIO`])
    /// before the run crosses the wire, so the direct-request boundary requires
    /// the concrete value; `online_execution` reads it verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_start_max_ratio: Option<f64>,
    /// Recorded-graph trajectory-start window lower ratio (`--trajectory-start-min-ratio`);
    /// see [`BenchmarkConfig::trajectory_start_max_ratio`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_start_min_ratio: Option<f64>,
    /// Escape hatch that relaxes cross-field validation (`--unsafe-override`).
    #[serde(default)]
    pub unsafe_override: bool,
    /// InferenceX AgentX diagnostic policy (`--agentx-fast`).
    ///
    /// This is a declared execution mode, not a workflow-level canonicality
    /// decision. The mode forces one cache-pressure warmup request per lane
    /// and a 1,200-second profile; external collectors still own reuse and
    /// publication policy.
    #[serde(default, skip_serializing_if = "is_false")]
    pub agentx_fast: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl BenchmarkConfig {
    /// Largest request count across the run's profiling phases.
    ///
    /// The oracle caps streaming public-dataset loads at this value, selecting
    /// phases through the kind backfill; the native engine applies the same
    /// bound when building public datasets. A phase
    /// contributes only when it resolves to the profiling role (explicit
    /// `kind` or the canonical `profiling` name) and carries a request bound.
    pub fn profiling_request_cap(&self) -> Option<u64> {
        self.phases
            .as_deref()?
            .iter()
            .filter(|phase| {
                infer_phase_role(&phase.common.name, phase.common.kind)
                    == Some(PhaseRole::Profiling)
            })
            .filter_map(|phase| phase.common.requests)
            .max()
    }

    /// The trace timestamp window `(start_offset, end_offset)` in
    /// milliseconds that trace loaders apply to every row before grouping.
    ///
    /// The oracle reads it from the first phase exposing either offset, so the
    /// window filters the one shared dataset, not each phase separately.
    pub fn trace_timestamp_window(&self) -> Option<(Option<i64>, Option<i64>)> {
        self.phases
            .as_deref()?
            .iter()
            .find_map(|phase| match &phase.kind {
                PhaseKind::FixedSchedule {
                    start_offset,
                    end_offset,
                    ..
                } if start_offset.is_some() || end_offset.is_some() => {
                    Some((*start_offset, *end_offset))
                }
                _ => None,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_replay_defaults_off_and_round_trips() {
        assert_eq!(BenchmarkConfig::default().finite_replay, None);
        let cfg = BenchmarkConfig {
            finite_replay: Some(true),
            ..BenchmarkConfig::default()
        };
        let back: BenchmarkConfig =
            serde_json::from_value(serde_json::to_value(&cfg).expect("serialize BenchmarkConfig"))
                .expect("deserialize BenchmarkConfig");
        assert_eq!(back.finite_replay, Some(true));
    }

    #[test]
    fn benchmark_config_serde_round_trips() {
        let cfg = BenchmarkConfig {
            scenario: Some("smoke".to_string()),
            burst_phase_starts: Some(true),
            trajectory_start_min_ratio: Some(0.25),
            trajectory_start_max_ratio: Some(0.75),
            unsafe_override: true,
            agentx_fast: true,
            ..BenchmarkConfig::default()
        };
        let value = serde_json::to_value(&cfg).expect("serialize BenchmarkConfig");
        let back: BenchmarkConfig =
            serde_json::from_value(value.clone()).expect("deserialize BenchmarkConfig");
        let value_again = serde_json::to_value(&back).expect("re-serialize BenchmarkConfig");
        assert_eq!(value, value_again);
        assert_eq!(back.scenario.as_deref(), Some("smoke"));
        assert_eq!(back.burst_phase_starts, Some(true));
        assert!(back.unsafe_override);
        assert!(back.agentx_fast);
        assert_eq!(back.trajectory_start_min_ratio, Some(0.25));
        assert_eq!(back.trajectory_start_max_ratio, Some(0.75));
    }

    #[test]
    fn an_omitted_trajectory_window_stays_unauthored() {
        // At the typed level absence stays distinguishable from an authored
        // `0.25`; the materializer resolves the documented defaults before the
        // run crosses the direct-request boundary (which requires concrete,
        // non-null bounds).
        let decoded: BenchmarkConfig = serde_json::from_str("{}").expect("empty config decodes");
        assert_eq!(decoded.trajectory_start_min_ratio, None);
        assert_eq!(decoded.trajectory_start_max_ratio, None);
        let value = serde_json::to_value(&decoded).expect("serialize decoded default");
        assert!(value.get("trajectory_start_min_ratio").is_none());
        assert_eq!(
            value,
            serde_json::to_value(BenchmarkConfig::default()).expect("serialize derived default"),
        );
    }

    #[test]
    fn unknown_top_level_sections_are_rejected_at_direct_decode() {
        for section in ["slos", "sidecars", "failure_policy"] {
            let error = serde_json::from_value::<BenchmarkConfig>(serde_json::json!({
                section: {},
            }))
            .expect_err("removed config section must not be accepted");
            assert!(error.to_string().contains(section), "{section}: {error}");
        }
    }

    #[test]
    fn accuracy_rejects_unknown_fields_at_direct_decode() {
        let error = serde_json::from_value::<Accuracy>(serde_json::json!({
            "benchmark": "mmlu",
            "verbose": false,
            "legacy_accuracy_setting": true,
        }))
        .expect_err("accuracy must be a closed wire object");
        assert!(
            error.to_string().contains("legacy_accuracy_setting"),
            "{error}"
        );
    }

    fn concurrency_phase(name: &str, kind: Option<&str>, requests: Option<u64>) -> Phase {
        let mut value = serde_json::json!({
            "name": name,
            "type": "concurrency",
            "concurrency": 1,
            "exclude_from_results": false,
            "seamless": false,
        });
        if let Some(kind) = kind {
            value["kind"] = serde_json::json!(kind);
        }
        if let Some(requests) = requests {
            value["requests"] = serde_json::json!(requests);
        }
        serde_json::from_value(value).expect("phase fixture")
    }

    #[test]
    fn trace_timestamp_window_reads_the_first_phase_exposing_an_offset() {
        let parse = |phases: serde_json::Value| -> BenchmarkConfig {
            serde_json::from_value(serde_json::json!({ "phases": phases })).unwrap()
        };
        assert_eq!(BenchmarkConfig::default().trace_timestamp_window(), None);
        let cfg = parse(serde_json::json!([
            {"name": "warmup", "type": "concurrency", "requests": 2, "concurrency": 1,
                "exclude_from_results": false, "seamless": false},
            {"name": "a", "type": "fixed_schedule", "exclude_from_results": false,
                "seamless": false, "auto_offset": true},
            {"name": "b", "type": "fixed_schedule", "end_offset": 20,
                "exclude_from_results": false, "seamless": false, "auto_offset": true},
            {"name": "c", "type": "fixed_schedule", "start_offset": 5, "end_offset": 9,
                "exclude_from_results": false, "seamless": false, "auto_offset": true}
        ]));
        assert_eq!(cfg.trace_timestamp_window(), Some((None, Some(20))));
    }

    #[test]
    fn profiling_request_cap_is_none_without_phases() {
        assert_eq!(BenchmarkConfig::default().profiling_request_cap(), None);
    }

    #[test]
    fn profiling_request_cap_reads_the_explicit_profiling_kind() {
        let cfg = BenchmarkConfig {
            phases: Some(vec![
                concurrency_phase("warmup", Some("warmup"), Some(500)),
                concurrency_phase("measure", Some("profiling"), Some(100)),
            ]),
            ..BenchmarkConfig::default()
        };
        assert_eq!(cfg.profiling_request_cap(), Some(100));
    }

    #[test]
    fn profiling_request_cap_infers_canonical_phase_names() {
        // Mirrors the oracle's `infer_legacy_phase_kind` backfill: canonical
        // names carry their role, and a kindless non-canonical name has none.
        let cfg = BenchmarkConfig {
            phases: Some(vec![
                concurrency_phase("warmup", None, Some(900)),
                concurrency_phase("custom", None, Some(999)),
                concurrency_phase("profiling", None, Some(200)),
            ]),
            ..BenchmarkConfig::default()
        };
        assert_eq!(cfg.profiling_request_cap(), Some(200));
    }

    #[test]
    fn profiling_request_cap_takes_the_largest_profiling_requests() {
        let cfg = BenchmarkConfig {
            phases: Some(vec![
                concurrency_phase("profiling", None, Some(100)),
                concurrency_phase("second", Some("profiling"), Some(300)),
                concurrency_phase("warmup", None, Some(900)),
            ]),
            ..BenchmarkConfig::default()
        };
        assert_eq!(cfg.profiling_request_cap(), Some(300));
    }

    #[test]
    fn profiling_request_cap_is_none_when_profiling_phases_lack_requests() {
        let cfg = BenchmarkConfig {
            phases: Some(vec![concurrency_phase("profiling", None, None)]),
            ..BenchmarkConfig::default()
        };
        assert_eq!(cfg.profiling_request_cap(), None);
    }
}
