// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Workload-kind classification derived from the typed benchmark config.
//!
//! The protocol-v2 projection selects a workload implementation (`scheduled` vs
//! `graph`) from the run's dataset. This module is the single typed primitive
//! computed from [`BenchmarkConfig`], so the graph-format set has exactly one
//! source of truth and cannot drift between the typed model and the wire
//! projection.

use super::config::BenchmarkConfig;
use super::dataset::Dataset;

const BUILTIN_GRAPH_FORMATS: [&str; 11] = [
    "dag_jsonl",
    "conditional_graph",
    "weka_trace",
    "dynamo_trace",
    "aiperf_trace",
    "tracelab",
    "agent_recording",
    "otel_genai",
    "generated_agent",
    "agentic_mooncake",
    "applied_compute_agentic",
];

/// The workload implementation a run projects onto.
///
/// `StaticAccuracy` selects the protocol-v2 `static_accuracy` workload, routed
/// from `cfg.accuracy` being set rather than from a dataset format. `Agent`
/// likewise routes from `cfg.agent` being set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Time/rate/concurrency scheduled execution (the `scheduled` workload id).
    Scheduled,
    /// Direct whole-trace graph execution (the `graph` workload id).
    Graph,
    /// Native streaming shadow replay (the `shadow_replay` workload id).
    ShadowReplay,
    /// Static-accuracy evaluation (the `static_accuracy` workload id).
    StaticAccuracy,
    /// Live agent sessions as profile load (the `agent` workload id).
    Agent,
}

impl WorkloadKind {
    /// The built-in workload identifier this kind projects to.
    pub fn workload_id(self) -> &'static str {
        match self {
            WorkloadKind::Scheduled => "scheduled",
            WorkloadKind::Graph => "graph",
            WorkloadKind::ShadowReplay => "shadow_replay",
            WorkloadKind::StaticAccuracy => "static_accuracy",
            WorkloadKind::Agent => "agent",
        }
    }
}

/// Return whether a dataset format/type token selects the graph workload.
///
/// The token is a dataset's native format (`dag_jsonl`, `weka_trace`, …) or, for
/// the loose wire shortcut, its `type` discriminant. Classification consults
/// the built-in inventory exposed by [`builtin_graph_formats`].
pub fn is_graph_format(token: Option<&str>) -> bool {
    token.is_some_and(is_builtin_graph_format)
}

/// Return whether a format is linked into the built-in graph-input resolver.
pub fn is_builtin_graph_format(format: &str) -> bool {
    BUILTIN_GRAPH_FORMATS.contains(&format)
}

/// Whether recorded node starts are absolute offsets from the run origin.
///
/// Graph fixed-schedule admission and executor flags must use the same format
/// contract: other formats anchor starts at node readiness, not the run origin.
pub fn format_honours_absolute_start_offsets(format: &str) -> bool {
    matches!(format, "weka_trace" | "tracelab")
}

/// Whether a format can replay a recorded fixed schedule.
///
/// `dag_jsonl` qualifies: its turns carry an optional absolute `timestamp` that
/// lowering keeps as node metadata and preparation stamps as an absolute
/// `arrival_offset_us` floor under a fixed schedule, and the oracle's
/// `FixedScheduleStrategy` schedules those turns on the same absolute timeline.
/// It is excluded from [`format_honours_absolute_start_offsets`] because its
/// timestamps are only authoritative under a fixed schedule — agentic-replay
/// loop plans place nodes on their own timeline.
pub fn format_honours_fixed_schedule(format: &str) -> bool {
    format_honours_absolute_start_offsets(format) || format == "dag_jsonl"
}

/// Return the built-in graph-input format identifiers in authored order.
pub fn builtin_graph_formats() -> &'static [&'static str] {
    &BUILTIN_GRAPH_FORMATS
}

/// Whether a typed file or public dataset selects a built-in graph workload.
///
/// Classification does not establish that a particular source adapter supports
/// the format; preparation owns that admission and its diagnostics.
pub fn is_graph_dataset(dataset: &Dataset) -> bool {
    is_graph_format(dataset_format_token(dataset))
}

/// The native format token of a typed dataset, if it carries one.
///
/// Synthetic datasets have no format token (they are never graph datasets);
/// file and public datasets carry their loader format.
pub fn dataset_format_token(dataset: &Dataset) -> Option<&str> {
    match dataset {
        Dataset::Synthetic(_) => None,
        Dataset::File(file) => file.format.as_deref(),
        Dataset::Public(public) => Some(public.format.as_str()),
        // Agent task corpora are never graph datasets and carry no loader
        // format token.
        Dataset::AgentTasks(_) => None,
    }
}

/// Whether any authored phase selects `timing_mode: agentic_replay`.
///
/// This is a run's whole agentic timing intent. Planning stamps a scenario's
/// `agentic_replay` lock onto every profiling phase the runtime holds to that
/// lock (an exact, case-sensitive canonical name or an explicit kind), so the
/// scenario registry adds nothing here; reading only the phases keeps
/// config-time validation and the runtime on one answer. A kindless
/// non-canonical phase (e.g. the case-variant `Profiling`) that would run as
/// profiling is neither stamped nor timing-checked, so the runtime
/// scenario-lock validator refuses it by name
/// ([`is_unrecognised_profiling_phase`](super::phase::is_unrecognised_profiling_phase)).
pub fn authored_agentic_timing(cfg: &BenchmarkConfig) -> bool {
    cfg.phases.as_deref().into_iter().flatten().any(|phase| {
        phase
            .common
            .timing_mode
            .as_deref()
            .is_some_and(|mode| mode.eq_ignore_ascii_case("agentic_replay"))
    })
}

/// Whether a scheduled phase consumes the global idle-gap cap through the
/// existing `PhaseSpec::AgenticReplay` execution path.
///
/// Callers must also require the scheduled workload kind: graph and shadow
/// replay have their own consumer contracts and do not use this predicate.
pub fn scheduled_agentic_replay_consumes_idle_cap(cfg: &BenchmarkConfig) -> bool {
    authored_agentic_timing(cfg)
}

/// Whether any authored phase is a *profiling* `fixed_schedule` phase.
///
/// A fixed-schedule warmup does not count: the oracle's
/// `get_profiling_phases()` scope is what makes `--ignore-trace-delays` inert
/// and what routes a WEKA run to the graph arm, and a warmup-only fixed
/// schedule must not change either decision.
pub fn has_profiling_fixed_schedule(cfg: &BenchmarkConfig) -> bool {
    use super::phase::{PhaseRole, semantic_phase_role};

    cfg.phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|phase| {
            matches!(phase.kind, super::phase::PhaseKind::FixedSchedule { .. })
                && semantic_phase_role(
                    &phase.common.name,
                    phase.common.kind,
                    phase.common.exclude_from_results,
                ) == PhaseRole::Profiling
        })
}

/// Resolve the replay engine for a config's first dataset.
///
/// This is the single config-level seam over
/// [`ReplayEngine::resolve_for_run`](super::replay_engine::ReplayEngine::resolve_for_run):
/// every consumer that holds a `BenchmarkConfig` resolves through it. Reads
/// `datasets.first()`, matching `workload_kind`'s single-dataset
/// classification; `validate_run_outer` rejects a multi-dataset run.
///
/// The agentic timing intent is [`authored_agentic_timing`] alone: planning
/// stamps a scenario lock only onto the phases the runtime holds to it, so
/// reading the scenario here would make config-time validation and runtime
/// disagree for a kindless case-variant phase name.
pub fn resolve_replay_engine(
    cfg: &BenchmarkConfig,
) -> Result<super::replay_engine::ReplayEngine, String> {
    let format = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .and_then(dataset_format_token);
    super::replay_engine::ReplayEngine::resolve_for_run(
        format,
        cfg.replay_engine.as_deref(),
        has_profiling_fixed_schedule(cfg),
        authored_agentic_timing(cfg),
    )
}

/// Whether a graph-input config executes on the trajectory replay engine:
/// `lower_legacy_agentic` for `weka_trace`, the `dag_jsonl` agentic lowering
/// for an agentic `dag_jsonl` run.
///
/// Those are the only lowerings that honor run-level `finite_replay`. A config
/// that authors `finite_replay` on any other workload would have the flag
/// silently ignored, and the implied default request bound cleared, so
/// materialization rejects it.
pub fn selects_trajectory_replay_engine(cfg: &BenchmarkConfig) -> Result<bool, String> {
    if workload_kind(cfg) != WorkloadKind::Graph {
        return Ok(false);
    }
    resolve_replay_engine(cfg).map(|engine| engine.is_trajectory())
}

/// Classify a benchmark config's workload from its datasets and accuracy block.
///
/// A run with an agent block (`cfg.agent` is `Some`) yields
/// [`WorkloadKind::Agent`]; a run authoring a native stream resource yields
/// [`WorkloadKind::ShadowReplay`]; a run whose (single) dataset is a graph
/// format yields [`WorkloadKind::Graph`]. An explicit `graph` selector also
/// selects graph when the source format is not yet known, as with an untyped
/// remote input; `trajectory` is not a graph-workload selector. A run with an
/// accuracy block (`cfg.accuracy` is `Some`)
/// yields [`WorkloadKind::StaticAccuracy`]; every other configuration —
/// including an absent dataset list — yields [`WorkloadKind::Scheduled`].
///
/// This is classification only. It must not reject the mixed
/// `datasets`+`dataset_streams` shape: `config::validate` and
/// `BenchmarkRun::validate_run_outer` own that rejection and produce better
/// messages.
pub fn workload_kind(cfg: &BenchmarkConfig) -> WorkloadKind {
    if cfg.agent.is_some() {
        return WorkloadKind::Agent;
    }
    if cfg.accuracy.is_some() {
        return WorkloadKind::StaticAccuracy;
    }
    if cfg.dataset_streams.is_some() {
        return WorkloadKind::ShadowReplay;
    }
    let is_graph = cfg
        .datasets
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(is_graph_dataset);
    let has_untyped_file_dataset = cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
        .is_some_and(|dataset| matches!(dataset, Dataset::File(file) if file.format.is_none()));
    if is_graph
        || (has_untyped_file_dataset
            && cfg
                .replay_engine
                .as_deref()
                .is_some_and(|engine| engine.trim().eq_ignore_ascii_case("graph")))
    {
        WorkloadKind::Graph
    } else {
        WorkloadKind::Scheduled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::model::dataset::{
        AgentTaskSource, AgentTasksDataset, Distribution, FileDataset, Prompts, PublicDataset,
        Sampling, Synthetic,
    };

    #[test]
    fn fixed_schedule_admission_covers_timestamped_dag_jsonl() {
        for format in ["weka_trace", "tracelab", "dag_jsonl"] {
            assert!(format_honours_fixed_schedule(format), "{format}");
        }
        for format in ["agent_recording", "conditional_graph", "otel_genai"] {
            assert!(!format_honours_fixed_schedule(format), "{format}");
        }
        // Only the always-absolute formats anchor recorded starts outside a
        // fixed schedule; a dag_jsonl timestamp stays inert there.
        assert!(!format_honours_absolute_start_offsets("dag_jsonl"));
    }

    #[test]
    fn all_builtin_formats_select_the_graph_workload() {
        assert_eq!(
            builtin_graph_formats(),
            &[
                "dag_jsonl",
                "conditional_graph",
                "weka_trace",
                "dynamo_trace",
                "aiperf_trace",
                "tracelab",
                "agent_recording",
                "otel_genai",
                "generated_agent",
                "agentic_mooncake",
                "applied_compute_agentic",
            ]
        );
        for format in builtin_graph_formats() {
            assert!(is_graph_format(Some(*format)), "{format}");
        }
        assert!(!is_graph_format(None));
        assert!(!is_graph_format(Some("single_turn")));
    }

    fn synthetic_dataset() -> Dataset {
        Dataset::Synthetic(Synthetic {
            system_prompt: None,
            context_mode: None,
            prompts: Prompts {
                batch_size: 1,
                isl: Distribution {
                    mean: Some(128.0),
                    ..Default::default()
                },
                osl: None,
                num_prefix_prompts: None,
                prefix_prompt_length: None,
                block_size: None,
                corpus: None,
                sequence_distribution: None,
                random_range_ratio: None,
                random_corpus_style: Default::default(),
                prefix_reuse_fraction: None,
                prefix_reuse_ratio: None,
                cache_bust: None,
            },
            prefix_prompts: None,
            images: None,
            audio: None,
            video: None,
            rankings: None,
            sampling: Sampling("sequential".into()),
            turns: None,
            turn_delay_ratio: 1.0,
            entries: Some(1),
            random_seed: None,
            num_conversations: None,
            turn_delay_ms: None,
            end_conversation_on_truncation: None,
        })
    }

    fn file_dataset(format: &str) -> Dataset {
        Dataset::File(FileDataset {
            system_prompt: None,
            context_mode: None,
            format: Some(format.to_string()),
            weka_nested_timestamp_basis: None,
            sampling: Sampling("sequential".into()),
            options: serde_json::Map::new(),
            path: Some("/tmp/trace.jsonl".into()),
            resolved_version: None,
            resolved_sha256: None,
            entries: None,
            random_seed: None,
            osl: None,
            prompts: None,
            records: None,
            synthesis: None,
            graph: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        })
    }

    fn public_dataset(format: &str) -> Dataset {
        Dataset::Public(PublicDataset {
            system_prompt: None,
            context_mode: None,
            osl: None,
            name: "graph-fixture".to_owned(),
            format: format.to_owned(),
            source: serde_json::json!({"url": "https://example.invalid/trace.jsonl"}),
            options: serde_json::Map::new(),
            weka_nested_timestamp_basis: None,
            sampling: Sampling("sequential".into()),
            entries: None,
            entries_explicit: None,
            random_seed: None,
            prompts: None,
            synthesis: None,
            cache_bust: None,
            prefetch_media_urls: false,
            end_conversation_on_truncation: None,
        })
    }

    #[test]
    fn typed_file_and_public_datasets_share_graph_classification() {
        for format in builtin_graph_formats() {
            for dataset in [file_dataset(format), public_dataset(format)] {
                assert!(is_graph_dataset(&dataset), "{format}: {dataset:?}");
                assert_eq!(workload_kind(&cfg_with(dataset)), WorkloadKind::Graph);
            }
        }
    }

    #[test]
    fn non_graph_dataset_kinds_do_not_select_graph_workload() {
        for dataset in [
            synthetic_dataset(),
            file_dataset("single_turn"),
            public_dataset("single_turn"),
            file_dataset("unknown_graph_format"),
            public_dataset("unknown_graph_format"),
            Dataset::AgentTasks(AgentTasksDataset {
                source: AgentTaskSource {
                    instructions: "/tmp/tasks.jsonl".into(),
                },
            }),
        ] {
            assert!(!is_graph_dataset(&dataset), "{dataset:?}");
            assert_eq!(workload_kind(&cfg_with(dataset)), WorkloadKind::Scheduled);
        }
    }

    fn cfg_with(dataset: Dataset) -> BenchmarkConfig {
        BenchmarkConfig {
            datasets: Some(vec![dataset]),
            ..BenchmarkConfig::default()
        }
    }

    #[test]
    fn synthetic_dataset_is_scheduled() {
        assert_eq!(
            workload_kind(&cfg_with(synthetic_dataset())),
            WorkloadKind::Scheduled
        );
    }

    #[test]
    fn dag_jsonl_dataset_is_graph() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("dag_jsonl"))),
            WorkloadKind::Graph
        );
    }

    #[test]
    fn weka_trace_dataset_is_graph() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("weka_trace"))),
            WorkloadKind::Graph
        );
    }

    #[test]
    fn only_explicit_graph_selects_graph_without_a_typed_dataset_format() {
        let mut dataset = file_dataset("weka_trace");
        let Dataset::File(file) = &mut dataset else {
            panic!("fixture authors a file dataset")
        };
        file.format = None;
        for (engine, expected) in [
            ("graph", WorkloadKind::Graph),
            ("trajectory", WorkloadKind::Scheduled),
        ] {
            let cfg = BenchmarkConfig {
                datasets: Some(vec![dataset.clone()]),
                replay_engine: Some(engine.to_owned()),
                ..BenchmarkConfig::default()
            };
            assert_eq!(workload_kind(&cfg), expected, "{engine}");
        }
    }

    #[test]
    fn tracelab_dataset_is_graph() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("tracelab"))),
            WorkloadKind::Graph
        );
    }

    #[test]
    fn otel_genai_dataset_is_graph() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("otel_genai"))),
            WorkloadKind::Graph
        );
    }

    #[test]
    fn generated_agent_dataset_is_graph() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("generated_agent"))),
            WorkloadKind::Graph
        );
    }

    #[test]
    fn non_graph_file_format_is_scheduled() {
        assert_eq!(
            workload_kind(&cfg_with(file_dataset("single_turn"))),
            WorkloadKind::Scheduled
        );
    }

    #[test]
    fn typed_linear_replay_engine_graph_is_generic_linear() {
        let mut cfg = cfg_with(file_dataset("single_turn"));
        cfg.replay_engine = Some("graph".to_owned());
        assert_eq!(workload_kind(&cfg), WorkloadKind::Scheduled);
    }

    #[test]
    fn absent_datasets_default_to_scheduled() {
        assert_eq!(
            workload_kind(&BenchmarkConfig::default()),
            WorkloadKind::Scheduled
        );
    }

    #[test]
    fn agent_block_selects_the_agent_workload() {
        let cfg = BenchmarkConfig {
            agent: Some(super::super::agent::Agent {
                kind: super::super::agent::AgentKind::Native,
                preset: crate::model::agent::spec::AgentPresetId::Echo,
                limits: super::super::agent::AgentLimitsConfig {
                    model_calls: 4,
                    wall_time_seconds: None,
                    command_timeout_seconds: None,
                    context_tokens: None,
                    enable_summarize: None,
                    proactive_summarization_threshold: None,
                    consecutive_format_errors: None,
                    max_parallel_tool_calls: None,
                },
                sampling: super::super::agent::AgentSamplingConfig {
                    temperature: 0.0,
                    max_output_tokens: 16,
                },
                retry: None,
                environment: Default::default(),
                trajectory: Default::default(),
                delegation: None,
            }),
            ..BenchmarkConfig::default()
        };
        assert_eq!(workload_kind(&cfg), WorkloadKind::Agent);
        assert_eq!(WorkloadKind::Agent.workload_id(), "agent");
        // The agent block wins over a graph-format dataset pairing (validation
        // owns the refusal of that contradictory shape).
        let mut cfg = cfg;
        cfg.datasets = Some(vec![file_dataset("dag_jsonl")]);
        assert_eq!(workload_kind(&cfg), WorkloadKind::Agent);
    }
}
