// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure run-scoped artifact and export planning.
//!
//! Report recording and selected-summary rendering stay in `aiperf-results`; this
//! module owns the time-free vocabulary and resolved-run lowering they share.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, PathBuf};

use anyhow::{Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::model::BenchmarkRun;
use crate::cpython_compat::repr::float_str;
use crate::model::report::profile_contract::ProfileArtifactContract;
use sha2::{Digest, Sha256};
use {
    crate::config::model::dataset::CacheBustTarget, crate::config::model::dataset::ContextMode,
    crate::config::model::dataset::Dataset,
};
use {
    crate::config::model::phase::Phase, crate::config::model::phase::PhaseKind,
    crate::config::model::phase::PhaseRole, crate::config::model::phase::infer_phase_role,
};
use {
    crate::config::model::workload_kind::WorkloadKind,
    crate::config::model::workload_kind::workload_kind,
};

use crate::model::report::agentx_provenance::{
    AGENTX_PINNED_HF_REVISION, AGENTX_PINNED_HF_SPLIT, AGENTX_PINNED_HF_SUBSET, AGENTX_WEKA_HF_REPO,
};

/// Remove `crate::config::model::artifacts::Artifacts`' frontend post-run controls
/// (`auto_plot`, `plot_required`) from its serialized form before decoding it
/// as a runner-owned, `deny_unknown_fields` artifact DTO.
///
/// Those two fields are part of canonical Config-v2 so they stay visible in
/// the redacted `input_config`, but they name a CLI action taken *after* the
/// profile, not a file a runner materializes -- so neither
/// [`ArtifactSpecV2`] nor [`crate::protocol::protocol_dto::ArtifactSpec`]
/// (the distributed controller's twin DTO, decoded in
/// `aiperf_engine::distributed::controller`) declares them. This is the single owner
/// of that removal; both call sites share it rather than maintaining their
/// own copy of the two field names.
#[must_use]
pub fn strip_frontend_post_run_artifact_controls(
    mut value: serde_json::Value,
) -> serde_json::Value {
    if let Some(object) = value.as_object_mut() {
        object.remove("auto_plot");
        object.remove("plot_required");
    }
    value
}

/// Lower typed artifact policy for the execution-owned artifact plan.
pub fn artifacts_for_run(run: &BenchmarkRun) -> Result<ArtifactSpecV2> {
    let artifacts = match run.cfg.artifacts.as_ref() {
        Some(config) => {
            let mut value = serde_json::to_value(config)
                .map_err(|error| anyhow!("run.cfg.artifacts: {error}"))?;
            if let Some(records_path) = config.records_path_for_export() {
                value["records_path"] = serde_json::Value::String(records_path);
            }
            let value = strip_frontend_post_run_artifact_controls(value);
            serde_json::from_value(value).map_err(|error| anyhow!("run.cfg.artifacts: {error}"))?
        }
        None => ArtifactSpecV2::default(),
    };
    artifacts.validate_outer()?;
    // Shadow replay has no selected producer. Gate actual selected surfaces,
    // including outputs-only runs, without making an inactive selector reject.
    let selected_json = run
        .cfg
        .export
        .as_ref()
        .is_some_and(|export| export.genai_perf.enabled && export.genai_perf.json);
    ensure!(
        artifacts.profile_contract != Some(ProfileArtifactContract::AgentX1_0_12)
            || workload_kind(&run.cfg) != WorkloadKind::ShadowReplay
            || (artifacts.outputs_path.is_none() && !selected_json),
        "artifacts.profile_contract `agentx-1.0.12` selected summary JSON and outputs \
         are not supported for shadow_replay; disable both selected surfaces or select `native`"
    );
    Ok(artifacts)
}

#[cfg(test)]
mod profile_contract_tests {
    use super::*;

    /// Local decoding retains the one selector without changing requested
    /// artifacts. Producer admission and final summary preflight remain owned
    /// by their execution paths; cross-process dispatch has its own refusal.
    #[test]
    fn local_contract_spec_retains_selection_without_enabling_artifacts() {
        let absent: ArtifactSpecV2 = serde_json::from_str("{}").expect("absent decodes");
        assert_eq!(absent.profile_contract, None);
        absent.validate_outer().expect("absence is native");
        let explicit_native: ArtifactSpecV2 =
            serde_json::from_str(r#"{"profile_contract":"native"}"#).expect("native decodes");
        explicit_native
            .validate_outer()
            .expect("explicit native is unaffected");
        let selected: ArtifactSpecV2 =
            serde_json::from_str(r#"{"profile_contract":"agentx-1.0.12"}"#)
                .expect("selected decodes");
        selected
            .validate_outer()
            .expect("selected local policy validates");
        assert_eq!(
            selected.profile_contract,
            Some(ProfileArtifactContract::AgentX1_0_12)
        );
        assert_eq!(selected.outputs_path, absent.outputs_path);
        assert_eq!(selected.records_path, absent.records_path);
        assert_eq!(selected.raw_path, absent.raw_path);
        assert!(serde_json::from_str::<ArtifactSpecV2>(r#"{"profile_contract":null}"#).is_err());
    }
}

#[cfg(test)]
mod canonical_json_tests {
    use super::*;

    #[test]
    fn canonical_agentx_config_digest_is_independent_of_object_insertion_order() {
        let first = serde_json::json!({
            "scenario": "inferencex-agentx-mvp",
            "dataset": {"entries": 393, "loader": "weka_trace"}
        });
        let second = serde_json::json!({
            "dataset": {"loader": "weka_trace", "entries": 393},
            "scenario": "inferencex-agentx-mvp"
        });
        let first_bytes =
            serde_json::to_vec(&canonicalize_json(&first)).expect("canonical first config");
        let second_bytes =
            serde_json::to_vec(&canonicalize_json(&second)).expect("canonical second config");
        assert_eq!(first_bytes, second_bytes);
    }
}

fn is_profiling_phase(phase: &Phase) -> bool {
    // Oracle parity: the canonical-name match is exact and
    // case-sensitive, so a case-variant name with no kind stays kindless and
    // contributes no profiling-phase provenance.
    matches!(
        infer_phase_role(&phase.common.name, phase.common.kind),
        Some(PhaseRole::Profiling)
    )
}

fn mlflow_params_for_run(run: &BenchmarkRun, input_config: &Value) -> BTreeMap<String, String> {
    let mut params = BTreeMap::new();

    if let Some(endpoint) = run.cfg.endpoint.as_ref() {
        params.insert("endpoint.type".to_owned(), endpoint.endpoint_type.0.clone());
    }
    if let Some(models) = run.cfg.models.as_ref() {
        params.insert(
            "endpoint.models".to_owned(),
            models
                .items
                .iter()
                .map(|model| model.name.as_str())
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    if let Some(urls) = input_config
        .get("endpoint")
        .and_then(|endpoint| endpoint.get("urls"))
        .and_then(Value::as_array)
    {
        params.insert(
            "endpoint.urls".to_owned(),
            urls.iter()
                .filter_map(Value::as_str)
                .map(crate::model::exchange::redact::redact_url)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    params.insert(
        "output.artifact_directory".to_owned(),
        run.artifact_dir.to_string_lossy().into_owned(),
    );

    if let Some(phase) = run
        .cfg
        .phases
        .as_deref()
        .unwrap_or_default()
        .iter()
        .find(|phase| is_profiling_phase(phase))
    {
        let (mode, concurrency, scalar_rate) = match &phase.kind {
            PhaseKind::Concurrency { concurrency } => ("concurrency", Some(*concurrency), None),
            PhaseKind::Poisson { rate, concurrency } => ("poisson", *concurrency, Some(*rate)),
            PhaseKind::Gamma {
                rate, concurrency, ..
            } => ("gamma", *concurrency, Some(*rate)),
            PhaseKind::NeymanScott {
                rate, concurrency, ..
            } => ("neyman_scott", *concurrency, Some(*rate)),
            PhaseKind::BartlettLewis {
                rate, concurrency, ..
            } => ("bartlett_lewis", *concurrency, Some(*rate)),
            PhaseKind::Cox {
                rate, concurrency, ..
            } => ("cox", *concurrency, Some(*rate)),
            PhaseKind::Constant { rate, concurrency } => ("constant", *concurrency, Some(*rate)),
            PhaseKind::UserCentric {
                rate, concurrency, ..
            } => ("user_centric", *concurrency, Some(*rate)),
            PhaseKind::FixedSchedule { .. } => ("fixed_schedule", None, None),
            // `source_paced` authors neither a rate nor a concurrency; the graph
            // source owns the pace. This projection is only reached for a
            // profiling phase of a scheduled run, which config validation
            // refuses for `source_paced` before this runs.
            PhaseKind::SourcePaced { .. } => ("source_paced", None, None),
        };
        params.insert("timing.mode".to_owned(), mode.to_owned());
        if let Some(concurrency) = concurrency {
            params.insert("loadgen.concurrency".to_owned(), concurrency.to_string());
        }
        if let Some(rate) = scalar_rate.or_else(|| {
            phase
                .common
                .rate_series
                .as_ref()
                .map(crate::config::model::rate_series::RateSeries::initial_qps)
        }) {
            params.insert("loadgen.request_rate".to_owned(), float_str(rate));
        }
        if let Some(requests) = phase.common.requests {
            params.insert("loadgen.request_count".to_owned(), requests.to_string());
        }
        if let Some(duration) = phase.common.duration {
            params.insert("loadgen.benchmark_duration".to_owned(), float_str(duration));
        }
    }

    if let Some(cli_command) = run
        .cli_command
        .as_deref()
        .filter(|cli_command| !cli_command.is_empty())
    {
        params.insert(
            "aiperf.cli_command".to_owned(),
            crate::model::exchange::redact::redact_cli_command(cli_command),
        );
    }

    params
}

fn context_mode_name(mode: Option<ContextMode>) -> Option<String> {
    // A unit enum serializes to its string name.
    mode.and_then(|mode| serde_json::to_value(mode).ok()?.as_str().map(str::to_owned))
}

fn dataset_synthesis_value<'a>(dataset: &'a Dataset, key: &str) -> Option<&'a Value> {
    match dataset {
        Dataset::Synthetic(_) => None,
        Dataset::File(dataset) => dataset.synthesis.as_ref().and_then(|value| value.get(key)),
        Dataset::Public(dataset) => dataset.synthesis.as_ref().and_then(|value| value.get(key)),
        Dataset::AgentTasks(_) => None,
    }
}

fn dataset_option_value<'a>(dataset: &'a Dataset, key: &str) -> Option<&'a Value> {
    match dataset {
        Dataset::Synthetic(_) => None,
        Dataset::File(dataset) => dataset.options.get(key),
        Dataset::Public(dataset) => dataset.options.get(key),
        Dataset::AgentTasks(_) => None,
    }
}

fn dataset_cache_bust_target(dataset: &Dataset) -> Option<String> {
    let direct = match dataset {
        Dataset::Synthetic(dataset) => dataset.prompts.cache_bust.map(|value| value.target),
        Dataset::File(dataset) => dataset.cache_bust.map(|value| value.target),
        Dataset::Public(dataset) => dataset.cache_bust.map(|value| value.target),
        Dataset::AgentTasks(_) => None,
    };
    let target = direct.or_else(|| {
        dataset_synthesis_value(dataset, "cache_bust_target")
            .and_then(Value::as_str)
            .and_then(|value| {
                serde_json::from_value::<CacheBustTarget>(Value::String(value.to_owned())).ok()
            })
    });
    // A unit enum serializes to its string name.
    target.and_then(|target| {
        serde_json::to_value(target)
            .ok()?
            .as_str()
            .map(str::to_owned)
    })
}

fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries: Vec<_> = object.iter().collect();
            entries.sort_unstable_by_key(|(key, _)| *key);
            let mut canonical = Map::new();
            for (key, value) in entries {
                canonical.insert(key.clone(), canonicalize_json(value));
            }
            Value::Object(canonical)
        }
        Value::Array(values) => Value::Array(values.iter().map(canonicalize_json).collect()),
        value => value.clone(),
    }
}

fn redact_agentx_command(command: Option<&str>) -> Option<String> {
    const SECRET_FLAGS: &[&str] = &[
        "--access-token",
        "--api-key",
        "--auth-token",
        "--hf-token",
        "--password",
        "--secret",
        "--token",
    ];

    let command = command?;
    let mut redacted = Vec::new();
    let mut redact_next = false;
    for token in command.split_whitespace() {
        if redact_next {
            redacted.push("<redacted>".to_owned());
            redact_next = false;
            continue;
        }
        if let Some((flag, _value)) = token.split_once('=')
            && SECRET_FLAGS.contains(&flag)
        {
            redacted.push(format!("{flag}=<redacted>"));
            continue;
        }
        if SECRET_FLAGS.contains(&token) {
            redacted.push(token.to_owned());
            redact_next = true;
        } else {
            redacted.push(token.to_owned());
        }
    }
    // AgentX has an additional secret flag (`--hf-token`) beyond the
    // canonical CLI option set. Preserve that pass, then reuse the canonical
    // CLI redactor so signed URL query credentials receive the same handling.
    Some(crate::model::exchange::redact::redact_cli_command(
        redacted.join(" "),
    ))
}

fn dataset_source_identity(
    dataset: Option<&Dataset>,
) -> anyhow::Result<crate::model::report::agentx_provenance::AgentxDatasetProvenance> {
    use crate::model::report::agentx_provenance::AgentxDatasetProvenance;

    let Some(dataset) = dataset else {
        return Ok(AgentxDatasetProvenance {
            source_type: "unknown".to_owned(),
            ..Default::default()
        });
    };

    let mut result = match dataset {
        Dataset::Synthetic(dataset) => AgentxDatasetProvenance {
            source_type: "synthetic".to_owned(),
            entries_requested: dataset.entries,
            sampling_strategy: Some(dataset.sampling.0.clone()),
            context_mode: context_mode_name(dataset.context_mode),
            ..Default::default()
        },
        Dataset::File(dataset) => AgentxDatasetProvenance {
            source_type: "file".to_owned(),
            loader: dataset.format.clone(),
            entries_requested: dataset.entries,
            sampling_strategy: Some(dataset.sampling.0.clone()),
            context_mode: context_mode_name(dataset.context_mode),
            ..Default::default()
        },
        Dataset::Public(dataset) => {
            let source = dataset.source.as_object();
            let hf_dataset = source
                .and_then(|source| source.get("dataset"))
                .and_then(Value::as_str);
            let alias = Some(dataset.name.clone());
            let variant = if dataset.name.ends_with("_256k")
                || hf_dataset.is_some_and(|name| name.ends_with("-256k"))
            {
                Some("256k".to_owned())
            } else if hf_dataset.is_some() {
                Some("full_context".to_owned())
            } else {
                None
            };
            AgentxDatasetProvenance {
                source_type: "public".to_owned(),
                alias,
                loader: Some(dataset.format.clone()),
                hf_dataset: hf_dataset.map(ToOwned::to_owned),
                hf_subset: source
                    .and_then(|source| source.get("subset"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                hf_split: source
                    .and_then(|source| source.get("split"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                hf_revision: source
                    .and_then(|source| source.get("revision"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned),
                variant,
                entries_requested: dataset.entries,
                sampling_strategy: Some(dataset.sampling.0.clone()),
                context_mode: context_mode_name(dataset.context_mode),
                ..Default::default()
            }
        }
        // Agent task corpora are instruction sources, not replay corpora.
        Dataset::AgentTasks(_) => AgentxDatasetProvenance {
            source_type: "agent_tasks".to_owned(),
            ..Default::default()
        },
    };

    result.max_context_length = dataset_synthesis_value(dataset, "max_context_length")
        .and_then(Value::as_i64)
        .or_else(|| dataset_option_value(dataset, "max_context_length").and_then(Value::as_i64));
    result.allow_dataset_wrap = dataset_synthesis_value(dataset, "allow_dataset_wrap")
        .and_then(Value::as_bool)
        .or_else(|| dataset_option_value(dataset, "allow_dataset_wrap").and_then(Value::as_bool));
    result.tool_shaped_messages = Some(
        crate::config::model::dataset::weka_tool_shaped_messages_enabled(Some(dataset))
            .map_err(|error| anyhow!("{error}"))?,
    );
    result.fork_parent_messages = Some(
        crate::config::model::dataset::weka_fork_parent_messages_enabled(Some(dataset))
            .map_err(|error| anyhow!("{error}"))?,
    );
    // Actual entry/distinct-trace counts, effective sampler, and wrap usage
    // are loader/replay facts. The authored synthesis/options maps are not
    // trusted sources for resolved provenance, so these remain absent until a
    // typed loader identity is threaded into this boundary.
    result.filter_identity = Some(format!(
        "entries={:?};actual={:?};distinct={:?};max_context_length={:?};variant={:?};\
         sampler={:?};wrap={:?};hf={:?}@{:?}/{:?}/{:?}",
        result.entries_requested,
        result.entries_actual,
        result.distinct_traces,
        result.max_context_length,
        result.variant,
        result.sampler,
        result.dataset_wrap_used,
        result.hf_dataset,
        result.hf_revision,
        result.hf_subset,
        result.hf_split
    ));
    Ok(result)
}

fn profiling_phase(run: &BenchmarkRun) -> Option<&crate::config::model::phase::Phase> {
    // Oracle parity: same exact, case-sensitive
    // canonical-name inference as `is_profiling_phase` above.
    run.cfg.phases.as_deref()?.iter().find(|phase| {
        matches!(
            infer_phase_role(&phase.common.name, phase.common.kind),
            Some(PhaseRole::Profiling)
        )
    })
}

#[cfg(test)]
mod phase_lookup_tests {
    use super::*;

    fn decode_phase(name: &str, kind: Option<PhaseRole>) -> Phase {
        let mut value = serde_json::json!({
            "name": name,
            "type": "concurrency",
            "concurrency": 3,
            "requests": 1,
            "exclude_from_results": false,
            "seamless": false,
        });
        if let Some(kind) = kind {
            value["kind"] = serde_json::json!(kind);
        }
        serde_json::from_value(value).expect("decode phase")
    }

    fn run_with_phases(phases: Vec<Phase>) -> BenchmarkRun {
        let mut run: BenchmarkRun = serde_json::from_value(serde_json::json!({
            "benchmark_id": "phase-lookup-run",
            "artifact_dir": "/tmp/not-created",
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:8000"],
                    "url_strategy": "round_robin", "streaming": true,
                    "per_chunk_usage": false, "polling_interval_seconds": 0.1,
                    "proxy_from_env": false, "use_legacy_max_tokens": false,
                    "use_server_token_count": false, "timeout_seconds": 21600.0,
                    "connection_reuse": "pooled", "ssl_verify": true,
                    "connection_limit": 2500, "keepalive_timeout": 300.0,
                    "download_video_content": false, "extra": {}, "headers": {},
                    "http2": false, "wait_for_model_timeout": 0.0,
                    "wait_for_model_interval": 5.0,
                    "wait_for_model_mode": "inference"
                },
                "tokenizer": {
                    "name": "model", "revision": "main",
                    "trust_remote_code": false, "apply_chat_template": false
                },
                "transport": {"type": "http"},
                "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
                "datasets": [{
                    "type": "synthetic", "entries": 1,
                    "prompts": {
                        "batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0},
                        "random_corpus_style": "vllm"
                    },
                    "sampling": "sequential", "turn_delay_ratio": 1.0
                }],
                "phases": [],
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
        run.cfg.phases = Some(phases);
        run
    }

    /// Canonical-name inference is exact and case-sensitive; an explicit kind
    /// always wins, and lookup returns the first profiling-role phase.
    #[test]
    fn profiling_phase_lookups_are_exact_and_case_sensitive() {
        assert!(is_profiling_phase(&decode_phase("profiling", None)));
        assert!(!is_profiling_phase(&decode_phase("Profiling", None)));
        assert!(!is_profiling_phase(&decode_phase("PROFILING", None)));
        assert!(!is_profiling_phase(&decode_phase("prewarm", None)));
        assert!(is_profiling_phase(&decode_phase(
            "Profiling",
            Some(PhaseRole::Profiling)
        )));
        assert!(!is_profiling_phase(&decode_phase(
            "profiling",
            Some(PhaseRole::Warmup)
        )));

        let mut run = run_with_phases(vec![decode_phase("Profiling", None)]);
        assert!(profiling_phase(&run).is_none());
        run.cfg.phases = Some(vec![
            decode_phase("Profiling", None),
            decode_phase("main", Some(PhaseRole::Profiling)),
        ]);
        assert_eq!(
            profiling_phase(&run).map(|phase| phase.common.name.as_str()),
            Some("main")
        );
        run.cfg.phases = Some(vec![
            decode_phase("Profiling", None),
            decode_phase("profiling", None),
        ]);
        assert_eq!(
            profiling_phase(&run).map(|phase| phase.common.name.as_str()),
            Some("profiling")
        );
    }

    #[test]
    fn console_ignore_eos_follows_the_endpoint_extra_flag() {
        let mut run = run_with_phases(vec![]);
        assert!(!export_for_run(&run).unwrap().console_txt.ignore_eos);

        let set = |run: &mut BenchmarkRun, value: Value| {
            run.cfg
                .endpoint
                .as_mut()
                .unwrap()
                .extra
                .insert("ignore_eos".into(), value);
        };
        set(&mut run, Value::Bool(false));
        assert!(!export_for_run(&run).unwrap().console_txt.ignore_eos);
        set(&mut run, Value::String("false".into()));
        assert!(!export_for_run(&run).unwrap().console_txt.ignore_eos);
        set(&mut run, Value::String(" true ".into()));
        assert!(export_for_run(&run).unwrap().console_txt.ignore_eos);
        set(&mut run, Value::Bool(true));
        assert!(export_for_run(&run).unwrap().console_txt.ignore_eos);
    }
}

fn agentx_active_lanes(run: &BenchmarkRun) -> Option<u32> {
    let phase = profiling_phase(run)?;
    match phase.kind {
        PhaseKind::Concurrency { concurrency } => Some(concurrency),
        _ => None,
    }
}

fn agentx_models(run: &BenchmarkRun) -> Vec<String> {
    run.cfg
        .models
        .as_ref()
        .map(|models| models.items.iter().map(|item| item.name.clone()).collect())
        .unwrap_or_default()
}

/// `AIPERF_ALLOCATION_TIMEOUT_SECONDS` — the external allocation timeout the
/// runner environment supplied, recorded into AgentX timeout provenance.
///
/// @env type: f64 seconds
/// @env default: null
/// @env description: External allocation timeout in seconds, as supplied by the runner environment (for example the scheduler that allocated the job). AIPerf does not enforce this value: it is recorded verbatim into the AgentX timeout provenance at `run_info.agentx.timeouts.allocation_timeout_seconds`, so later analysis can keep the allocation layer distinct from the request, dataset, and profile timeouts. Accepted only when it parses as a finite `f64` that is `>= 0.0`; unset, unparseable, non-finite, negative, and non-Unicode values all leave the provenance field absent.
const ALLOCATION_TIMEOUT_SECONDS_ENV: &str = "AIPERF_ALLOCATION_TIMEOUT_SECONDS";

/// The runner-supplied external allocation timeout recorded in AgentX timeout
/// provenance, or `None` when it is unset or not a finite non-negative number.
fn allocation_timeout_seconds_from_env() -> Option<f64> {
    crate::env::read_raw(ALLOCATION_TIMEOUT_SECONDS_ENV)
        .ok()
        .flatten()
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value >= 0.0)
}

#[cfg(test)]
mod allocation_timeout_tests {
    use super::*;

    /// The runner-supplied value is provenance, not an enforced timeout: only
    /// finite non-negative numbers are recorded.
    #[test]
    fn allocation_timeout_provenance_accepts_only_a_finite_non_negative_value() {
        use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};

        let _lock = env_lock();
        {
            let _unset = EnvVarRestore::unset(ALLOCATION_TIMEOUT_SECONDS_ENV);
            assert_eq!(allocation_timeout_seconds_from_env(), None);
        }
        for (raw, expected) in [
            ("3600", Some(3600.0)),
            ("0", Some(0.0)),
            ("12.5", Some(12.5)),
            ("not-a-number", None),
            ("-1", None),
            ("inf", None),
            ("NaN", None),
        ] {
            let _set = EnvVarRestore::set(ALLOCATION_TIMEOUT_SECONDS_ENV, raw);
            assert_eq!(
                allocation_timeout_seconds_from_env(),
                expected,
                "raw value {raw:?}"
            );
        }
    }
}

fn agentx_provenance_for_run(
    run: &BenchmarkRun,
    input_config: &Value,
) -> anyhow::Result<Option<crate::model::report::agentx_provenance::AgentxProvenance>> {
    use {
        crate::model::report::agentx_provenance::AgentxExecutionVariant,
        crate::model::report::agentx_provenance::AgentxProvenance,
        crate::model::report::agentx_provenance::AgentxReplayProvenance,
        crate::model::report::agentx_provenance::AgentxTimeoutProvenance,
        crate::model::report::agentx_provenance::AgentxTimingProvenance,
    };

    let Some(scenario) = run.cfg.scenario.as_deref() else {
        return Ok(None);
    };
    if !crate::model::report::agentx_provenance::is_agentx_scenario(scenario) {
        return Ok(None);
    }
    let dataset = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first());
    let dataset_provenance =
        dataset_source_identity(dataset).map_err(|error| anyhow!("{error}"))?;
    let assistant_response_mode = if std::env::var("AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES")
        .ok()
        .is_some_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE"))
    {
        "live"
    } else {
        "recorded"
    };

    let phase = profiling_phase(run);
    let execution_mode = phase
        .and_then(|phase| phase.common.timing_mode.clone())
        .unwrap_or_else(|| "agentic_replay".to_owned());
    let profile_duration_seconds = phase.and_then(|phase| phase.common.duration);
    let agentic_cache_warmup_duration_seconds =
        phase.and_then(|phase| phase.common.agentic_cache_warmup_duration);
    let warmup_requests_per_lane = phase.and_then(|phase| phase.common.warmup_requests_per_lane);
    let agentic_warmup_grace_period_seconds =
        phase.and_then(|phase| phase.common.agentic_warmup_grace_period);
    let min_ratio = run
        .cfg
        .trajectory_start_min_ratio
        .or_else(|| {
            dataset.and_then(|dataset| {
                dataset_synthesis_value(dataset, "trajectory_start_min_ratio")
                    .and_then(Value::as_f64)
            })
        })
        .or(Some(0.0));
    let max_ratio = run
        .cfg
        .trajectory_start_max_ratio
        .or_else(|| {
            dataset.and_then(|dataset| {
                dataset_synthesis_value(dataset, "trajectory_start_max_ratio")
                    .and_then(Value::as_f64)
            })
        })
        .or(Some(1.0));
    let mut invalid_reasons = Vec::new();
    if run.cfg.unsafe_override {
        invalid_reasons.push("unsafe_override".to_owned());
    }
    if assistant_response_mode == "live" {
        invalid_reasons.push("live_assistant_responses".to_owned());
    }
    let loader_is_weka = dataset_provenance
        .loader
        .as_deref()
        .is_some_and(|loader| matches!(loader, "weka_hf" | "weka_trace"));
    let alias_is_weka = dataset_provenance
        .alias
        .as_deref()
        .is_some_and(|alias| alias.to_ascii_lowercase().contains("weka"));
    if loader_is_weka || alias_is_weka {
        if dataset_provenance.source_type != "public" {
            invalid_reasons.push("weka_dataset_not_public".to_owned());
        }
        if dataset_provenance.hf_dataset.as_deref() != Some(AGENTX_WEKA_HF_REPO) {
            invalid_reasons.push("unpinned_hf_dataset".to_owned());
        }
        if dataset_provenance.hf_revision.as_deref() != Some(AGENTX_PINNED_HF_REVISION) {
            invalid_reasons.push("unpinned_hf_revision".to_owned());
        }
        if dataset_provenance.hf_subset.as_deref() != Some(AGENTX_PINNED_HF_SUBSET) {
            invalid_reasons.push("unpinned_hf_subset".to_owned());
        }
        if dataset_provenance.hf_split.as_deref() != Some(AGENTX_PINNED_HF_SPLIT) {
            invalid_reasons.push("unpinned_hf_split".to_owned());
        }
    } else {
        invalid_reasons.push("non_weka_dataset".to_owned());
    }
    if dataset_provenance.source_type == "file" {
        invalid_reasons.push("unpinned_local_dataset".to_owned());
    }
    if dataset_provenance.source_type == "unknown" {
        invalid_reasons.push("missing_dataset_identity".to_owned());
    }
    if dataset_provenance.entries_actual.is_none() {
        invalid_reasons.push("actual_entry_count_unavailable".to_owned());
    }
    if dataset_provenance.distinct_traces.is_none() {
        invalid_reasons.push("distinct_trace_count_unavailable".to_owned());
    }
    if dataset_provenance.sampler.is_none() {
        invalid_reasons.push("sampler_identity_unavailable".to_owned());
    }
    if dataset_provenance.dataset_wrap_used.is_none() {
        invalid_reasons.push("dataset_wrap_usage_unavailable".to_owned());
    }

    // The native envelope intentionally does not claim canonicality. Scenario
    // lock application and post-run coverage are owned by the InferenceX
    // scheduler/collector and are not available at export construction time.
    invalid_reasons.push("scenario_lock_outcome_unavailable".to_owned());
    invalid_reasons.push("coverage_outcome_unavailable".to_owned());

    let execution_variant = AgentxExecutionVariant::from_env(
        std::env::var("AIPERF_AGENTX_EXECUTION_VARIANT")
            .ok()
            .as_deref(),
    );
    if !execution_variant.is_trusted() {
        invalid_reasons.push("execution_variant_unavailable".to_owned());
    } else if !matches!(execution_variant, AgentxExecutionVariant::Canonical) {
        invalid_reasons.push("non_canonical_variant".to_owned());
    }

    let config_bytes = canonicalize_json(input_config).to_string();
    let config_digest = format!("sha256:{:x}", Sha256::digest(config_bytes));
    let profile_timeout_seconds = profile_duration_seconds;
    let request_timeout_seconds = run
        .cfg
        .endpoint
        .as_ref()
        .map(|endpoint| endpoint.timeout_seconds);
    let dataset_timeout_seconds = dataset
        .and_then(|dataset| dataset_option_value(dataset, "dataset_timeout_seconds"))
        .and_then(Value::as_f64);
    let allocation_timeout_seconds = allocation_timeout_seconds_from_env();
    let hardware = run
        .cfg
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.hardware.clone());
    let endpoint_placement = run
        .cfg
        .metadata
        .as_ref()
        .map(|metadata| metadata.endpoint_placement.clone());
    let image = std::env::var("AIPERF_IMAGE_DIGEST").ok();

    let runtime = run.cfg.runtime.as_ref();
    let workers = runtime.and_then(|runtime| runtime.workers);
    let worker_groups = runtime.map(|runtime| runtime.worker_groups);
    let dispatch = runtime.and_then(|runtime| runtime.dispatch);
    let topology = Some(format!(
        "endpoint={:?};streaming={};dispatch={dispatch:?};worker_groups={:?};workers={:?}",
        run.cfg
            .endpoint
            .as_ref()
            .map(|endpoint| &endpoint.endpoint_type),
        run.cfg
            .endpoint
            .as_ref()
            .is_some_and(|endpoint| endpoint.streaming),
        worker_groups,
        workers
    ));
    let models = agentx_models(run);
    if models.is_empty() {
        invalid_reasons.push("model_identity_unavailable".to_owned());
    }
    let active_lanes = agentx_active_lanes(run);
    if active_lanes.is_none() {
        invalid_reasons.push("active_lane_count_unavailable".to_owned());
    }
    Ok(Some(
        AgentxProvenance::new(
            scenario,
            None,
            invalid_reasons,
            dataset_provenance,
            AgentxReplayProvenance {
                assistant_response_mode: assistant_response_mode.to_owned(),
                execution_variant: execution_variant.as_str().to_owned(),
                cache_bust_target: dataset.and_then(dataset_cache_bust_target),
            },
            AgentxTimingProvenance {
                execution_mode,
                random_seed: run.random_seed,
                trajectory_start_min_ratio: min_ratio,
                trajectory_start_max_ratio: max_ratio,
                system_idle_gap_cap_seconds: run.cfg.system_idle_gap_cap_seconds,
                profile_duration_seconds,
                agentic_cache_warmup_duration_seconds,
                warmup_requests_per_lane,
                agentic_warmup_grace_period_seconds,
            },
            AgentxTimeoutProvenance {
                request_timeout_seconds,
                dataset_timeout_seconds,
                profile_timeout_seconds,
                allocation_timeout_seconds,
            },
            redact_agentx_command(run.cli_command.as_deref()),
            config_digest,
            hardware,
            endpoint_placement,
            image,
        )
        .with_identity(models, topology, active_lanes, worker_groups, workers),
    ))
}

pub fn profile_summary_context_for_run(
    run: &BenchmarkRun,
    artifacts: &ArtifactSpecV2,
) -> Result<Option<crate::model::report::export_config::ProfileSummaryProjectionContext>> {
    use crate::model::report::export_config::ProfileSummaryPhaseRole;
    use crate::model::report::export_config::ProfileSummaryPhaseTarget;
    use crate::model::report::export_config::ProfileSummaryPolicy;
    use crate::model::report::export_config::ProfileSummaryProjectionContext;
    use {crate::config::model::phase::PhaseRole, crate::config::model::phase::infer_phase_role};
    if artifacts.profile_contract.unwrap_or_default() != ProfileArtifactContract::AgentX1_0_12 {
        return Ok(None);
    }
    let mut public_datasets = BTreeMap::new();
    let datasets = run.cfg.datasets.as_deref().unwrap_or_default();
    for (index, dataset) in datasets.iter().enumerate() {
        if let Dataset::Public(public) = dataset {
            let (id, _) = crate::config::model::public_catalog::lookup_entry(&public.name)
                .ok_or_else(|| {
                    anyhow!(
                        "selected summary public dataset {index} has no resolved catalog identity"
                    )
                })?;
            public_datasets.insert(index, id.to_owned());
        }
    }
    let phases = run.cfg.phases.as_deref().unwrap_or_default();
    let mut phase_targets = Vec::with_capacity(phases.len());
    let mut first_profiling = None;
    for (index, phase) in phases.iter().enumerate() {
        let role =
            match infer_phase_role(&phase.common.name, phase.common.kind).ok_or_else(|| {
                anyhow!("selected summary authored phase {index} has no pinned semantic role")
            })? {
                PhaseRole::Warmup => ProfileSummaryPhaseRole::Warmup,
                PhaseRole::Profiling => {
                    first_profiling.get_or_insert(index);
                    ProfileSummaryPhaseRole::Profiling
                }
            };
        phase_targets.push(ProfileSummaryPhaseTarget {
            index,
            role,
            resolved_sessions: phase
                .common
                .sessions
                .and_then(crate::config::model::phase::PhaseSessions::count),
            policies: BTreeSet::new(),
        });
    }
    let format = match datasets {
        [Dataset::Public(dataset)] => Some(dataset.format.as_str()),
        [Dataset::File(dataset)] => dataset.format.as_deref(),
        _ => None,
    };
    // The trajectory replay engine lowers every retained WEKA profiling phase
    // to AgenticReplay independently of authored timing_mode, including None,
    // and replays an agentic dag_jsonl run there too. Scheduled Mooncake
    // selects that consumer explicitly through timing_mode. Their shared
    // window/cap belong at the pinned consumer's FIRST authored profiling
    // phase, never synthesized warmup/execution indices. A dag_jsonl run on the
    // graph engine (including the AgentPerf v2 graph loop) is not this consumer.
    let is_trajectory_replay = matches!(format, Some("weka_trace" | "dag_jsonl"))
        && crate::config::model::workload_kind::resolve_replay_engine(&run.cfg)
            .map_err(anyhow::Error::msg)?
            .is_trajectory();
    let is_agentx_scenario = matches!(
        run.cfg.scenario.as_deref(),
        Some("agentx" | "inferencex-agentx-mvp")
    );
    let has_agentic_timing = phases.iter().any(|phase| {
        phase
            .common
            .timing_mode
            .as_deref()
            .is_some_and(|mode| mode.eq_ignore_ascii_case("agentic_replay"))
    });
    // AgentX scenario validation owns route admission before export, including
    // omitted-format Mooncake resolved on a clone during static admission.
    // Explicit Mooncake needs no scenario; untyped AgentX keeps this scope only
    // outside the graph engine, whose root policies retain their existing route.
    let is_untyped_agentx = is_agentx_scenario
        && format.is_none()
        && crate::config::model::replay_engine::ReplayEngine::parse(
            run.cfg.replay_engine.as_deref(),
        )
        .map_err(anyhow::Error::msg)?
            != Some(crate::config::model::replay_engine::ReplayEngine::Graph);
    let is_agentic_replay = is_trajectory_replay
        || (has_agentic_timing && (format == Some("mooncake_trace") || is_untyped_agentx));
    if let Some(index) = first_profiling
        && is_agentic_replay
    {
        phase_targets[index].policies = [
            ProfileSummaryPolicy::SystemIdleGapCapSeconds,
            ProfileSummaryPolicy::TrajectoryStartMinRatio,
            ProfileSummaryPolicy::TrajectoryStartMaxRatio,
        ]
        .into_iter()
        .collect();
    }
    // An unproven scope stays unassigned: the owning final-public preflight
    // rejects any disclosed root policy without a source-owned target. No
    // defaults, projected values, or transformed config are cached here.
    Ok(Some(ProfileSummaryProjectionContext {
        public_datasets,
        phase_targets,
        records_jsonl_enabled: artifacts.records_path.is_some(),
        raw_enabled: artifacts.raw_path.is_some(),
    }))
}

/// Python `is_truthy_flag`: real `true`, or a string whose trimmed text is
/// `true` in any case. `false`, other strings, and other JSON types are unset.
fn extra_flag_is_true(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => text.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

/// Lower typed export policy and derive its record-aligned summary stem.
pub fn export_for_run(
    run: &BenchmarkRun,
) -> Result<crate::model::report::export_config::ExportConfig> {
    export_for_run_with_authored_seed(run, run.random_seed)
}

/// [`export_for_run`] for a run whose `random_seed` has already been resolved
/// to the effective seed: `authored_seed` is the seed the user authored, which
/// is the only one the reference config dump echoes per dataset.
pub fn export_for_run_with_authored_seed(
    run: &BenchmarkRun,
    authored_seed: Option<u64>,
) -> Result<crate::model::report::export_config::ExportConfig> {
    use crate::fsio::raw_json::RawJsonSelection;
    use crate::fsio::raw_json::project_selected;
    use crate::model::report::export_config::PROJECTED_CONFIG_LIMITS;
    use crate::model::report::export_config::ProjectedConfigView;
    use crate::model::report::export_config::RecordsBacking;
    use crate::model::report::export_config::RecordsCoverage;

    // Capture typed source bytes BEFORE any cfg serialization. Only the owning
    // selection traversal may associate them with compacted output positions.
    let mut raw_records = std::collections::BTreeMap::new();
    let mut raw_bytes = 0usize;
    for (index, dataset) in run.cfg.datasets.iter().flatten().enumerate() {
        if let Dataset::File(file) = dataset
            && let Some(raw) = &file.records
        {
            raw_bytes = raw_bytes
                .checked_add(raw.get().len())
                .filter(|bytes| *bytes <= PROJECTED_CONFIG_LIMITS.max_bytes)
                .ok_or_else(|| anyhow!("export records byte limit exceeded"))?;
            raw_records.insert(index, raw.clone());
        }
    }
    let mut export = match run.cfg.export.as_ref() {
        Some(config) => serde_json::from_value(
            serde_json::to_value(config).map_err(|error| anyhow!("run.cfg.export: {error}"))?,
        )
        .map_err(|error| anyhow!("run.cfg.export: {error}"))?,
        None => crate::model::report::export_config::ExportConfig::default(),
    };
    // Config-v2's canonical planner projects the resolved telemetry formats into
    // this separate post-report sink policy. Direct protocol-v2 producers can
    // supply the same resolved telemetry section without duplicating that
    // projection in `cfg.export`; lower it here as well so local and distributed
    // execution both run the selected server-summary and Parquet exporters.
    // Parquet is an unconditional dependency, so there is no build to refuse.
    if let Some(server_metrics) = run
        .cfg
        .server_metrics
        .as_ref()
        .filter(|policy| policy.enabled)
    {
        let has_format = |format: &str| server_metrics.formats.iter().any(|value| value == format);
        export.server_metrics.json = has_format("json");
        export.server_metrics.csv = has_format("csv");
        export.parquet.enabled = has_format("parquet");
        export.parquet.preserve_wire =
            crate::model::distributed::ModuloWorkerGroupPartition::from_env().is_some();
    }
    // Accuracy is authored once for CLI and Config-v2; the oracle enables its
    // dedicated CSV exporter whenever that mode is selected.
    export.accuracy_csv.enabled = run.cfg.accuracy.is_some();
    export.accuracy_jsonl.enabled = run.cfg.accuracy.is_some();
    export.console_txt.end_conversation_on_truncation = run
        .cfg
        .datasets
        .as_ref()
        .and_then(|datasets| datasets.first())
        .is_some_and(crate::config::model::dataset::end_conversation_on_truncation_enabled);
    export.console_txt.ignore_eos = run
        .cfg
        .endpoint
        .as_ref()
        .is_some_and(|endpoint| extra_flag_is_true(endpoint.extra.get("ignore_eos")));
    // The per-task accuracy table is part of the console document (the
    // oracle's accuracy console exporter is the last entry in its console
    // registry); the parent renders it with the end-of-run summary.
    // The oracle's `timeslice_csv` / `timeslice_json` exporters run whenever the
    // run produced timeslices, i.e. whenever a slice duration is configured.
    // The JSON one subclasses the summary-JSON exporter and inherits its
    // `artifacts.summary` gate, which natively is the aiperf-v1 JSON toggle.
    let is_sliced = run
        .cfg
        .metrics
        .as_ref()
        .is_some_and(|metrics| metrics.slice_duration_seconds.is_some());
    export.timeslice.csv = is_sliced;
    export.timeslice.json = is_sliced && export.genai_perf.enabled && export.genai_perf.json;
    let artifacts = artifacts_for_run(run)?;
    // Oracle `ArtifactsConfig._base()` semantics: an authored stem renames the
    // whole export family whenever it is set — even when it equals the
    // built-in default `profile_export` (explicit `profile_export` yields
    // `profile_export.json`, not the built-in `profile_export_aiperf.json`).
    if let Some(stem) = artifacts.export_stem.as_deref() {
        let stem = stem.to_owned();
        export.genai_perf.stem = Some(stem.clone());
        export.timeslice.stem = Some(stem.clone());
        export.server_metrics.stem = Some(stem.clone());
        export.parquet.stem = Some(stem.clone());
        export.accuracy_jsonl.stem = Some(stem.clone());
        export.console_txt.stem = Some(stem);
    } else if let Some(stem) = run
        .cfg
        .artifacts
        .as_ref()
        .and_then(|artifacts| artifacts.records_export_stem())
    {
        // Share the exact records-filename policy with public rerun ownership,
        // including built-in default names and non-`.jsonl` suffixes.
        let stem =
            (stem != crate::config::model::artifacts::DEFAULT_EXPORT_STEM).then(|| stem.to_owned());
        export.genai_perf.stem = stem.clone();
        export.timeslice.stem = stem;
    }
    // The wire carries user-selectable exporter policy only. Runtime owns the
    // report-envelope identity and produces a fresh redacted config copy so a
    // producer cannot inject a mismatched run ID or unredacted credentials.
    let canonical_config = serde_json::to_value(&run.cfg)
        .map_err(|error| anyhow!("serializing canonical cfg for export: {error}"))?;
    let projection = crate::model::report::input_config::project_authored(
        canonical_config.clone(),
        run.cfg.input_config_fields.as_ref(),
    );
    let mut backings = Vec::new();
    for selected in projection.records {
        let raw = raw_records
            .get(&selected.source_index)
            .ok_or_else(|| anyhow!("selected export records have no typed source"))?;
        let coverage = if matches!(&selected.selection, RawJsonSelection::Keep) {
            RecordsCoverage::WholeMember
        } else {
            RecordsCoverage::ProjectedSubtree
        };
        let raw = project_selected(raw.get(), &selected.selection, PROJECTED_CONFIG_LIMITS)
            .map_err(|error| anyhow!("projecting raw export records: {error}"))?;
        backings.push(RecordsBacking::new(
            selected.source_index,
            selected.projected_index,
            coverage,
            raw,
        ));
    }
    let mut input_config = projection.view;
    // The exported input_config contract shows the merged
    // distribution/synthesis blocks once any field within them is authored;
    // the sparse authored projection alone would prune the materialized
    // defaults. The kube CR payload keeps the authored-only view
    // (kube::encode::redacted_projection), so in-cluster re-materialization
    // never sees unauthored defaults.
    crate::model::report::input_config::reattach_materialized_dataset_blocks(
        &canonical_config,
        &mut input_config,
    );
    crate::config::redact::redact_input_config(&mut input_config);
    if !input_config.is_object() {
        anyhow::bail!("exported input_config must be a JSON object");
    }
    // Default sink sections are stamped at the oracle's top-level placement
    // by add_reference_keys below. Do not recreate an unauthored native export
    // envelope or add absent policies to an explicitly authored one.
    // The effective RNG root stays in run_info. Only an authored seed belongs
    // in the exported input configuration, including the native root extension.
    if let Some(seed) = authored_seed {
        input_config["random_seed"] = serde_json::json!(seed);
    }
    // Keys the reference dump always carries come from the resolved config;
    // keys the reference config declares follow its order; native-only keys trail.
    crate::model::report::input_config::add_reference_keys(
        &mut input_config,
        &run.artifact_dir.to_string_lossy(),
        authored_seed,
    );
    crate::model::report::input_config::order_like_reference(&mut input_config);
    let redacted_cli_command = redact_agentx_command(run.cli_command.as_deref());
    let mut run_info = serde_json::json!({
        "benchmark_id": run.benchmark_id,
        "artifact_dir": run.artifact_dir,
        "cli_command": redacted_cli_command,
        "label": run.label,
        "random_seed": run.random_seed,
        "sweep_id": run.sweep_id,
        "trial": run.trial,
        "variation": run.variation,
        "variables": run.variables,
    });
    if let Some(provenance) = agentx_provenance_for_run(run, &input_config)? {
        run_info = merge_agentx_run_info(run_info, provenance)?;
    }
    let profile_summary_context = if export.genai_perf.enabled && export.genai_perf.json {
        profile_summary_context_for_run(run, &artifacts)?
    } else {
        None
    };
    let input_config = ProjectedConfigView::new(input_config, backings, PROJECTED_CONFIG_LIMITS)
        .map_err(|error| anyhow!("constructing projected export config: {error}"))?;
    export.genai_perf.envelope = crate::model::report::export_config::GenaiPerfEnvelope {
        profile_contract: artifacts.profile_contract.unwrap_or_default(),
        profile_summary_context,
        benchmark_id: Some(serde_json::Value::String(run.benchmark_id.clone())),
        input_config: Some(input_config.clone()),
        run_info: Some(run_info),
        metadata: public_dataset_metadata_for_run(run),
        submission: run.cfg.scenario.as_ref().map(|scenario| {
            crate::model::report::aggregate_output::ScenarioSubmission {
                scenario: scenario.clone(),
                submission_valid: true,
                submission_invalid_reasons: Vec::new(),
            }
        }),
        ..Default::default()
    };
    export.timeslice.input_config = input_config.clone();
    // Exporter versions come from the native report's actual build identity.
    export.server_metrics.aiperf_version = None;
    export.server_metrics.benchmark_id = Some(run.benchmark_id.clone());
    export.server_metrics.input_config = input_config.clone();
    // Provenance names the models the run actually measured. It must come from
    // the run, not from `console_txt.model_names`: that one is a display filter
    // for model-labeled server metrics and is independently configurable, so it
    // can name a different model than the one under test.
    export.server_metrics.model_names = run
        .cfg
        .models
        .as_ref()
        .map(|models| {
            models
                .items
                .iter()
                .map(|model| model.name.clone())
                .collect()
        })
        .unwrap_or_default();
    // The server-metrics Parquet header records the head profiling phase's
    // concurrency and rate. The exporter cannot derive them — it is handed the
    // decoded export policy, not the run config — so the producer supplies them
    // here, pre-rendered with the reference exporter's own spellings.
    let head_phase = head_metrics_phase(&run.cfg);
    export.server_metrics.concurrency = head_phase.map(head_phase_concurrency);
    export.server_metrics.request_rate = head_phase.and_then(head_phase_rate);
    export.mlflow.aiperf_version = None;
    export.mlflow.benchmark_id = Some(run.benchmark_id.clone());
    export
        .mlflow
        .params
        .extend(mlflow_params_for_run(run, input_config.view()));
    export.wandb.aiperf_version = None;
    export.wandb.benchmark_id = Some(run.benchmark_id.clone());
    export.wandb.config_json = Some(
        input_config
            .to_json_text(false)
            .map_err(|error| anyhow!("serializing redacted config for W&B: {error}"))?,
    );
    export.wandb.cli_command = redacted_cli_command;
    Ok(export)
}

/// The phase whose concurrency and rate the server-metrics Parquet header
/// records.
///
/// The reference exporter takes `get_profiling_phases()[0]` and falls back to
/// `cfg.phases[0]` when the run declares no profiling phase
/// (`a56e9873:src/aiperf/server_metrics/parquet_exporter.py:341-343`). Both the
/// choice and the fallback are reproduced here so the header describes the same
/// phase the reference does.
fn head_metrics_phase(cfg: &crate::config::model::BenchmarkConfig) -> Option<&Phase> {
    let phases = cfg.phases.as_deref().unwrap_or_default();
    phases
        .iter()
        .find(|phase| is_profiling_phase(phase))
        .or_else(|| phases.first())
}

/// The head phase's concurrency, spelled the way `str(getattr(phase,
/// "concurrency", None))` spells it: a phase with no cap is the literal
/// `"None"`, which is a fact about the run and not an absent value.
fn head_phase_concurrency(phase: &Phase) -> String {
    let concurrency = match &phase.kind {
        PhaseKind::Concurrency { concurrency } => Some(*concurrency),
        PhaseKind::Poisson { concurrency, .. }
        | PhaseKind::NeymanScott { concurrency, .. }
        | PhaseKind::BartlettLewis { concurrency, .. }
        | PhaseKind::Cox { concurrency, .. }
        | PhaseKind::Gamma { concurrency, .. }
        | PhaseKind::Constant { concurrency, .. }
        | PhaseKind::UserCentric { concurrency, .. }
        | PhaseKind::FixedSchedule { concurrency, .. }
        | PhaseKind::SourcePaced { concurrency } => *concurrency,
    };
    concurrency.map_or_else(|| "None".to_owned(), |value| value.to_string())
}

/// The head phase's configured request rate, or `None` for a phase that is not
/// rate-paced.
///
/// The reference's `get_phase_rate` returns a rate only for a
/// `RatePhaseConfig` (`poisson`/`gamma`/`constant`/`user_centric`), preferring
/// the scalar `rate` and falling back to `rate_series.initial_qps`; a
/// concurrency- or fixed-schedule-paced phase has no rate and the key is then
/// absent rather than zero (`a56e9873:src/aiperf/config/phases.py:753-765`).
/// This mirrors the same precedence `mlflow_params_for_run` already uses for
/// the same fact.
fn head_phase_rate(phase: &Phase) -> Option<String> {
    let scalar_rate = match &phase.kind {
        PhaseKind::Poisson { rate, .. }
        | PhaseKind::NeymanScott { rate, .. }
        | PhaseKind::BartlettLewis { rate, .. }
        | PhaseKind::Cox { rate, .. }
        | PhaseKind::Gamma { rate, .. }
        | PhaseKind::Constant { rate, .. }
        | PhaseKind::UserCentric { rate, .. } => Some(*rate),
        PhaseKind::Concurrency { .. }
        | PhaseKind::FixedSchedule { .. }
        | PhaseKind::SourcePaced { .. } => None,
    };
    scalar_rate
        .or_else(|| {
            phase
                .common
                .rate_series
                .as_ref()
                .map(crate::config::model::rate_series::RateSeries::initial_qps)
        })
        .map(float_str)
}

fn public_dataset_metadata_for_run(run: &BenchmarkRun) -> serde_json::Map<String, Value> {
    let mut metadata = serde_json::Map::new();
    let Some(Dataset::Public(dataset)) = run
        .cfg
        .datasets
        .as_deref()
        .and_then(|datasets| datasets.first())
    else {
        return metadata;
    };
    let mut provenance = serde_json::Map::new();
    provenance.insert("source_type".into(), Value::from("public_dataset"));
    provenance.insert("loader".into(), Value::from(dataset.name.clone()));
    for (source, target) in [
        ("dataset", "hf_dataset_name"),
        ("split", "hf_split"),
        ("subset", "hf_subset"),
        // A single-file source (`hugging_face_file`) names its exact file
        // instead of a subset/split.
        ("path", "hf_file"),
    ] {
        if let Some(value) = dataset.source.get(source).and_then(Value::as_str) {
            provenance.insert(target.into(), Value::from(value));
        }
    }
    if dataset
        .entries_explicit
        .unwrap_or(dataset.entries.is_some())
        && let Some(entries) = dataset.entries
    {
        provenance.insert("num_dataset_entries".into(), Value::from(entries));
    }
    metadata.insert("dataset".into(), Value::Object(provenance));
    metadata
}

fn merge_agentx_run_info(
    mut run_info: Value,
    provenance: crate::model::report::agentx_provenance::AgentxProvenance,
) -> Result<Value> {
    let typed = provenance.to_run_info();
    if let Some(agentx) = typed.get("agentx") {
        run_info["agentx"] = agentx.clone();
    }
    Ok(run_info)
}

/// Artifact outputs committed only after complete preparation succeeds.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactSpecV2 {
    /// Per-request metric records path relative to the artifact target.
    #[serde(default)]
    pub records_path: Option<PathBuf>,
    /// Wide per-request metric Parquet sidecar path relative to the artifact
    /// target, or absent when the columnar export is disabled.
    #[serde(default)]
    pub records_parquet_path: Option<PathBuf>,
    /// Per-request metric CSV sidecar path relative to the artifact target, or
    /// absent when the CSV export is disabled.
    #[serde(default)]
    pub records_csv_path: Option<PathBuf>,
    /// Raw request/response records path relative to the artifact target.
    #[serde(default)]
    pub raw_path: Option<PathBuf>,
    /// Aggregated response-text output path relative to the artifact target.
    #[serde(default)]
    pub outputs_path: Option<PathBuf>,
    /// Per-session formatted request payloads (`inputs.json`) path relative to
    /// the artifact target.
    #[serde(default)]
    pub inputs_path: Option<PathBuf>,
    /// Include transport trace details in records.
    #[serde(default)]
    pub trace: bool,
    /// Normalized export stem driving the summary, timeslice, GPU-telemetry,
    /// and server-metrics export filenames; absent → built-in per-file names.
    #[serde(default)]
    pub export_stem: Option<String>,
    /// Authored user files materialized by the runner after validation.
    #[serde(default)]
    pub user_files: Vec<UserFileSpecV2>,
    /// Base path for the `--dry-run` dataset-analysis artifact family, relative to
    /// the artifact target. Present only when the dry-run analysis is requested.
    #[serde(default)]
    pub dataset_analysis_path: Option<PathBuf>,
    /// KV-cache block size (tokens) for the dry-run cache-reuse analysis. Absent →
    /// the analysis default (16).
    #[serde(default)]
    pub dataset_analysis_block_size: Option<u32>,
    /// Explicit realized-LRU cache capacity (blocks) sweep point for the dry-run
    /// analysis. Absent → the capacity sweep only.
    #[serde(default)]
    pub dataset_analysis_cache_blocks: Option<u64>,
    /// Request per-conversation breakdowns in the dry-run analysis.
    #[serde(default)]
    pub dataset_analysis_per_conversation: bool,
    /// Recorded-agent tool timing output path.
    #[serde(default)]
    pub graph_tool_time_path: Option<PathBuf>,
    /// Recorded-agent trace summary output path.
    #[serde(default)]
    pub graph_trace_summary_path: Option<PathBuf>,
    /// Recorded-agent normalized replay metrics JSON output path.
    #[serde(default)]
    pub graph_replay_metrics_path: Option<PathBuf>,
    /// Optional recorded-agent normalized replay metrics CSV output path.
    #[serde(default)]
    pub graph_replay_metrics_csv_path: Option<PathBuf>,
    /// Recorded-agent replay failure output path.
    #[serde(default)]
    pub graph_replay_failures_path: Option<PathBuf>,
    /// Recorded-agent replay provenance output path.
    #[serde(default)]
    pub graph_replay_provenance_path: Option<PathBuf>,
    /// Recorded-agent backend metadata output path.
    #[serde(default)]
    pub graph_replay_backend_metadata_path: Option<PathBuf>,
    /// Explicitly selected profile artifact contract; absent resolves to the
    /// native default. Optional-but-non-null like the typed model field.
    #[serde(
        default,
        deserialize_with = "crate::model::report::profile_contract::deserialize_optional_profile_contract"
    )]
    pub profile_contract: Option<ProfileArtifactContract>,
}

impl ArtifactSpecV2 {
    fn validate_outer(&self) -> Result<()> {
        if let Some(stem) = self.export_stem.as_deref() {
            ensure!(
                !stem.is_empty()
                    && !stem.contains(['/', '\\'])
                    && !stem.contains("..")
                    && !stem.chars().any(char::is_control),
                "artifacts.export_stem must be a bare filename stem"
            );
        }
        let mut paths = BTreeSet::new();
        for (field, path) in [
            ("artifacts.records_path", self.records_path.as_ref()),
            (
                "artifacts.records_parquet_path",
                self.records_parquet_path.as_ref(),
            ),
            ("artifacts.records_csv_path", self.records_csv_path.as_ref()),
            ("artifacts.raw_path", self.raw_path.as_ref()),
            ("artifacts.outputs_path", self.outputs_path.as_ref()),
            ("artifacts.inputs_path", self.inputs_path.as_ref()),
            (
                "artifacts.graph_tool_time_path",
                self.graph_tool_time_path.as_ref(),
            ),
            (
                "artifacts.graph_trace_summary_path",
                self.graph_trace_summary_path.as_ref(),
            ),
            (
                "artifacts.graph_replay_metrics_path",
                self.graph_replay_metrics_path.as_ref(),
            ),
            (
                "artifacts.graph_replay_metrics_csv_path",
                self.graph_replay_metrics_csv_path.as_ref(),
            ),
            (
                "artifacts.graph_replay_failures_path",
                self.graph_replay_failures_path.as_ref(),
            ),
            (
                "artifacts.graph_replay_provenance_path",
                self.graph_replay_provenance_path.as_ref(),
            ),
            (
                "artifacts.graph_replay_backend_metadata_path",
                self.graph_replay_backend_metadata_path.as_ref(),
            ),
        ] {
            if let Some(path) = path {
                validate_relative_artifact_path(path, field)?;
                ensure!(
                    paths.insert(path.clone()),
                    "duplicate artifact output path {path:?}"
                );
            }
        }
        for (index, file) in self.user_files.iter().enumerate() {
            let path = PathBuf::from(&file.path);
            validate_relative_artifact_path(&path, &format!("artifacts.user_files[{index}].path"))?;
            ensure!(
                paths.insert(path.clone()),
                "duplicate artifact output path {path:?}"
            );
        }
        Ok(())
    }
}

fn validate_relative_artifact_path(path: &std::path::Path, field: &str) -> Result<()> {
    ensure!(!path.as_os_str().is_empty(), "{field} cannot be empty");
    ensure!(!path.is_absolute(), "{field} must be relative");
    ensure!(
        path.components()
            .all(|component| matches!(component, Component::Normal(_))),
        "{field} must contain only normal relative path components"
    );
    Ok(())
}

/// One user-authored file to materialize under the run artifact target.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserFileSpecV2 {
    /// POSIX-style relative output path.
    pub path: String,
    /// Selected serialization format.
    pub format: UserFileFormatV2,
    /// Rendered and serialized UTF-8 content.
    pub content: String,
}

/// Supported runner-side user-file encodings.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UserFileFormatV2 {
    /// Pre-serialized pretty JSON.
    Json,
    /// Pre-serialized YAML.
    Yaml,
    /// UTF-8 text.
    Text,
}
